"""Baseline: Gated Block Attention Residuals for the LLaVA-OneVision 1.5 language decoder.

The first depth source is the embedding stream after visual features have been
inserted. Every four decoder layers contribute one further source, the sum of
their raw attention and MLP updates. Each sublayer and the final RMSNorm receive
an independently gated mixture of these sources and the current residual.
"""

from __future__ import annotations

from functools import partial
from types import MethodType

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from transformers.cache_utils import DynamicCache
from transformers.modeling_outputs import BaseModelOutputWithPast


class DepthMixer(nn.Module):
    def __init__(self, width, eps, device):
        super().__init__()
        self.query = nn.Parameter(
            torch.zeros(width, device=device, dtype=torch.float32)
        )
        self.key_scale = nn.Parameter(torch.ones_like(self.query))
        self.gate_logit = nn.Parameter(
            torch.full((), -6.0, device=device, dtype=torch.float32)
        )
        self.eps = eps

    def _mix(self, residual, *sources):
        # Key normalization and the depth softmax are in FP32 even under AMP.
        # Only the keys are RMS-normalized. The values are the raw updates.
        with torch.autocast(device_type=residual.device.type, enabled=False):
            values = torch.stack(sources).float()
            inv_rms = torch.rsqrt(values.square().mean(dim=-1) + self.eps)
            scores = (values @ (self.query.float() * self.key_scale.float())) * inv_rms
            weights = scores.softmax(dim=0)
            attended = (weights.unsqueeze(-1) * values).sum(dim=0)
            mixed = torch.lerp(
                residual.float(), attended, self.gate_logit.float().sigmoid()
            )
        return mixed.to(dtype=residual.dtype)

    def forward(self, residual, sources):
        # Several mixers reuse each raw block update. Recompute temporary FP32
        # stacks during backward rather than retaining a large copy per mixer.
        if self.training and torch.is_grad_enabled():
            return checkpoint(self._mix, residual, *sources, use_reentrant=False)
        return self._mix(residual, *sources)


class LayerMixers(nn.Module):
    def __init__(self, width, eps, device):
        super().__init__()
        self.attention = DepthMixer(width, eps, device)
        self.mlp = DepthMixer(width, eps, device)

    def forward(self, residual, completed, running_sum, *, layer, attention_args):
        sources = completed if running_sum is None else (*completed, running_sum)
        residual = self.attention(residual, sources)
        update, weights, _ = layer.self_attn(
            hidden_states=layer.input_layernorm(residual), **attention_args
        )
        residual = residual + update
        running_sum = update if running_sum is None else running_sum + update

        residual = self.mlp(residual, (*completed, running_sum))
        update = layer.mlp(layer.post_attention_layernorm(residual))
        return residual + update, running_sum + update, weights


class BlockAttentionResiduals(nn.Module):
    layers_per_block = 4

    def __init__(self, decoder):
        super().__init__()
        width = decoder.config.hidden_size
        eps = decoder.config.rms_norm_eps
        self.layers = nn.ModuleList(
            LayerMixers(width, eps, layer.input_layernorm.weight.device)
            for layer in decoder.layers
        )
        self.final = DepthMixer(width, eps, decoder.norm.weight.device)


def _text_forward(
    self,
    input_ids=None,
    attention_mask=None,
    position_ids=None,
    past_key_values=None,
    inputs_embeds=None,
    use_cache=None,
    output_attentions=None,
    output_hidden_states=None,
    return_dict=None,
    cache_position=None,
):
    if (input_ids is None) == (inputs_embeds is None):
        raise ValueError("Pass exactly one of input_ids and inputs_embeds.")
    if inputs_embeds is None:
        inputs_embeds = self.embed_tokens(input_ids)

    use_cache = self.config.use_cache if use_cache is None else use_cache
    output_attentions = (
        self.config.output_attentions
        if output_attentions is None
        else output_attentions
    )
    output_hidden_states = (
        self.config.output_hidden_states
        if output_hidden_states is None
        else output_hidden_states
    )
    return_dict = self.config.use_return_dict if return_dict is None else return_dict
    checkpoint_layers = self.training and self.gradient_checkpointing
    if checkpoint_layers:
        use_cache = False
    if use_cache and past_key_values is None:
        past_key_values = DynamicCache()
    if cache_position is None:
        start = past_key_values.get_seq_length() if past_key_values is not None else 0
        cache_position = torch.arange(
            start, start + inputs_embeds.size(1), device=inputs_embeds.device
        )
    if position_ids is None:
        position_ids = cache_position.unsqueeze(0)
    causal_mask = self._update_causal_mask(
        attention_mask,
        inputs_embeds,
        cache_position,
        past_key_values,
        output_attentions,
    )
    attention_args = dict(
        attention_mask=causal_mask,
        position_ids=position_ids,
        past_key_value=past_key_values,
        output_attentions=output_attentions,
        use_cache=use_cache,
        cache_position=cache_position,
        position_embeddings=self.rotary_emb(inputs_embeds, position_ids),
    )

    # Depth history is per token and per forward. Only temporal K/V is shared
    # between prefill and subsequent cached decoding calls.
    residual = inputs_embeds
    completed = (inputs_embeds,)
    running_sum = None
    hidden_history = [] if output_hidden_states else None
    attention_history = [] if output_attentions else None
    adapter = self.resattn
    for index, (layer, mixers) in enumerate(zip(self.layers, adapter.layers)):
        if output_hidden_states:
            hidden_history.append(residual)
        run_layer = partial(mixers, layer=layer, attention_args=attention_args)
        if checkpoint_layers:
            residual, running_sum, weights = checkpoint(
                run_layer, residual, completed, running_sum, use_reentrant=False
            )
        else:
            residual, running_sum, weights = run_layer(residual, completed, running_sum)
        if output_attentions:
            attention_history.append(weights)
        if (index + 1) % adapter.layers_per_block == 0 or index + 1 == len(self.layers):
            completed = (*completed, running_sum)
            running_sum = None

    hidden = self.norm(adapter.final(residual, completed))
    if output_hidden_states:
        hidden_history.append(hidden)
    result = BaseModelOutputWithPast(
        last_hidden_state=hidden,
        past_key_values=past_key_values if use_cache else None,
        hidden_states=tuple(hidden_history) if output_hidden_states else None,
        attentions=tuple(attention_history) if output_attentions else None,
    )
    return result if return_dict else result.to_tuple()


def install(model) -> BlockAttentionResiduals:
    """Attach the trainable mixers to a loaded LLaVA-OneVision 1.5 checkpoint."""
    decoder = model.model.language_model
    if hasattr(decoder, "resattn"):
        return decoder.resattn
    adapter = BlockAttentionResiduals(decoder)
    decoder.resattn = adapter
    adapter.train(decoder.training)
    decoder.forward = MethodType(_text_forward, decoder)
    return adapter
