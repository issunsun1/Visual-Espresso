"""Baseline: Cross-Layer Injection (AMP and AGF) for the native LLaVA-OneVision-1.5 Rice tower.

The default 8B layout projects Rice blocks 23, 19, 15, 11, 7, 3 to decoder
blocks 1, 5, ..., 33 (both zero-based). The caller freezes the backbone. Each
AMP branch shares the frozen Rice merger and learns two rank-128 LoRA updates.
AGF pools *visual positions of each image only*. Gating changes the input to
self-attention while preserving the decoder's original residual connection.
"""

import inspect
import math
from contextvars import ContextVar
from functools import partial, wraps

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


def install_visual_checkpointing(decoder, visual_context):
    """Replay each native decoder layer with its own microbatch's visual features."""

    def checkpoint_layer(layer, *args):
        media = visual_context.get()

        def run(*layer_args):
            token = visual_context.set(media)
            try:
                return layer(*layer_args)
            finally:
                visual_context.reset(token)

        # The frozen visual tower supplies features through hooks rather than
        # positional decoder arguments. Non-reentrant checkpointing preserves
        # their autograd edges, including multiple consumers of the same feature.
        return checkpoint(run, *args, use_reentrant=False)

    def prepare(module, args):
        if module.training and module.gradient_checkpointing:
            module._gradient_checkpointing_func = checkpoint_layer

    decoder.register_forward_pre_hook(prepare)


class LowRankUpdate(nn.Module):
    def __init__(self, inputs, outputs, rank, alpha, **factory):
        super().__init__()
        self.down = nn.Linear(inputs, rank, bias=False, **factory)
        self.up = nn.Linear(rank, outputs, bias=False, **factory)
        nn.init.kaiming_normal_(self.down.weight)
        nn.init.zeros_(self.up.weight)
        self.scale = alpha / rank

    def forward(self, x):
        return self.up(self.down(x.to(self.down.weight.dtype))) * self.scale


class Projection(nn.Module):
    """Pair-specific low-rank updates to the two linear maps of RicePatchMerger."""

    def __init__(self, merger, rank, alpha, **factory):
        super().__init__()
        first, _, last = merger.mlp
        self.first_delta = LowRankUpdate(first.in_features, first.out_features, rank, alpha, **factory)
        self.last_delta = LowRankUpdate(last.in_features, last.out_features, rank, alpha, **factory)

    def forward(self, merger, patches, first_output):
        hidden = merger.mlp[1](first_output + self.first_delta(patches).to(first_output.dtype))
        return merger.mlp[2](hidden) + self.last_delta(hidden).to(hidden.dtype)


class AdaptiveGate(nn.Module):
    """Two learned queries, one shared multihead attention pool, one sigmoid per image."""

    def __init__(self, width, heads, **factory):
        super().__init__()
        self.heads = heads
        self.hidden_query = nn.Parameter(torch.empty(1, width, **factory))
        self.feature_query = nn.Parameter(torch.empty(1, width, **factory))
        self.q = nn.Linear(width, width, **factory)
        self.k = nn.Linear(width, width, **factory)
        self.v = nn.Linear(width, width, **factory)
        self.out = nn.Linear(width, width, **factory)
        self.norm1 = nn.LayerNorm(width, **factory)
        self.norm2 = nn.LayerNorm(width, **factory)
        self.gate = nn.Linear(2 * width, 1, **factory)
        for linear in (self.q, self.k, self.v, self.out, self.gate):
            nn.init.kaiming_normal_(linear.weight)
        for query in (self.hidden_query, self.feature_query):
            # Upstream's learned query has shape [1, 1, width].
            nn.init.normal_(query, std=math.sqrt(2 / width))

    def pool(self, query, values, segments, count):
        width = values.shape[-1]
        values = values.to(self.k.weight.dtype)
        q = self.q(query).reshape(self.heads, -1)
        k = self.k(values).reshape(-1, self.heads, width // self.heads)
        v = self.v(values).reshape_as(k)
        scores = (k.float() * q.float()).sum(-1) / math.sqrt(width)
        indices = segments[:, None].expand_as(scores)
        maximum = scores.new_full((count, self.heads), -torch.inf)
        maximum.scatter_reduce_(0, indices, scores.detach(), reduce="amax")
        exp = (scores - maximum[segments]).exp()
        denom = exp.new_zeros(count, self.heads).index_add_(0, segments, exp)
        weights = (exp / denom[segments]).to(v.dtype)
        pooled = v.new_zeros(count, self.heads, v.shape[-1]).index_add_(0, segments, v * weights[..., None])
        pooled = self.norm1((pooled + q).reshape(count, width))
        return self.norm2(pooled + F.relu(self.out(pooled)))

    def forward(self, pooled_hidden, feature, media):
        pooled_feature = self.pool(self.feature_query, feature, media.segments, media.count)
        per_image = self.gate(torch.cat((pooled_hidden, pooled_feature), dim=-1)).sigmoid()
        return feature * per_image[media.segments].to(feature.dtype)


class InjectionLayer(nn.Module):
    def __init__(self, merger, vision_layers, width, heads, rank, alpha, **factory):
        super().__init__()
        self.gate = AdaptiveGate(width, heads, **factory)
        self.branches = nn.ModuleDict({
            str(layer): Projection(merger, rank, alpha, **factory) for layer in vision_layers
        })

    def forward(self, hidden, merger, groups):
        flat = hidden.reshape(-1, hidden.shape[-1])
        for media in groups:
            visual = flat.index_select(0, media.positions)
            pooled = self.gate.pool(self.gate.hidden_query, visual, media.segments, media.count)
            combined = visual
            for layer, branch in self.branches.items():
                feature = branch(merger, *media.captured[layer])
                combined = combined + self.gate(pooled, feature, media).to(hidden.dtype)
            flat = flat.index_copy(0, media.positions, combined)
        return flat.view_as(hidden)


class MediaGroup:
    """Token alignment for one native Rice forward (all images or all videos)."""

    def __init__(self, mask, grid, merge_size):
        self.captured = {}
        rows, cols = mask.nonzero(as_tuple=True)
        self.positions = rows * mask.shape[1] + cols
        frame_sizes = torch.repeat_interleave(grid[:, 1] * grid[:, 2], grid[:, 0]).to(mask.device)
        tokens = frame_sizes // merge_size**2
        if not rows.numel() or tokens.sum().item() != rows.numel():
            raise ValueError("CLI visual token count must match the processor's patch grid")

        # Split at each image/frame and at any intervening text or batch boundary.
        starts = torch.ones_like(rows, dtype=torch.bool)
        starts[1:] = (rows[1:] != rows[:-1]) | (cols[1:] != cols[:-1] + 1)
        starts[tokens.cumsum(0)[:-1]] = True
        self.segments = starts.long().cumsum(0) - 1
        self.count = int(starts.sum().item())

        # Every Rice block returns [CLS, frame patches, CLS, frame patches, ...].
        cls = F.pad((frame_sizes + 1).cumsum(0)[:-1], (1, 0))
        self.patches = torch.ones(int(frame_sizes.sum().item()) + len(frame_sizes), device=mask.device, dtype=torch.bool)
        self.patches[cls] = False


def install(model, *, vision_layers=None, text_layers=None, rank=128, alpha=128.0):
    """Install CLI in place. Return only its new trainable modules for checkpointing.

    Layer arguments, if given, are absolute, zero-based block indices. The native
    generation path encodes each image once and reuses the resulting text KV cache.
    """
    core = model.model
    tower = core.visual
    decoder = core.language_model
    merger = tower.merger
    depth = len(tower.blocks)
    text_depth = len(decoder.layers)
    vision_layers = list(range(depth - 1, -1, -4) if vision_layers is None else vision_layers)
    text_layers = list(range(min(1, text_depth - 1), text_depth, 4) if text_layers is None else text_layers)
    for indices, limit in ((vision_layers, depth), (text_layers, text_depth)):
        if not indices or len(indices) != len(set(indices)) or any(i < 0 or i >= limit for i in indices):
            raise ValueError(f"Expected unique block indices in [0, {limit}), got {indices}")
    if rank < 1 or not math.isfinite(alpha) or alpha <= 0:
        raise ValueError("CLI LoRA rank and alpha must be positive")
    if hasattr(model, "adapter"):
        raise ValueError("A model adapter is already installed")

    width = model.config.text_config.hidden_size
    heads = model.config.text_config.num_attention_heads
    weight = merger.mlp[0].weight
    factory = {"device": weight.device, "dtype": weight.dtype}
    adapter = nn.ModuleDict({
        str(i): InjectionLayer(merger, vision_layers, width, heads, rank, alpha, **factory) for i in text_layers
    })
    model.add_module("adapter", adapter)
    # A forward-local scope prevents one generation request's features leaking into
    # another request, a later decoding step, or a nested forward.
    active = ContextVar("cli_media", default=None)
    original = core.forward
    signature = inspect.signature(original)

    @wraps(original)
    def multimodal_forward(*args, **kwargs):
        inputs = signature.bind(*args, **kwargs).arguments
        groups = []
        for pixel_key, grid_key, token in (
            ("pixel_values", "image_grid_thw", model.config.image_token_id),
            ("pixel_values_videos", "video_grid_thw", model.config.video_token_id),
        ):
            if inputs.get(pixel_key) is not None and inputs.get("inputs_embeds") is None:
                groups.append(MediaGroup(inputs["input_ids"].eq(token), inputs[grid_key], tower.spatial_merge_size))
        handle = active.set(groups if groups or model.training else None)
        try:
            return original(*args, **kwargs)
        finally:
            active.reset(handle)

    def capture(source, module, args, output):
        # Native core processes images, then videos, each in one Rice forward.
        for media in active.get() or ():
            if source not in media.captured:
                packed = merger.ln_q(output[media.patches]).reshape(-1, merger.hidden_size)
                media.captured[source] = (packed, merger.mlp[0](packed))
                break

    def inject(target, module, args):
        groups = active.get()
        if groups:
            return (adapter[target](args[0], merger, groups),)

    def link_text_loss(module, args, output):
        # A text-only SFT batch still permits backward with a frozen language model.
        groups = active.get()
        if groups is not None and not groups and model.training:
            return output + next(adapter.parameters()).flatten()[0].to(output.dtype) * 0

    for i in vision_layers:
        tower.blocks[i].register_forward_hook(partial(capture, str(i)))
    install_visual_checkpointing(decoder, active)
    for i in text_layers:
        decoder.layers[i].input_layernorm.register_forward_pre_hook(partial(inject, str(i)))
    decoder.norm.register_forward_hook(link_text_loss)
    core.forward = multimodal_forward
    return adapter
