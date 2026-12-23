"""Visual Espresso for the LLaVA-OneVision-1.5 RiceViT encoder and language decoder.

Layer indices are zero based. RiceViT features are read before its merger. Each
insert updates visual positions before the decoder's own self-attention, so the
native KV cache includes the writes.
"""

import math
from contextvars import ContextVar
from dataclasses import dataclass
from functools import partial, wraps
from inspect import signature

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


VISION_LAYERS = (4, 9, 15, 23)
INSERT_LAYERS = (15, 18, 19)


class _RMSNorm(nn.Module):
    def __init__(self, width, eps):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(width))

    def forward(self, x):
        values = x.float()
        return (values * torch.rsqrt(values.square().mean(-1, keepdim=True) + self.eps)).to(x.dtype) * self.weight


@dataclass
class _Media:
    batch: int
    start: int
    length: int
    keys: list
    values: list


class _Prefix:
    """Map RiceViT's separate flattened image/video passes into prompt order."""

    def __init__(self, inputs, config, merge_factor):
        self.groups = []
        self.samples = [[] for _ in range(inputs["input_ids"].size(0))]
        self.memories = None
        self.next_group = {}
        for pixels, grid, token in (
            ("pixel_values", "image_grid_thw", config.image_token_id),
            ("pixel_values_videos", "video_grid_thw", config.video_token_id),
        ):
            if inputs.get(pixels) is None:
                continue
            lengths = (inputs[grid].prod(-1) // merge_factor).tolist()
            positions = (inputs["input_ids"] == token).nonzero().cpu()
            if sum(lengths) != len(positions) or any(n <= 0 for n in lengths):
                raise ValueError(f"Visual Espresso: {grid} does not match visual placeholders")
            group = []
            for segment in positions.split(lengths):
                batch, start = segment[0].tolist()
                if segment[-1].tolist() != [batch, start + len(segment) - 1]:
                    raise ValueError("Visual Espresso requires a contiguous placeholder span for each image or video")
                item = _Media(batch, start, len(segment), [], [])
                self.samples[batch].append(item)
                group.append(item)
            self.groups.append(group)
        for items in self.samples:
            items.sort(key=lambda item: item.start)

    def capture(self, layer, keys, values):
        # The native multimodal forward calls the visual tower for images, then videos.
        index = self.next_group.get(layer, 0)
        group = self.groups[index]
        self.next_group[layer] = index + 1
        lengths = [item.length for item in group]
        for item, k, v in zip(group, keys.split(lengths), values.split(lengths)):
            item.keys.append(k)
            item.values.append(v)

    def finalize(self, depth_count):
        self.memories = []
        for items in self.samples:
            if not items:
                continue
            if any(len(item.keys) != depth_count for item in items):
                raise RuntimeError("Visual Espresso did not receive all configured RiceViT block outputs")
            # Each image's depth sequences are contiguous. A prefix view then
            # exposes all patches of this image and every previous image.
            keys = torch.cat([k for item in items for k in item.keys])
            values = torch.cat([v for item in items for v in item.values])
            end = 0
            for item in items:
                end += item.length * depth_count
                self.memories.append((item, keys[:end], values[:end]))
                item.keys.clear()
                item.values.clear()


class VisualEspressoAdapter(nn.Module):
    def __init__(self, config, vision_layers=VISION_LAYERS, insert_layers=INSERT_LAYERS):
        super().__init__()
        vision, text = config.vision_config, config.text_config
        self.vision_layers = tuple(vision_layers)
        self.insert_layers = tuple(insert_layers)
        self.vision_depth = vision.depth
        self.merge_factor = vision.spatial_merge_size ** 2
        self.heads, self.head_dim, self.rotary_dim = 8, 32, 8
        width = self.heads * self.head_dim
        self.visual_norms = nn.ModuleDict()
        self.visual_projections = nn.ModuleDict()
        for layer in self.vision_layers:
            self.visual_norms[str(layer)] = _RMSNorm(vision.hidden_size, text.rms_norm_eps)
            self.visual_projections[str(layer)] = nn.Linear(vision.hidden_size * self.merge_factor, width, bias=False)
        self.query_norm = _RMSNorm(text.hidden_size, text.rms_norm_eps)
        self.q_norm = _RMSNorm(self.head_dim, text.rms_norm_eps)
        self.k_norm = _RMSNorm(self.head_dim, text.rms_norm_eps)
        self.query = nn.Linear(text.hidden_size, width, bias=False)
        self.query_depth = nn.Linear(text.hidden_size, self.heads)
        self.key = nn.Linear(width, width, bias=False)
        self.value = nn.Linear(width, width, bias=False)
        self.output = nn.Linear(width, text.hidden_size, bias=False)
        self.gates = nn.ParameterDict({str(i): nn.Parameter(torch.zeros(())) for i in self.insert_layers})
        with torch.no_grad():
            for module in self.modules():
                if isinstance(module, nn.Linear):
                    nn.init.normal_(module.weight, std=text.initializer_range)
            nn.init.eye_(self.key.weight)
            self.query_depth.weight.zero_()
            anchors = [self.vision_layers[h * len(self.vision_layers) // self.heads] for h in range(self.heads)]
            depths = torch.tensor(anchors, dtype=torch.float32) / (self.vision_depth - 1)
            self.query_depth.bias.copy_(torch.logit(depths.clamp(1e-4, 1 - 1e-4)))

    def _depth_rope(self, heads, depth):
        # Depth RoPE rotates only the last `rotary_dim` channels of each head.
        frequencies = 4.0 ** (-torch.arange(0, self.rotary_dim, 2, device=heads.device).float() / self.rotary_dim)
        angles = torch.as_tensor(depth, dtype=torch.float32, device=heads.device).unsqueeze(-1) * math.pi * frequencies
        rotary = heads[..., -self.rotary_dim:].float()
        a, b = rotary[..., 0::2], rotary[..., 1::2]
        cos, sin = angles.cos(), angles.sin()
        rotated = torch.stack((a * cos - b * sin, a * sin + b * cos), dim=-1).flatten(-2)
        return torch.cat((heads[..., :-self.rotary_dim], rotated.to(heads.dtype)), dim=-1)

    def encode(self, layer, patches):
        name = str(layer)
        patches = patches.detach().to(self.visual_norms[name].weight)
        merged = self.visual_norms[name](patches).reshape(-1, patches.size(-1) * self.merge_factor)
        source = self.visual_projections[name](merged)
        keys = self.k_norm(self.key(source).reshape(-1, self.heads, self.head_dim))
        values = self.value(source).reshape_as(keys)
        # Keys carry the normalized depth of the RiceViT block they come from.
        return self._depth_rope(keys, layer / (self.vision_depth - 1)), values

    def forward(self, hidden, layer, prefix):
        updated = hidden.clone()
        gate = self.gates[str(layer)].float().tanh()
        for item, keys, values in prefix.memories:
            span = slice(item.start, item.start + item.length)
            visual = hidden[item.batch, span]
            normed = self.query_norm(visual.to(self.query.weight))
            q = self.q_norm(self.query(normed).reshape(-1, self.heads, self.head_dim))
            # Each query head predicts the visual depth it attends to via Depth RoPE.
            q = self._depth_rope(q, self.query_depth(normed).float().sigmoid())
            # SDPA accepts [batch, heads, tokens, head_dim]. Use native decoder
            # precision for the attention kernel and keep adapter parameters FP32.
            k = keys.transpose(0, 1).unsqueeze(0).to(visual.dtype)
            v = values.transpose(0, 1).unsqueeze(0).to(visual.dtype)
            chunk_size = max(1, (1 << 24) // (self.heads * keys.size(0)))
            chunks = []
            for part in q.split(chunk_size):
                query = part.transpose(0, 1).unsqueeze(0).to(visual.dtype)
                context = F.scaled_dot_product_attention(query, k, v)
                chunks.append(context.squeeze(0).transpose(0, 1).reshape(part.size(0), -1))
            delta = self.output(torch.cat(chunks).to(self.output.weight))
            updated[item.batch, span] = visual + (gate * delta).to(visual)
        return updated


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
        # their autograd edges, including multiple consumers of the shared K/V.
        return checkpoint(run, *args, use_reentrant=False)

    def prepare(module, args):
        if module.training and module.gradient_checkpointing:
            module._gradient_checkpointing_func = checkpoint_layer

    decoder.register_forward_pre_hook(prepare)


def install(model):
    """Attach a fresh adapter to a loaded OneVision-1.5 model; return its trainable module."""
    core = model.model
    if hasattr(model, "visual_espresso_adapter"):
        raise ValueError("Visual Espresso is already installed on this model")
    if len(core.visual.blocks) <= max(VISION_LAYERS) or len(core.language_model.layers) <= max(INSERT_LAYERS):
        raise ValueError(f"Visual Espresso requires RiceViT block {max(VISION_LAYERS)} "
                         f"and decoder layer {max(INSERT_LAYERS)}")
    adapter = VisualEspressoAdapter(model.config).to(device=next(core.language_model.parameters()).device)
    model.add_module("visual_espresso_adapter", adapter)
    current = ContextVar("visual_espresso_prefix", default=None)
    original_forward = core.forward
    forward_signature = signature(original_forward)

    @wraps(original_forward)
    def forward(*args, **kwargs):
        inputs = forward_signature.bind(*args, **kwargs).arguments if args else kwargs
        has_pixels = inputs.get("pixel_values") is not None or inputs.get("pixel_values_videos") is not None
        prefix = None
        if has_pixels:
            if inputs.get("input_ids") is None or inputs.get("inputs_embeds") is not None:
                raise ValueError("Visual Espresso image prefill requires input_ids and pixel values")
            prefix = _Prefix(inputs, model.config, adapter.merge_factor)
        token = current.set(prefix)
        try:
            return original_forward(*args, **kwargs)
        finally:
            current.reset(token)

    def capture(layer, module, args, kwargs, output):
        prefix = current.get()
        if prefix is not None:
            # RiceViT prepends a CLS to *every frame*, including later images.
            cu = kwargs["cu_seqlens"] if "cu_seqlens" in kwargs else args[1]
            keep = torch.ones(output.size(0), dtype=torch.bool, device=output.device)
            keep[cu[:-1].long()] = False
            prefix.capture(layer, *model.visual_espresso_adapter.encode(layer, output[keep]))

    def finalize(module, args):
        # Concatenate the visual memory once before entering any checkpoint.
        # All inserts use these same immutable tensors on forward and replay.
        prefix = current.get()
        if prefix is not None:
            prefix.finalize(len(adapter.vision_layers))

    def inject(layer, module, args, kwargs):
        prefix = current.get()
        if prefix is None:
            return None
        # LLaMA-Factory/PEFT replaces this attribute with the active modules_to_save copy.
        active_adapter = model.visual_espresso_adapter
        if args:
            return (active_adapter(args[0], layer, prefix), *args[1:]), kwargs
        return args, {**kwargs, "hidden_states": active_adapter(kwargs["hidden_states"], layer, prefix)}

    for layer in adapter.vision_layers:
        core.visual.blocks[layer].register_forward_hook(partial(capture, layer), with_kwargs=True)
    core.language_model.register_forward_pre_hook(finalize)
    install_visual_checkpointing(core.language_model, current)
    for layer in adapter.insert_layers:
        core.language_model.layers[layer].register_forward_pre_hook(partial(inject, layer), with_kwargs=True)
    core.forward = forward
    return adapter
