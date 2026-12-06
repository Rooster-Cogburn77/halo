"""EP layer for Gemma-4 routed experts and bit-exact sibling MLP/DeepEP side-stream overlap."""

from __future__ import annotations

import functools

import torch
import torch.nn as nn
import transformers.models.gemma4.modeling_gemma4 as gemma4_modeling
from torch.utils.checkpoint import checkpoint as torch_checkpoint

from halo.distributed.expert_parallel.moe_layer.layer import EPMoELayerBase
from halo.env import env_flag, env_int, env_non_negative_int
from halo.kernels.gemma4_rope import apply_gemma4_rope, can_use_gemma4_rope
from halo.kernels.gemma4_router_scale import GEMMA4_FAST_ROUTER_SCALE_ENABLED, indexed_expert_scale
from halo.models.gradient_checkpointing import active_recompute_scope, patch_layer_forward, scoped_checkpoint_func
from halo.models.moe.family_specs import GEMMA4
from halo.models.upstream.upstream_guard import takes_legacy_cache_names

_GEMMA4_MLP_OVERLAP_ENABLED = env_flag("HALO_GEMMA4_MLP_OVERLAP", True)
_GEMMA4_MLP_OVERLAP_MIN_TOKENS = env_non_negative_int("HALO_GEMMA4_MLP_OVERLAP_MIN_TOKENS", 2048)
_GEMMA4_AUTO_GC_MIN_TOKENS = env_int("HALO_GEMMA4_AUTO_GC_MIN_TOKENS", None)
_GEMMA4_PARTIAL_GC_MIN_TOKENS = env_int("HALO_GEMMA4_PARTIAL_GC_MIN_TOKENS", None)
_GEMMA4_PARTIAL_GC_LAYERS = env_non_negative_int("HALO_GEMMA4_PARTIAL_GC_LAYERS", 6)
_GEMMA4_AUTO_GC_KEEP_LAYERS = env_int("HALO_GEMMA4_AUTO_GC_KEEP_LAYERS", None)
_SCOPED_AUTO_CKPT = scoped_checkpoint_func(functools.partial(torch_checkpoint, use_reentrant=False))
_MLP_OVERLAP_ATTR = "_halo_gemma4_mlp_overlap"
_FUSED_ROPE_ATTR = "_halo_gemma4_fused_rope"
_FAST_ROUTER_SCALE_ATTR = "_halo_gemma4_fast_router_scale"
_gemma4_overlap_streams: dict[int, torch.cuda.Stream] = {}
_device_total_gib: dict[int, float] = {}


def _device_vram_gib(device: torch.device) -> float:
    if device.type != "cuda":
        return 0.0
    idx = device.index if device.index is not None else torch.cuda.current_device()
    gib = _device_total_gib.get(idx)
    if gib is None:
        gib = _device_total_gib[idx] = torch.cuda.get_device_properties(idx).total_memory / float(2**30)
    return gib


def _auto_gc_thresholds(vram_gib: float, ep_size: int = 2) -> tuple[int, int]:
    """Return ``(full_min_tokens, partial_min_tokens)`` scaled to GPU VRAM and EP width so B200/B300/EP8 never over-checkpoint."""
    if vram_gib > 220.0:
        default_full, default_partial = 16384, 0
    elif vram_gib > 160.0:
        default_full, default_partial = 8192, 0
    else:
        default_full = 8192 if ep_size <= 2 else 16384
        default_partial = 5120 if ep_size <= 2 else 0
    full_min = default_full if _GEMMA4_AUTO_GC_MIN_TOKENS is None else max(0, _GEMMA4_AUTO_GC_MIN_TOKENS)
    partial_min = default_partial if _GEMMA4_PARTIAL_GC_MIN_TOKENS is None else max(0, _GEMMA4_PARTIAL_GC_MIN_TOKENS)
    return full_min, partial_min


def _auto_gc_keep_count(total_tokens: int, ep_size: int, vram_gib: float) -> int:
    """Trailing layers kept un-checkpointed in the full Auto-GC tier when H200-class VRAM has headroom."""
    if _GEMMA4_AUTO_GC_KEEP_LAYERS is not None:
        return max(0, _GEMMA4_AUTO_GC_KEEP_LAYERS)
    if ep_size > 2 or not (120.0 <= vram_gib <= 160.0):
        return 0
    return 6 if total_tokens <= 16384 else (2 if total_tokens <= 32768 else 0)


def _auto_gc_keep_layer_indices(config, keep_layers: int) -> frozenset[int]:
    """Select highest-index global ``full_attention`` layers first, then trailing sliding layers."""
    n_layers = getattr(config, "num_hidden_layers", None)
    if keep_layers <= 0 or not isinstance(n_layers, int) or n_layers <= keep_layers:
        return frozenset()
    layer_types = getattr(config, "layer_types", None)
    if isinstance(layer_types, (list, tuple)) and len(layer_types) == n_layers:
        full = [i for i in range(n_layers - 1, -1, -1) if "full" in str(layer_types[i])]
        other = [i for i in range(n_layers - 1, -1, -1) if "full" not in str(layer_types[i])]
        return frozenset((full + other)[:keep_layers])
    return frozenset(range(n_layers - keep_layers, n_layers))


def _is_auto_gc_kept_layer(layer: nn.Module, keep_layers: int) -> bool:
    if keep_layers <= 0:
        return False
    attn = getattr(layer, "self_attn", None)
    layer_idx = getattr(layer, "layer_idx", getattr(attn, "layer_idx", None))
    cfg = getattr(layer, "config", None) or getattr(attn, "config", None)
    if not isinstance(layer_idx, int) or cfg is None:
        return False
    return layer_idx in _auto_gc_keep_layer_indices(cfg, keep_layers)


def _is_partial_gc_sliding_layer(layer: nn.Module) -> bool:
    """True for the first ``_GEMMA4_PARTIAL_GC_LAYERS`` sliding-attention layers (skips wide global layers)."""
    if _GEMMA4_PARTIAL_GC_LAYERS <= 0:
        return False
    attn = getattr(layer, "self_attn", None)
    layer_idx = getattr(layer, "layer_idx", getattr(attn, "layer_idx", None))
    if layer_idx is None:
        return False
    layer_types = getattr(getattr(attn, "config", None), "layer_types", None)
    if layer_types is not None and 0 <= layer_idx < len(layer_types):
        if "full" in str(layer_types[layer_idx]):
            return False
        sliding_rank = sum(1 for lt in layer_types[:layer_idx] if "full" not in str(lt))
        return sliding_rank < _GEMMA4_PARTIAL_GC_LAYERS
    layer_type = getattr(layer, "layer_type", getattr(attn, "layer_type", ""))
    if "full" in str(layer_type):
        return False
    return layer_idx < _GEMMA4_PARTIAL_GC_LAYERS


def _overlap_stream(device: torch.device) -> torch.cuda.Stream:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    stream = _gemma4_overlap_streams.get(idx)
    if stream is None:
        stream = _gemma4_overlap_streams[idx] = torch.cuda.Stream(device=idx)
    return stream


class _SyncSideStreamBwd(torch.autograd.Function):
    """Identity forward; syncs current<-side in backward and at engine exit so FSDP2 reduce never races side grads."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, side: torch.cuda.Stream) -> torch.Tensor:
        ctx.side = side
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        side, device = ctx.side, grad_output.device
        torch.cuda.current_stream(device).wait_stream(side)
        torch.autograd.Variable._execution_engine.queue_callback(
            lambda s=side, d=device: torch.cuda.current_stream(d).wait_stream(s)
        )
        return grad_output, None


def patch_gemma4_fused_rope() -> None:
    """Replace ``modeling_gemma4.apply_rotary_pos_emb`` with the 0-ULP fused Triton RoPE kernel."""
    orig = gemma4_modeling.apply_rotary_pos_emb
    if getattr(orig, _FUSED_ROPE_ATTR, False):
        return

    @functools.wraps(orig)
    def fused_apply_rotary_pos_emb(
        x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, unsqueeze_dim: int = 1
    ) -> torch.Tensor:
        if can_use_gemma4_rope(x, cos, sin, unsqueeze_dim):
            return apply_gemma4_rope(x, cos, sin, unsqueeze_dim)
        return orig(x, cos, sin, unsqueeze_dim=unsqueeze_dim)

    setattr(fused_apply_rotary_pos_emb, _FUSED_ROPE_ATTR, True)
    gemma4_modeling.apply_rotary_pos_emb = fused_apply_rotary_pos_emb


def patch_gemma4_fast_router_scale() -> None:
    """Replace Gemma4TextRouter's bf16 atomicAdd indexing backward with deterministic fp32 Triton accumulation."""
    router_cls = getattr(gemma4_modeling, "Gemma4TextRouter", None)
    if (
        router_cls is None
        or not GEMMA4_FAST_ROUTER_SCALE_ENABLED
        or getattr(router_cls, _FAST_ROUTER_SCALE_ATTR, False)
    ):
        return
    orig = router_cls.forward

    @functools.wraps(orig)
    def forward(self, hidden_states: torch.Tensor):
        if not hidden_states.is_cuda or not hasattr(self, "per_expert_scale"):
            return orig(self, hidden_states)
        hidden_states = self.norm(hidden_states)
        hidden_states = hidden_states * self.scale * self.scalar_root_size
        expert_scores = self.proj(hidden_states)
        router_probabilities = nn.functional.softmax(expert_scores, dim=-1, dtype=torch.float32)
        top_k_weights, top_k_index = torch.topk(router_probabilities, k=self.config.top_k_experts, dim=-1)
        top_k_weights = top_k_weights / top_k_weights.sum(dim=-1, keepdim=True)
        top_k_weights = top_k_weights * indexed_expert_scale(self.per_expert_scale, top_k_index)
        return router_probabilities, top_k_weights, top_k_index

    patch_layer_forward(router_cls, forward)
    setattr(router_cls, _FAST_ROUTER_SCALE_ATTR, True)


def patch_gemma4_decoder_mlp_overlap() -> None:
    """Overlap ``Gemma4TextDecoderLayer``'s sibling dense MLP with routed DeepEP experts on a CUDA side stream."""
    layer_cls = gemma4_modeling.Gemma4TextDecoderLayer
    if getattr(layer_cls, _MLP_OVERLAP_ATTR, False):
        return
    original_forward = layer_cls.forward

    @takes_legacy_cache_names
    @functools.wraps(original_forward)
    def forward(
        self,
        hidden_states: torch.Tensor,
        per_layer_input: torch.Tensor | None = None,
        shared_kv_states=None,
        position_embeddings: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache=None,
        **kwargs,
    ) -> torch.Tensor:
        total_tokens = hidden_states.shape[0] * hidden_states.shape[1] if hidden_states.ndim >= 2 else 0
        ep_size = self.experts.ep_size if isinstance(getattr(self, "experts", None), EPGemma4MoELayer) else 1
        vram_gib = _device_vram_gib(hidden_states.device)
        full_min, partial_min = _auto_gc_thresholds(vram_gib, ep_size)
        in_full_tier = full_min > 0 and total_tokens > full_min
        if in_full_tier:
            keep_n = _auto_gc_keep_count(total_tokens, ep_size, vram_gib)
            should_auto_gc = not _is_auto_gc_kept_layer(self, keep_n)
        else:
            should_auto_gc = (
                ep_size <= 2 and partial_min > 0 and total_tokens > partial_min and _is_partial_gc_sliding_layer(self)
            )
        if (
            should_auto_gc
            and self.training
            and torch.is_grad_enabled()
            and not getattr(self, "gradient_checkpointing", False)
            and not getattr(getattr(self.self_attn, "config", None), "num_kv_shared_layers", 0)
            and cache is None
            and active_recompute_scope() is None
        ):

            def _run_ckpt(h: torch.Tensor) -> torch.Tensor:
                return original_forward(
                    self,
                    h,
                    per_layer_input=per_layer_input,
                    shared_kv_states=shared_kv_states,
                    position_embeddings=position_embeddings,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    cache=cache,
                    **kwargs,
                )

            return _SCOPED_AUTO_CKPT(_run_ckpt, hidden_states)
        if not (
            _GEMMA4_MLP_OVERLAP_ENABLED
            and self.enable_moe_block
            and hidden_states.ndim >= 2
            and hidden_states.shape[0] * hidden_states.shape[1] >= _GEMMA4_MLP_OVERLAP_MIN_TOKENS
            and isinstance(self.experts, EPGemma4MoELayer)
            and self.experts.ep_size > 1
            and hidden_states.is_cuda
        ):
            return original_forward(
                self,
                hidden_states,
                per_layer_input=per_layer_input,
                shared_kv_states=shared_kv_states,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                **kwargs,
            )
        residual = hidden_states
        hidden_states, _ = self.self_attn(
            hidden_states=self.input_layernorm(hidden_states),
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            shared_kv_states=shared_kv_states,
            position_ids=position_ids,
            cache=cache,
            **kwargs,
        )
        residual = residual + self.post_attention_layernorm(hidden_states)

        side = _overlap_stream(residual.device)
        if torch.is_grad_enabled() and residual.requires_grad:
            residual = _SyncSideStreamBwd.apply(residual, side)
        current = torch.cuda.current_stream(residual.device)
        side.wait_stream(current)
        residual.record_stream(side)
        with torch.cuda.stream(side):
            hidden_states_1 = self.post_feedforward_layernorm_1(self.mlp(self.pre_feedforward_layernorm(residual)))

        flat = residual.reshape(-1, residual.shape[-1])
        _, top_k_weights, top_k_index = self.router(flat)
        h2 = self.experts(self.pre_feedforward_layernorm_2(flat), top_k_index, top_k_weights).reshape(residual.shape)
        hidden_states_2 = self.post_feedforward_layernorm_2(h2)

        current.wait_stream(side)
        hidden_states_1.record_stream(current)
        hidden_states = residual + self.post_feedforward_layernorm(hidden_states_1 + hidden_states_2)

        if self.hidden_size_per_layer_input:
            ple = self.act_fn(self.per_layer_input_gate(hidden_states)) * per_layer_input
            hidden_states = hidden_states + self.post_per_layer_input_norm(self.per_layer_projection(ple))

        hidden_states *= self.layer_scalar
        return hidden_states

    patch_layer_forward(layer_cls, forward)
    setattr(layer_cls, _MLP_OVERLAP_ATTR, True)


class EPGemma4MoELayer(EPMoELayerBase):
    """EP layer for ``Gemma4TextExperts``."""

    HF_MODULE_NAMES = ("Gemma4TextExperts",)
    FAMILY = GEMMA4
    _ROUTER_ATTR = None

    @classmethod
    def _find_experts_container(cls, layer: nn.Module) -> nn.Module:
        return layer

    def _adopt_routing(self, original_layer: nn.Module) -> None:
        patch_gemma4_fused_rope()
        patch_gemma4_fast_router_scale()
        patch_gemma4_decoder_mlp_overlap()

    def forward(
        self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor
    ) -> torch.Tensor:
        return self._dispatch_compute_combine(
            hidden_states, top_k_index.long(), top_k_weights.float(), hidden_states.dtype
        )
