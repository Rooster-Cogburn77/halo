"""EP layer for Gemma-4 routed experts and bit-exact sibling MLP/DeepEP side-stream overlap."""

from __future__ import annotations

import functools

import torch
import torch.nn as nn
import transformers.models.gemma4.modeling_gemma4 as gemma4_modeling
from torch.utils.checkpoint import checkpoint as torch_checkpoint

from halo.distributed.expert_parallel.moe_layer.layer import EPMoELayerBase
from halo.env import env_flag, env_non_negative_int
from halo.kernels.gemma4_rope import apply_gemma4_rope, can_use_gemma4_rope
from halo.models.gradient_checkpointing import active_recompute_scope, patch_layer_forward, scoped_checkpoint_func
from halo.models.moe.family_specs import GEMMA4
from halo.models.upstream.upstream_guard import takes_legacy_cache_names

_GEMMA4_MLP_OVERLAP_ENABLED = env_flag("HALO_GEMMA4_MLP_OVERLAP", True)
_GEMMA4_AUTO_GC_MIN_TOKENS = env_non_negative_int("HALO_GEMMA4_AUTO_GC_MIN_TOKENS", 8192)
_SCOPED_AUTO_CKPT = scoped_checkpoint_func(functools.partial(torch_checkpoint, use_reentrant=False))
_MLP_OVERLAP_ATTR = "_halo_gemma4_mlp_overlap"
_FUSED_ROPE_ATTR = "_halo_gemma4_fused_rope"
_gemma4_overlap_streams: dict[int, torch.cuda.Stream] = {}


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


def patch_gemma4_decoder_mlp_overlap() -> None:
    """Overlap ``Gemma4TextDecoderLayer``'s sibling dense MLP with routed DeepEP experts on a CUDA side stream."""
    layer_cls = gemma4_modeling.Gemma4TextDecoderLayer
    if getattr(layer_cls.forward, _MLP_OVERLAP_ATTR, False):
        return
    original_forward = layer_cls.forward

    @takes_legacy_cache_names
    @functools.wraps(original_forward)
    def forward(
        self, hidden_states: torch.Tensor, per_layer_input: torch.Tensor | None = None,
        shared_kv_states=None, position_embeddings: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None, position_ids: torch.LongTensor | None = None,
        cache=None, **kwargs,
    ) -> torch.Tensor:
        if (
            _GEMMA4_AUTO_GC_MIN_TOKENS > 0
            and hidden_states.ndim >= 2
            and hidden_states.shape[1] > _GEMMA4_AUTO_GC_MIN_TOKENS
            and self.training
            and torch.is_grad_enabled()
            and not getattr(self, "gradient_checkpointing", False)
            and not getattr(getattr(self.self_attn, "config", None), "num_kv_shared_layers", 0)
            and active_recompute_scope() is None
        ):
            def _run_ckpt(h: torch.Tensor) -> torch.Tensor:
                return original_forward(
                    self, h, per_layer_input=per_layer_input, shared_kv_states=shared_kv_states,
                    position_embeddings=position_embeddings, attention_mask=attention_mask,
                    position_ids=position_ids, cache=cache, **kwargs,
                )
            return _SCOPED_AUTO_CKPT(_run_ckpt, hidden_states)
        if not (
            _GEMMA4_MLP_OVERLAP_ENABLED and self.enable_moe_block
            and isinstance(self.experts, EPGemma4MoELayer) and self.experts.ep_size > 1 and hidden_states.is_cuda
        ):
            return original_forward(
                self, hidden_states, per_layer_input=per_layer_input, shared_kv_states=shared_kv_states,
                position_embeddings=position_embeddings, attention_mask=attention_mask,
                position_ids=position_ids, cache=cache, **kwargs,
            )
        residual = hidden_states
        hidden_states, _ = self.self_attn(
            hidden_states=self.input_layernorm(hidden_states), position_embeddings=position_embeddings,
            attention_mask=attention_mask, shared_kv_states=shared_kv_states,
            position_ids=position_ids, cache=cache, **kwargs,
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

    setattr(forward, _MLP_OVERLAP_ATTR, True)
    patch_layer_forward(layer_cls, forward)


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
        patch_gemma4_decoder_mlp_overlap()

    def forward(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
        return self._dispatch_compute_combine(
            hidden_states, top_k_index.long(), top_k_weights.float(), hidden_states.dtype
        )
