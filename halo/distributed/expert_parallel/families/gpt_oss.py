"""EP layer for GptOss MoE (interleaved fused experts with bias), plus per-seq auto-GC and 2-GEMM fused bias."""

from __future__ import annotations

import functools

import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers.models.gpt_oss.modeling_gpt_oss as gpt_oss_modeling
from torch.utils.checkpoint import checkpoint as torch_checkpoint

from halo.distributed.expert_parallel.moe_layer.layer import EPMoELayerBase
from halo.env import env_int
from halo.kernels.fused_glu import GluCombine, fused_glu_enabled
from halo.kernels.moe_expert_bias import (
    add_expert_bias_inplace,
    fused_packed_gptoss_glu_bias,
    fused_unpermute_with_expert_bias,
    gptoss_fused_moe_enabled,
    warm_fused_unpermute_bias,
)
from halo.kernels.moe_permute import MoEExpertBiasGather
from halo.models.gradient_checkpointing import active_recompute_scope, patch_layer_forward, scoped_checkpoint_func
from halo.models.moe.balancing import BALANCING_BIASES_ATTR
from halo.models.moe.expert_layout import split_interleaved_gate_up
from halo.models.moe.family_specs import GPT_OSS


def _opt_non_negative_env(name: str) -> int | None:
    value = env_int(name, None)
    return value if value is not None and value >= 0 else None


# Gate on per-sequence length S (hidden_states.shape[1]), NOT B*S, so batch: max at <=16k stays GC-free.
# None = VRAM-aware auto default; non-negative int = explicit override (0 disables).
_GPTOSS_AUTO_GC_DEFAULT_KEEP_LAYERS = 8
_GPTOSS_AUTO_GC_MIN_TOKENS: int | None = _opt_non_negative_env("HALO_GPTOSS_AUTO_GC_MIN_TOKENS")
_GPTOSS_AUTO_GC_KEEP_LAYERS: int | None = _opt_non_negative_env("HALO_GPTOSS_AUTO_GC_KEEP_LAYERS")
# Reentrant matches Halo's non-PP EP MoE + aux_loss router-gradient routing contract.
_SCOPED_AUTO_CKPT = scoped_checkpoint_func(functools.partial(torch_checkpoint, use_reentrant=True))
_AUTO_GC_ATTR = "_halo_gptoss_auto_gc"
_device_vram_gib: dict[int, float] = {}


def _gpu_vram_gib(device: torch.device) -> float:
    if device.type != "cuda":
        return 0.0
    idx = device.index if device.index is not None else torch.cuda.current_device()
    vram = _device_vram_gib.get(idx)
    if vram is None:
        vram = torch.cuda.get_device_properties(idx).total_memory / (1024**3)
        _device_vram_gib[idx] = vram
    return vram


def _resolved_auto_gc_min_tokens(vram_gib: float, ep_size: int | None) -> int:
    if _GPTOSS_AUTO_GC_MIN_TOKENS is not None:
        return _GPTOSS_AUTO_GC_MIN_TOKENS
    if vram_gib > 220.0:
        return 32768
    if vram_gib > 160.0 and ep_size is not None and ep_size >= 4:
        return 32768
    return 16384


def _resolved_auto_gc_keep_layers(vram_gib: float, ep_size: int | None, total_tokens: int) -> int:
    if ep_size is not None and ep_size > 2:
        return 0
    if _GPTOSS_AUTO_GC_KEEP_LAYERS is not None:
        return _GPTOSS_AUTO_GC_KEEP_LAYERS
    if vram_gib < 120.0 or total_tokens > 32768:
        return 0
    return _GPTOSS_AUTO_GC_DEFAULT_KEEP_LAYERS


def _auto_gc_skip_layer_indices(config, keep_layers: int) -> frozenset[int]:
    n_layers = getattr(config, "num_hidden_layers", None)
    if keep_layers <= 0 or not isinstance(n_layers, int) or n_layers <= keep_layers:
        return frozenset()
    layer_types = getattr(config, "layer_types", None)
    if isinstance(layer_types, (list, tuple)) and len(layer_types) == n_layers:
        full = [i for i in range(n_layers - 1, -1, -1) if layer_types[i] == "full_attention"]
        other = [i for i in range(n_layers - 1, -1, -1) if layer_types[i] != "full_attention"]
        return frozenset((full + other)[:keep_layers])
    return frozenset(range(n_layers - keep_layers, n_layers))


def _should_skip_auto_gc_layer(layer: nn.Module, vram_gib: float, ep_size: int | None, total_tokens: int) -> bool:
    keep = _resolved_auto_gc_keep_layers(vram_gib, ep_size, total_tokens)
    if keep <= 0:
        return False
    attn = getattr(layer, "self_attn", None)
    layer_idx = getattr(layer, "layer_idx", None)
    if layer_idx is None:
        layer_idx = getattr(attn, "layer_idx", None)
    cfg = getattr(layer, "config", None) or getattr(attn, "config", None)
    if not isinstance(layer_idx, int) or cfg is None:
        return False
    return layer_idx in _auto_gc_skip_layer_indices(cfg, keep)


def patch_gpt_oss_auto_gc() -> None:
    """Wrap ``GptOssDecoderLayer.forward`` with VRAM-aware RecomputeScope auto-GC when ``S > min_tokens``."""
    layer_cls = gpt_oss_modeling.GptOssDecoderLayer
    if getattr(layer_cls.forward, _AUTO_GC_ATTR, False):
        return
    original_forward = layer_cls.forward

    @functools.wraps(original_forward)
    def forward(self, hidden_states: torch.Tensor, *args, **kwargs):
        if (
            hidden_states.ndim >= 2
            and self.training
            and torch.is_grad_enabled()
            and not getattr(self, "gradient_checkpointing", False)
            and active_recompute_scope() is None
            and kwargs.get("past_key_values") is None
            and kwargs.get("cache") is None
            and kwargs.get("cache_params") is None
            and not any(hasattr(v, "get_seq_length") for v in args)
        ):
            ep_size = getattr(getattr(self, "mlp", None), "ep_size", None)
            vram_gib = _gpu_vram_gib(hidden_states.device)
            min_tokens = _resolved_auto_gc_min_tokens(vram_gib, ep_size)
            total_tokens = int(hidden_states.shape[0] * hidden_states.shape[1])
            if (
                min_tokens > 0
                and hidden_states.shape[1] > min_tokens
                and not _should_skip_auto_gc_layer(self, vram_gib, ep_size, total_tokens)
            ):

                def _run_ckpt(h: torch.Tensor):
                    return original_forward(self, h, *args, **kwargs)

                ckpt_in = (
                    hidden_states
                    if hidden_states.requires_grad or not any(p.requires_grad for p in self.parameters())
                    else hidden_states.detach().requires_grad_()
                )
                return _SCOPED_AUTO_CKPT(_run_ckpt, ckpt_in)
        return original_forward(self, hidden_states, *args, **kwargs)

    setattr(forward, _AUTO_GC_ATTR, True)
    patch_layer_forward(layer_cls, forward)


class EPGptOssMoELayer(EPMoELayerBase):
    HF_MODULE_NAMES = ("GptOssMLP",)
    FAMILY = GPT_OSS

    SUPPORTS_BIAS_BALANCING = True

    _ROUTER_ATTR = "router"

    def _adopt_routing(self, original_layer: nn.Module) -> None:
        super()._adopt_routing(original_layer)
        patch_gpt_oss_auto_gc()

    def _adopt_expert_compute(self, original_layer: nn.Module, experts: nn.Module) -> None:
        """GptOss latches its own interleaved clamped-SwiGLU combine instead of an activation. ``alpha`` and ``limit``
        are attributes, since a substituted default corrupts every expert's clamp."""
        self._gptoss_glu = GluCombine.gptoss(experts.alpha, experts.limit)

    def _adopt_expert_params(self, experts: nn.Module, weights_already_sharded: bool = False):
        """``gate_up_proj`` is interleaved ``[g0,u0,g1,u1,...]``. Grouped GEMM packs de-interleaved ``[gate | up]``
        contiguously (or split halves when ``HALO_GPTOSS_FUSED_MOE=0``) so ``grouped_mm`` avoids stride-2 slicing."""
        self._require_fused_experts(experts)
        start, end = self._local_expert_range(weights_already_sharded)

        if self.expert_tp_size > 1:
            self._adopt_expert_params_tp(experts, start, end)
            return

        local_gate_up = experts.gate_up_proj.data[start:end]
        if self._use_grouped_mm:
            gate, up = split_interleaved_gate_up(local_gate_up)
            if gptoss_fused_moe_enabled():
                self.gate_up_proj_gmm = nn.Parameter(torch.cat([gate, up], dim=-1).contiguous())
                if getattr(experts, "gate_up_proj_bias", None) is not None:
                    gate_bias, up_bias = split_interleaved_gate_up(experts.gate_up_proj_bias.data[start:end])
                    self.gate_up_proj_gmm_bias = nn.Parameter(torch.cat([gate_bias, up_bias], dim=-1).contiguous())
            else:
                self.gate_proj_gmm = nn.Parameter(gate.contiguous())
                self.up_proj_gmm = nn.Parameter(up.contiguous())
                if getattr(experts, "gate_up_proj_bias", None) is not None:
                    gate_bias, up_bias = split_interleaved_gate_up(experts.gate_up_proj_bias.data[start:end])
                    self.gate_proj_gmm_bias = nn.Parameter(gate_bias.contiguous())
                    self.up_proj_gmm_bias = nn.Parameter(up_bias.contiguous())
        else:
            self.gate_up_proj = nn.Parameter(local_gate_up.clone())
            if getattr(experts, "gate_up_proj_bias", None) is not None:
                self.gate_up_proj_bias = nn.Parameter(experts.gate_up_proj_bias.data[start:end].clone())

        self.down_proj = nn.Parameter(experts.down_proj.data[start:end].clone())
        if getattr(experts, "down_proj_bias", None) is not None:
            self.down_proj_bias = nn.Parameter(experts.down_proj_bias.data[start:end].clone())

    def _adopt_expert_params_tp(self, experts: nn.Module, start: int, end: int):
        """ETP-sharded params: de-interleave gate_up, shard the intermediate dim; ``down_proj`` shards on dim 1."""
        tp_rank = self.expert_tp_rank

        # [E, H, 2M] → two [E, H, M]; the biases likewise [E, 2M] → two [E, M].
        gate, up = split_interleaved_gate_up(experts.gate_up_proj.data[start:end])
        self.gate_proj = nn.Parameter(self._etp_narrow(gate.contiguous(), 2).clone())
        self.up_proj = nn.Parameter(self._etp_narrow(up.contiguous(), 2).clone())

        if getattr(experts, "gate_up_proj_bias", None) is not None:
            gate_bias, up_bias = split_interleaved_gate_up(experts.gate_up_proj_bias.data[start:end])
            self.gate_proj_bias = nn.Parameter(self._etp_narrow(gate_bias.contiguous(), 1).clone())
            self.up_proj_bias = nn.Parameter(self._etp_narrow(up_bias.contiguous(), 1).clone())

        full_down = experts.down_proj.data[start:end]
        self.down_proj = nn.Parameter(self._etp_narrow(full_down, 1).clone())

        if getattr(experts, "down_proj_bias", None) is not None and tp_rank == 0:
            self.down_proj_bias = nn.Parameter(experts.down_proj_bias.data[start:end].clone())

    def _glu_combine_name(self) -> str:
        """Never reaches the base GLU seam; every path calls its latched combine, eager under ``HALO_FUSED_GLU=0``."""
        return self._gptoss_glu.name if fused_glu_enabled() else "eager"

    def _gate_weights_at(self, router_logits: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
        """``GptOssTopKRouter`` weights at ``indices``: the softmax over the selected logits."""
        return F.softmax(router_logits.float().gather(-1, indices), dim=-1)

    def _route_with_bias(self, router_input: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Balanced routing through the adopted native ``router.bias``, entering via ``F.linear`` as at serving, so
        selection is the native top-k over bias-inclusive logits."""
        bias = self.router.bias
        logits = F.linear(router_input, self.router.weight, bias if bias is None else bias.to(router_input.dtype))
        experts, weights = self._biased_route(logits)
        return logits, weights, experts.long()

    def forward(self, hidden_states: torch.Tensor, **kwargs) -> tuple[torch.Tensor, torch.Tensor]:
        B, S, H = hidden_states.shape
        input_dtype = hidden_states.dtype
        flat = hidden_states.view(-1, H)

        bias = getattr(self, BALANCING_BIASES_ATTR, None)
        with torch.amp.autocast("cuda", enabled=False):
            router_input = self._router_input(flat)
            if bias is not None:
                logits, weights, experts = self._route_with_bias(router_input)
            else:
                router_out = self.router(router_input)
                if not (isinstance(router_out, tuple) and len(router_out) == 3):
                    raise RuntimeError(
                        f"GptOss router returned {type(router_out)} (expected a 3-tuple of "
                        f"logits/scores/indices) — transformers changed the router contract; "
                        f"update EPGptOssMoELayer."
                    )
                logits, weights, experts = router_out
                experts, weights = self._replay_router_choice(logits, experts.long(), weights.float())

        result = self._dispatch_compute_combine(flat, experts, weights, input_dtype)
        return result.view(B, S, H), logits.to(input_dtype)

    def _expert_forward(self, idx: int, x: torch.Tensor) -> torch.Tensor:
        """One local expert from this rank's layout: ETP keeps gate/up de-interleaved, every other mode interleaved."""
        if self.expert_tp_size > 1:
            gated = self._gptoss_glu(
                self._proj_with_bias(idx, x, "gate_proj"), self._proj_with_bias(idx, x, "up_proj")
            )
        else:
            gated = self._gptoss_glu(*split_interleaved_gate_up(self._proj_with_bias(idx, x, "gate_up_proj")))
        return self._proj_with_bias(idx, gated, "down_proj")

    def _proj_with_bias(self, idx: int, x: torch.Tensor, weight_attr: str) -> torch.Tensor:
        out = self._expert_proj_single(idx, x, weight_attr)
        bias = getattr(self, f"{weight_attr}_bias", None)
        return out if bias is None else out + bias[idx]

    def _deinterleaved_gate_up_attrs(self) -> tuple[str, str]:
        return ("gate_proj_gmm", "up_proj_gmm") if hasattr(self, "gate_proj_gmm") else ("gate_proj", "up_proj")

    def _warm_expert_kernels(self, device: torch.device, dtype: torch.dtype, hidden: int, top_k: int) -> None:
        was_warmed = self._expert_kernels_warmed
        super()._warm_expert_kernels(device, dtype, hidden, top_k)
        if was_warmed or not self._use_grouped_mm:
            return
        down_bias = getattr(self, "down_proj_bias", None)
        if hasattr(self, "gate_up_proj_gmm") and down_bias is not None:
            with (
                torch.inference_mode(False),
                torch.enable_grad(),
                torch.autograd.graph.saved_tensors_hooks(lambda t: t, lambda t: t),
            ):
                warm_fused_unpermute_bias(hidden, top_k, self.experts_per_rank, device, dtype, down_bias.dtype)

    def _compute_experts_grouped(self, tokens, experts, weights, output_dtype, *, recv_counts):
        down_bias = getattr(self, "down_proj_bias", None)
        if not (hasattr(self, "gate_up_proj_gmm") and down_bias is not None):
            return super()._compute_experts_grouped(tokens, experts, weights, output_dtype, recv_counts=recv_counts)
        sorted_tokens, offs, sorted_token_idx, sorted_weights, sorted_expert_ids, inv_map = (
            self._sort_tokens_for_grouped_mm(tokens, experts, weights, recv_counts=recv_counts)
        )
        with torch.amp.autocast("cuda", dtype=output_dtype):
            expert_out = self._grouped_expert_ffn(
                sorted_tokens, offs, sorted_expert_ids, output_dtype, apply_down_bias=False
            )
        return fused_unpermute_with_expert_bias(
            expert_out.to(output_dtype).contiguous(),
            down_bias,
            sorted_weights.to(output_dtype),
            sorted_token_idx,
            inv_map,
            sorted_expert_ids,
            offs,
        )

    def _grouped_expert_ffn(
        self,
        sorted_tokens: torch.Tensor,
        offs: torch.Tensor,
        sorted_expert_ids: torch.Tensor,
        output_dtype: torch.dtype,
        *,
        apply_down_bias: bool = True,
    ) -> torch.Tensor:
        """Two grouped GEMMs (packed ``[gate | up]``, ``down``) + zero-alloc fused bias, or legacy 3-GEMM split."""
        if hasattr(self, "gate_up_proj_gmm"):
            gate_up = self._expert_proj(sorted_tokens, "gate_up_proj_gmm", offs, output_dtype)
            gate_up_bias = getattr(self, "gate_up_proj_gmm_bias", None)
            gated = fused_packed_gptoss_glu_bias(
                gate_up,
                gate_up_bias,
                sorted_expert_ids,
                offs,
                self._gptoss_glu.alpha,
                self._gptoss_glu.limit,
            )
            down = self._expert_proj(gated.to(output_dtype), "down_proj", offs, output_dtype)
            if not apply_down_bias:
                return down
            down_bias = getattr(self, "down_proj_bias", None)
            return add_expert_bias_inplace(down, down_bias, sorted_expert_ids, offs)

        gate_attr, up_attr = self._deinterleaved_gate_up_attrs()
        gate = self._grouped_proj_with_bias(sorted_tokens, gate_attr, offs, output_dtype, sorted_expert_ids)
        up = self._grouped_proj_with_bias(sorted_tokens, up_attr, offs, output_dtype, sorted_expert_ids)
        gated = self._gptoss_glu(gate, up)
        return self._grouped_proj_with_bias(gated.to(output_dtype), "down_proj", offs, output_dtype, sorted_expert_ids)

    def _grouped_proj_with_bias(
        self, x: torch.Tensor, weight_attr: str, offs: torch.Tensor, out_dtype: torch.dtype, eids: torch.Tensor
    ) -> torch.Tensor:
        out = self._expert_proj(x, weight_attr, offs, out_dtype)
        bias = getattr(self, f"{weight_attr}_bias", None)
        # MoEExpertBiasGather's backward is an atomic-free GEMM: index_add's value, no bf16 atomic.
        return out if bias is None else out + MoEExpertBiasGather.apply(bias, eids)

    def _warm_expert_activation(self, gate_up: torch.Tensor) -> torch.Tensor:
        """Warm the activation in the layout the compute path hands it."""
        if hasattr(self, "gate_up_proj_gmm"):
            return self._gptoss_glu.packed(gate_up)
        if self._use_grouped_mm or self.expert_tp_size > 1:
            gate, up = (half.contiguous() for half in gate_up.chunk(2, dim=-1))
        else:
            gate, up = split_interleaved_gate_up(gate_up)
        return self._gptoss_glu(gate, up)
