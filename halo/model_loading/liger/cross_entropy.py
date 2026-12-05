"""Liger-backed cross-entropy scoped to ``transformers.loss.loss_utils``, the fused-loss forward every
toolkit causal-LM spec installs, and the fused head loss a caller scoring hidden states itself runs."""

from __future__ import annotations

import functools
from collections.abc import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
from liger_kernel.transformers import LigerCrossEntropyLoss
from liger_kernel.transformers.functional import liger_fused_linear_cross_entropy
from liger_kernel.transformers.model.loss_utils import LigerForCausalLMLoss, unpack_cross_entropy_result
from liger_kernel.transformers.model.output_classes import LigerMoeCausalLMOutputWithPast
from transformers.loss import loss_utils

from halo.kernels.logprobs import LABEL_IGNORE_INDEX, chunked_token_sum, cross_entropy_sum, logit_chunk_rows
from halo.models.head_transform import HeadTransform, resolve_head_transform, resolve_head_transform_spec
from halo.models.introspection.config_access import get_config_field
from halo.models.introspection.unwrapping import base_transformers_model
from halo.models.upstream.upstream_guard import resolve_cache_name, takes_legacy_cache_names

# Captured before any patch so the CPU / unsupported-kwarg fallback below cannot recurse.
_TORCH_CROSS_ENTROPY = F.cross_entropy


@functools.lru_cache(maxsize=1)
def _default_ce():
    return LigerCrossEntropyLoss(ignore_index=LABEL_IGNORE_INDEX, reduction="mean")


def liger_cross_entropy(
    input: torch.Tensor,
    target: torch.Tensor,
    weight: torch.Tensor | None = None,
    size_average: bool | None = None,
    ignore_index: int = LABEL_IGNORE_INDEX,
    reduce: bool | None = None,
    reduction: str = "mean",
    label_smoothing: float = 0.0,
) -> torch.Tensor:
    """Drop-in ``F.cross_entropy`` backed by Liger; CPU tensors and deprecated ``size_average``/``reduce`` stay on
    torch, as Liger is Triton/CUDA-only."""
    if not input.is_cuda or size_average is not None or reduce is not None:
        return _TORCH_CROSS_ENTROPY(
            input,
            target,
            weight=weight,
            size_average=size_average,
            ignore_index=ignore_index,
            reduce=reduce,
            reduction=reduction,
            label_smoothing=label_smoothing,
        )
    if weight is not None or (ignore_index, reduction, label_smoothing) != (LABEL_IGNORE_INDEX, "mean", 0.0):
        return LigerCrossEntropyLoss(
            weight=weight,
            ignore_index=ignore_index,
            reduction=reduction,
            label_smoothing=label_smoothing,
        )(input, target)
    return _default_ce()(input, target)


class _AttributeOverride:
    """Read-through view of a module with attributes replaced; writes reach the wrapped module, so a later writer
    through ``torch.nn`` (upstream Liger's appliers) mutates the real one."""

    def __init__(self, wrapped, **overrides):
        object.__setattr__(self, "_wrapped", wrapped)
        object.__setattr__(self, "_overrides", overrides)

    def __getattr__(self, name: str):
        overrides = self.__dict__["_overrides"]
        return overrides[name] if name in overrides else getattr(self.__dict__["_wrapped"], name)

    def __setattr__(self, name: str, value) -> None:
        setattr(self.__dict__["_wrapped"], name, value)


# ``loss_utils`` reaches cross-entropy only as ``nn.functional.cross_entropy``, so overriding its ``nn`` global
# redirects that call alone. Assigning ``torch.nn.functional.cross_entropy`` would swap the kernel process-wide,
# including CP's fp32 loss and any 3-D or soft-target call, which this replacement cannot serve.
_LOSS_UTILS_NN = _AttributeOverride(
    nn, functional=_AttributeOverride(nn.functional, cross_entropy=liger_cross_entropy)
)


def patch_loss_utils_cross_entropy() -> None:
    """Route ``transformers.loss.loss_utils``' cross-entropy through Liger. Idempotent."""
    loss_utils.nn = _LOSS_UTILS_NN


def _resolve_fused_scoring(model: nn.Module, skip_logits: bool | None, has_labels: bool) -> tuple[bool, HeadTransform]:
    """Whether a forward scores through the fused loss (unset, a training forward with labels does), and the family's
    head transform; checked before the backbone runs."""
    if skip_logits and not has_labels:
        raise ValueError("skip_logits is True, but labels and shift_labels are None")
    if skip_logits is None:
        skip_logits = model.training and has_labels
    transform = resolve_head_transform_spec(type(model)).transform(model.config)
    if skip_logits and (transform.softcap is not None or transform.vocab_size is not None):
        raise ValueError(
            f"Liger fused_linear_cross_entropy cannot reproduce the head of {type(model).__name__} "
            f"({transform}): the fused loss contracts the hidden states with lm_head.weight directly, "
            f"so a softcap or a vocabulary cut would be dropped. Set fused_linear_cross_entropy: false "
            f"in liger_kernel_config."
        )
    return skip_logits, transform


def _resolve_router_logits_flag(model: nn.Module, explicit: bool | None, router_aux_loss_in_head: bool) -> bool | None:
    """The ``output_router_logits`` to forward as the family's head does: an explicit value as given, True where only
    the config asks, else ``None`` (the backbone resolves an omitted flag from the config)."""
    requested = explicit if explicit is not None else get_config_field(model.config, "output_router_logits", False)
    if requested and router_aux_loss_in_head:
        raise ValueError(
            f"Liger fused_linear_cross_entropy on {type(model).__name__} requires "
            f"output_router_logits=False: the fused loss replaces the lm_head projection the "
            f"family's own head runs before assembling a router aux loss, so nothing would add "
            f"that term to the objective. Use moe_balancing: bias_update (or none), or set "
            f"fused_linear_cross_entropy: false in liger_kernel_config."
        )
    if explicit is not None:
        return explicit
    return True if requested else None


def _fused_causal_lm_loss(
    model: nn.Module, transform, hidden_states: torch.Tensor, labels, shift_labels, kwargs: dict
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """The fused loss and token accuracy over the kept hidden states, the logit scale folded onto them."""
    if getattr(model.lm_head, "bias", None) is not None:
        raise ValueError(
            f"Liger fused_linear_cross_entropy computes logits from lm_head.weight alone, but "
            f"{type(model).__name__} carries an lm_head bias — the fused loss would silently "
            f"differ from the unfused one. Set fused_linear_cross_entropy: false for this "
            f"checkpoint."
        )
    # LigerForCausalLMLoss applies the shift, the `num_items_in_batch` normalisation matching ForCausalLMLoss (a mean
    # would normalise per-rank, scaling the loss by world_size), and the token accuracy TRL reads under
    # use_liger_kernel.
    fused_hidden_states = transform.scale_hidden(hidden_states)
    if transform.logit_scale is not None:
        fused_hidden_states = fused_hidden_states * transform.logit_scale
    result = LigerForCausalLMLoss(
        hidden_states=fused_hidden_states,
        lm_head_weight=model.lm_head.weight,
        labels=labels,
        shift_labels=shift_labels,
        # Off the head, as a composite wrapper's `config.hidden_size` is the wrapper's.
        hidden_size=model.lm_head.weight.shape[-1],
        **kwargs,
    )
    loss, _, token_accuracy, _ = unpack_cross_entropy_result(result)
    return loss, token_accuracy


def build_lce_forward(router_aux_loss_in_head: bool = False, fp32_logits: bool = False) -> Callable:
    """A fused-loss ``forward`` applying the family's head transform. A logit scale folds onto the hidden states
    (``(s·h) @ Wᵀ == s·(h @ Wᵀ)``), bit-exact in bf16 for power-of-two scales; a softcap or vocabulary cut is refused.
    ``router_aux_loss_in_head`` refuses ``output_router_logits``, since nothing would add that term to the
    objective. ``fp32_logits`` casts the logits of a forward that returns them, as the family's own head does. The
    backbone takes and returns the cache under the name its forward declares, since remote code keeps the legacy one."""

    @takes_legacy_cache_names
    def lce_forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache=None,
        inputs_embeds: torch.FloatTensor | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        skip_logits: bool | None = None,
        **kwargs,
    ) -> LigerMoeCausalLMOutputWithPast:
        shift_labels = kwargs.pop("shift_labels", None)
        # From kwargs: `honors_router_logits_flag` looks for this parameter on the forward, and declaring it would
        # report that a family whose head lacks it honors the flag, moving its router balancing off `bias_update`.
        explicit_router_logits = kwargs.pop("output_router_logits", None)
        skip_logits, transform = _resolve_fused_scoring(
            self, skip_logits, labels is not None or shift_labels is not None
        )
        router_logits_flag = _resolve_router_logits_flag(self, explicit_router_logits, router_aux_loss_in_head)
        if router_logits_flag is not None:
            kwargs["output_router_logits"] = router_logits_flag

        cache_name = resolve_cache_name(self.model.forward)
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            **{cache_name: cache},
            **kwargs,
        )

        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        kept_hidden_states = outputs.last_hidden_state[:, slice_indices, :]
        logits = loss = token_accuracy = None
        if skip_logits:
            loss, token_accuracy = _fused_causal_lm_loss(
                self, transform, kept_hidden_states, labels, shift_labels, kwargs
            )
        else:
            logits = transform.project(self.lm_head, kept_hidden_states)
            if fp32_logits:
                logits = logits.float()
            if labels is not None or shift_labels is not None:
                loss = self.loss_function(
                    logits=logits, labels=labels, shift_labels=shift_labels, vocab_size=logits.shape[-1], **kwargs
                )

        # Liger's own output class: TRL reads token_accuracy off it whenever use_liger_kernel is on.
        return LigerMoeCausalLMOutputWithPast(
            loss=loss,
            aux_loss=None,
            token_accuracy=token_accuracy,
            logits=logits,
            cache=getattr(outputs, cache_name),
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            router_logits=getattr(outputs, "router_logits", None),
        )

    return lce_forward


# ~1.56 GiB transient logits -> chunk_rows=4096 at V=201088 bf16 (1 chunk @ 1k/4k, 2 @ 8k, 3 @ 16k, 6 @ 32k).
_GPTOSS_FLCE_TARGET_BYTES = 1600 << 20


def _gptoss_flce_chunk_rows(n_tokens: int, vocab_size: int, elem_bytes: int) -> int:
    """Power-of-two token chunk keeping transient logits within ``_GPTOSS_FLCE_TARGET_BYTES``."""
    if n_tokens <= 0 or vocab_size <= 0:
        return 1
    max_rows = max(1, _GPTOSS_FLCE_TARGET_BYTES // max(vocab_size * elem_bytes, 1))
    return min(n_tokens, 1 << (max_rows.bit_length() - 1))


class _ChunkedGptOssFusedCE(torch.autograd.Function):
    """Chunked lm_head + LigerCrossEntropyLoss over pre-filtered valid tokens: single bf16 GEMM at 1k/4k,
    in-place bf16 addmm_ across 2-6 chunks at 8k-32k, zero fp32 dW copy, and single backward grad scaling."""

    @staticmethod
    def forward(
        ctx,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        targets: torch.Tensor,
        ignore_index: int,
        inv_norm: torch.Tensor,
        chunk_rows: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        n_tokens = hidden.shape[0]
        total_loss = torch.zeros((), device=hidden.device, dtype=torch.float32)
        correct = torch.zeros((), device=hidden.device, dtype=torch.long)
        need_h, need_w = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        w_mat = weight.detach() if weight.dtype == hidden.dtype else weight.detach().to(hidden.dtype)
        grad_h = torch.empty_like(hidden) if need_h else None
        grad_w = torch.empty_like(w_mat) if need_w else None
        ce_fn = LigerCrossEntropyLoss(ignore_index=ignore_index, reduction="none")

        for start in range(0, n_tokens, chunk_rows):
            end = min(start + chunk_rows, n_tokens)
            h_c, t_c = hidden[start:end].detach(), targets[start:end]
            with torch.enable_grad():
                logits = F.linear(h_c, w_mat)
                with torch.no_grad():
                    # Pre-filtered valid tokens: no mask indexing / aten::nonzero host sync.
                    correct.add_((logits.detach().argmax(dim=-1) == t_c).sum())
                logits.requires_grad_(need_h or need_w)
                chunk_loss = ce_fn(logits, t_c).float().sum()
                if need_h or need_w:
                    g_logits = torch.autograd.grad(chunk_loss, logits)[0]
                    if g_logits.dtype != hidden.dtype:
                        g_logits = g_logits.to(hidden.dtype)
                    del logits
                    if need_h:
                        torch.mm(g_logits, w_mat, out=grad_h[start:end])
                    if need_w:
                        if start == 0:
                            torch.mm(g_logits.T, h_c, out=grad_w)
                        else:
                            grad_w.addmm_(g_logits.T, h_c)
                    del g_logits
                else:
                    del logits
            total_loss.add_(chunk_loss.detach().float())
            del chunk_loss

        loss_out = total_loss * inv_norm
        token_acc = correct.float() / float(n_tokens)
        grad_w_out = grad_w if (grad_w is None or grad_w.dtype == weight.dtype) else grad_w.to(weight.dtype)
        ctx.save_for_backward(grad_h, grad_w_out, inv_norm)
        return loss_out, token_acc

    @staticmethod
    def backward(ctx, grad_loss: torch.Tensor, _grad_acc):
        grad_h, grad_w, inv_norm = ctx.saved_tensors
        scale = grad_loss.float() * inv_norm
        if grad_h is not None:
            grad_h.mul_(scale.to(grad_h.dtype))
        if grad_w is not None:
            grad_w.mul_(scale.to(grad_w.dtype))
        return grad_h, grad_w, None, None, None, None


def _gptoss_flce_loss(
    hidden_states: torch.Tensor,
    lm_head_weight: torch.Tensor,
    labels: torch.Tensor | None,
    shift_labels: torch.Tensor | None,
    num_items_in_batch: torch.Tensor | int | None,
    ignore_index: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Shift-then-filter valid-token chunked Liger CE matching ``ForCausalLMLoss`` denominator and graph connectivity."""
    hidden_size = hidden_states.shape[-1]
    if shift_labels is None:
        flat_hidden = hidden_states[..., :-1, :].reshape(-1, hidden_size)
        flat_labels = labels[..., 1:].reshape(-1)
    else:
        flat_hidden = hidden_states.reshape(-1, hidden_size)
        flat_labels = shift_labels.reshape(-1)

    valid_idx = (flat_labels != ignore_index).nonzero(as_tuple=False).squeeze(-1)
    valid_count = int(valid_idx.shape[0])
    if valid_count == 0:
        zero_loss = (hidden_states.sum() * 0.0).float() + (lm_head_weight.sum() * 0.0).float()
        zero_acc = torch.zeros((), device=hidden_states.device, dtype=torch.float32)
        return zero_loss, zero_acc

    valid_labels = flat_labels.index_select(0, valid_idx).contiguous()
    valid_hidden = flat_hidden.index_select(0, valid_idx).contiguous()
    if torch.is_autocast_enabled("cuda"):
        cast_dtype = torch.get_autocast_dtype("cuda")
        if valid_hidden.dtype != cast_dtype:
            valid_hidden = valid_hidden.to(cast_dtype)
    elif valid_hidden.dtype != lm_head_weight.dtype:
        valid_hidden = valid_hidden.to(lm_head_weight.dtype)

    if num_items_in_batch is not None:
        denom = (
            num_items_in_batch.to(device=valid_hidden.device, dtype=torch.float32)
            if torch.is_tensor(num_items_in_batch)
            else torch.tensor(float(num_items_in_batch), device=valid_hidden.device, dtype=torch.float32)
        )
        inv_norm = torch.where(denom > 0, 1.0 / denom.clamp_min(1.0), torch.zeros_like(denom))
    else:
        inv_norm = torch.tensor(1.0 / float(valid_count), device=valid_hidden.device, dtype=torch.float32)

    chunk_rows = _gptoss_flce_chunk_rows(valid_count, lm_head_weight.shape[0], valid_hidden.element_size())
    return _ChunkedGptOssFusedCE.apply(valid_hidden, lm_head_weight, valid_labels, ignore_index, inv_norm, chunk_rows)


def build_aux_loss_lce_forward(load_balancing_loss_fn: Callable) -> Callable:
    """Fused-loss forward for MoE heads that add ``router_aux_loss_coef * load_balancing_loss_func(...)`` (GptOss).
    Declares ``output_router_logits`` (keeping ``honors_router_logits_flag`` True) and ``skip_logits``, translates
    legacy ``past_key_values``/``cache_params`` via ``@takes_legacy_cache_names``, and pre-filters ignored ``-100``
    targets after shifting on CUDA training forwards."""

    @takes_legacy_cache_names
    def aux_loss_lce_forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache=None,
        inputs_embeds: torch.Tensor | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        output_router_logits: bool | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        skip_logits: bool | None = None,
        **kwargs,
    ) -> LigerMoeCausalLMOutputWithPast:
        shift_labels = kwargs.pop("shift_labels", None)
        has_labels = labels is not None or shift_labels is not None
        skip_logits, transform = _resolve_fused_scoring(self, skip_logits, has_labels)
        resolved_router_logits = (
            output_router_logits
            if output_router_logits is not None
            else get_config_field(self.config, "output_router_logits", False)
        )

        loss_kwargs: dict = {}
        for key in ("num_items_in_batch", "ignore_index", "label_smoothing", "return_z_loss", "use_token_scaling"):
            if key in kwargs:
                loss_kwargs[key] = kwargs.pop(key)
        kwargs.pop("return_token_accuracy", None)

        cache_name = resolve_cache_name(self.model.forward)
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_router_logits=resolved_router_logits,
            **{cache_name: cache},
            **kwargs,
        )

        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        kept_hidden_states = outputs.last_hidden_state[:, slice_indices, :]
        logits = loss = token_accuracy = None
        if skip_logits:
            head = self.lm_head
            can_fast_flce = (
                kept_hidden_states.is_cuda
                and isinstance(head, nn.Linear)
                and type(head).forward is nn.Linear.forward
                and head.bias is None
                and type(head.weight.data) is torch.Tensor
                and not hasattr(head.weight, "_local_tensor")
                and transform.hidden_scale is None
                and transform.logit_scale is None
                and transform.softcap is None
                and transform.vocab_size is None
                and not loss_kwargs.get("use_token_scaling", False)
                and loss_kwargs.get("label_smoothing", 0.0) == 0.0
                and not loss_kwargs.get("return_z_loss", False)
            )
            if can_fast_flce:
                loss, token_accuracy = _gptoss_flce_loss(
                    kept_hidden_states,
                    head.weight,
                    labels,
                    shift_labels,
                    loss_kwargs.get("num_items_in_batch"),
                    loss_kwargs.get("ignore_index", LABEL_IGNORE_INDEX),
                )
            else:
                loss, token_accuracy = _fused_causal_lm_loss(
                    self, transform, kept_hidden_states, labels, shift_labels, loss_kwargs
                )
        else:
            logits = transform.project(self.lm_head, kept_hidden_states)
            if has_labels:
                unfused_loss_kwargs = {
                    k: v for k, v in loss_kwargs.items() if k not in ("use_token_scaling", "return_z_loss")
                }
                loss = self.loss_function(
                    logits=logits,
                    labels=labels,
                    shift_labels=shift_labels,
                    vocab_size=logits.shape[-1],
                    **unfused_loss_kwargs,
                )

        aux_loss = None
        if resolved_router_logits:
            aux_loss = load_balancing_loss_fn(
                outputs.router_logits,
                self.num_experts,
                self.num_experts_per_tok,
                attention_mask,
            )
            if loss is not None:
                loss = loss + self.router_aux_loss_coef * aux_loss.to(loss.device)

        return LigerMoeCausalLMOutputWithPast(
            loss=loss,
            aux_loss=aux_loss,
            token_accuracy=token_accuracy,
            logits=logits,
            cache=getattr(outputs, cache_name),
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            router_logits=outputs.router_logits,
        )

    return aux_loss_lce_forward


class FusedHeadLossUnavailable(ValueError):
    """Liger's fused linear cross-entropy cannot reproduce a model's head path; the message says why."""


def fused_head_ce_sum(
    head: nn.Linear,
    transform: HeadTransform,
    hidden: torch.Tensor,
    targets: torch.Tensor,
    *,
    frozen_head: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The fp32 cross-entropy summed over the rows of ``hidden`` under ``transform.project(head, hidden)``, and each
    supervised row's argmax (``-1`` when ignored), through Liger's fused linear cross-entropy: a loop over row chunks,
    each a head GEMM and a Triton cross-entropy kernel that writes the gradients in the forward, so no ``[N, V]`` logits
    plane exists. A logit scale needs a bias-free head; the softcap runs in the cross-entropy kernel. ``frozen_head``
    leaves the head out of the graph, as Liger keys the weight gradient on the weight's ``requires_grad``."""
    weight, bias = transform.kept_rows(head.weight, head.bias)
    if frozen_head:
        weight, bias = weight.detach(), None if bias is None else bias.detach()
    fused_hidden = transform.scale_hidden(hidden)
    if transform.logit_scale is not None:
        fused_hidden = fused_hidden * transform.logit_scale
    result = liger_fused_linear_cross_entropy(
        fused_hidden,
        weight,
        targets,
        bias,
        ignore_index=LABEL_IGNORE_INDEX,
        reduction="sum",
        softcap=transform.softcap,
        accum_dtype=torch.float32,
        return_predicted_tokens=True,
    )
    return result.loss, result.predicted_tokens


def fused_head_loss(model: nn.Module) -> Callable[[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]:
    """:func:`fused_head_ce_sum` bound to ``model``'s head. Raises :class:`FusedHeadLossUnavailable` on a PEFT tuner or
    a low-precision module on the output embedding, an unverifiable head path, or a logit scale over a biased head."""
    base = base_transformers_model(model)
    head = base.get_output_embeddings()
    if not isinstance(head, nn.Linear) or type(head).forward is not nn.Linear.forward:
        raise FusedHeadLossUnavailable(
            f"{type(base).__name__}'s output embedding is a {type(head).__name__}, not a plain nn.Linear"
        )
    if any(getattr(module, "base_layer", None) is head for module in base.modules()):
        raise FusedHeadLossUnavailable(
            f"a PEFT tuner wraps {type(base).__name__}'s output embedding, whose delta the kernel would drop"
        )
    try:
        transform = resolve_head_transform(base)
    except (TypeError, ValueError) as error:
        raise FusedHeadLossUnavailable(str(error)) from error
    if transform.logit_scale is not None and head.bias is not None:
        raise FusedHeadLossUnavailable(
            f"{type(base).__name__}'s logit scale multiplies a biased head, so it cannot fold onto the hidden states"
        )
    return functools.partial(fused_head_ce_sum, head, transform)


def head_token_ce_sum(model: nn.Module, *, fused: bool) -> Callable[..., torch.Tensor]:
    """``(hidden [N, H], targets [N], *, frozen_head) -> fp32 CE sum`` under ``model``'s head path, for hidden states
    the forward's own loss does not score: Liger's fused linear cross-entropy where ``fused`` and the rows sit on a GPU,
    else chunked fp32 logits, the fallback CP and PP use. An empty plane skips Liger, whose chunking divides by its
    length."""
    base = base_transformers_model(model)
    head = base.get_output_embeddings()
    transform = resolve_head_transform(base)
    chunk_rows = logit_chunk_rows(head.out_features)
    fused_loss = fused_head_loss(base) if fused else None

    def chunk_ce(frozen_head: bool, hidden: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        project = head
        if frozen_head:
            weight, bias = head.weight.detach(), None if head.bias is None else head.bias.detach()
            project = functools.partial(F.linear, weight=weight, bias=bias)
        return cross_entropy_sum(transform.project(project, hidden), targets)

    def score(hidden: torch.Tensor, targets: torch.Tensor, *, frozen_head: bool = False) -> torch.Tensor:
        if fused_loss is not None and hidden.is_cuda and targets.numel() > 0:
            return fused_loss(hidden, targets, frozen_head=frozen_head)[0]
        return chunked_token_sum(functools.partial(chunk_ce, frozen_head), hidden, targets, chunk_rows)

    return score
