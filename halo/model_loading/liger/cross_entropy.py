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
_FLCE_TARGET_BYTES = 256 << 20
_FLCE_SMALL_SEQ_TARGET_BYTES = 512 << 20


@functools.lru_cache(maxsize=1)
def _default_ce():
    return LigerCrossEntropyLoss(ignore_index=LABEL_IGNORE_INDEX, reduction="mean")


@functools.lru_cache(maxsize=1)
def _direct_liger_ce():
    """Return ``(kernel, max_fused_size, infer_device_arch, is_hip)`` for single-pass Liger CE, or ``None``."""
    try:
        from liger_kernel.ops import cross_entropy as lce_ops  # noqa: PLC0415
    except ImportError:
        return None
    kernel = getattr(lce_ops, "liger_cross_entropy_kernel", None)
    max_fused = getattr(lce_ops, "MAX_FUSED_SIZE", None)
    if kernel is None or max_fused is None:
        return None
    infer_arch = getattr(lce_ops, "infer_device_arch", lambda: "")
    is_hip_fn = getattr(lce_ops, "is_hip", lambda: False)
    return kernel, int(max_fused), infer_arch, is_hip_fn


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


def _flce_chunk_rows(n_tokens: int, vocab_size: int, elem_bytes: int) -> int:
    """Power-of-two token chunk: 512 MiB budget up to 4k tokens, 256 MiB above for long-seq headroom."""
    if n_tokens <= 0 or vocab_size <= 0:
        return 1
    budget = _FLCE_SMALL_SEQ_TARGET_BYTES if n_tokens <= 4096 else _FLCE_TARGET_BYTES
    max_rows = max(1, budget // max(vocab_size * elem_bytes, 1))
    return min(n_tokens, 1 << (max_rows.bit_length() - 1))


class _ChunkedSoftcapFusedCE(torch.autograd.Function):
    """Chunked linear + single-pass softcap Liger CE with immediate buffer release and folded backward scale."""

    @staticmethod
    def forward(ctx, hidden, weight, targets, softcap, ignore_index, normalizer, chunk_rows, all_valid=False):
        n_tokens = hidden.shape[0]
        total_loss = torch.zeros((), device=hidden.device, dtype=torch.float32)
        correct = torch.zeros((), device=hidden.device, dtype=torch.float32)
        valid_count = None if all_valid else torch.zeros((), device=hidden.device, dtype=torch.long)
        need_h, need_w = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        need_grad = need_h or need_w
        w_mat = weight.detach() if weight.dtype == hidden.dtype else weight.detach().to(hidden.dtype)
        grad_h = torch.empty_like(hidden) if need_h else None
        grad_w = (torch.empty_like(w_mat) if n_tokens > 0 else torch.zeros_like(w_mat)) if need_w else None
        direct = _direct_liger_ce() if hidden.is_cuda else None
        vocab_size = w_mat.shape[0]
        inv_norm = 1.0 / normalizer if normalizer > 0.0 else 0.0
        if direct is not None:
            ce_kernel, max_fused, infer_arch, is_hip_fn = direct
            block_size = min(max_fused, 1 << (max(vocab_size, 1) - 1).bit_length())
            if is_hip_fn():
                ce_num_warps = 16
            else:
                ce_num_warps = 8 if (hidden.element_size() == 2 and str(infer_arch()).startswith("blackwell")) else 32
            for start in range(0, n_tokens, chunk_rows):
                end = min(start + chunk_rows, n_tokens)
                h_c = hidden[start:end].detach()
                t_c = targets[start:end]
                if t_c.stride(-1) != 1:
                    t_c = t_c.contiguous()
                n_rows = end - start
                logits = F.linear(h_c, w_mat)
                loss_1d = torch.zeros(n_rows, dtype=torch.float32, device=logits.device)
                acc_1d = torch.zeros(n_rows, dtype=torch.float32, device=logits.device)
                ce_kernel[(n_rows,)](
                    X_ptr=logits,
                    X_stride=logits.stride(-2),
                    Y_ptr=t_c,
                    Y_stride=t_c.stride(-1),
                    weight_ptr=None,
                    loss_ptr=loss_1d,
                    z_loss_ptr=None,
                    loss_stride=loss_1d.stride(-1),
                    token_accuracy_ptr=acc_1d,
                    token_accuracy_stride=acc_1d.stride(-1),
                    predicted_tokens_ptr=None,
                    predicted_tokens_stride=0,
                    n_cols=vocab_size,
                    n_non_ignore=1,
                    sum_non_ignore_weight=1.0,
                    ignore_index=ignore_index,
                    weight_sum=0.0,
                    lse_square_scale=0.0,
                    label_smoothing=0.0,
                    reduction="none",
                    softcap=softcap,
                    RETURN_Z_LOSS=False,
                    RETURN_TOKEN_ACCURACY=True,
                    RETURN_PREDICTED_TOKENS=False,
                    BLOCK_SIZE=block_size,
                    HAS_WEIGHT=False,
                    HAS_SOFTCAPPING=True,
                    HAS_GRADIENTS=need_grad,
                    num_warps=ce_num_warps,
                )
                total_loss.add_(loss_1d.float().sum())
                correct.add_(acc_1d.sum())
                if not all_valid:
                    valid_count.add_((t_c != ignore_index).sum())
                if need_h:
                    torch.mm(logits, w_mat, out=grad_h[start:end])
                if need_w:
                    if start == 0:
                        torch.mm(logits.T, h_c, out=grad_w)
                    else:
                        grad_w.addmm_(logits.T, h_c)
                del logits, loss_1d, acc_1d
        else:
            ce_fn = LigerCrossEntropyLoss(ignore_index=ignore_index, reduction="none", softcap=softcap)
            for start in range(0, n_tokens, chunk_rows):
                end = min(start + chunk_rows, n_tokens)
                h_c, t_c = hidden[start:end].detach(), targets[start:end]
                with torch.enable_grad():
                    logits = F.linear(h_c, w_mat)
                    with torch.no_grad():
                        if all_valid:
                            correct.add_((logits.detach().argmax(dim=-1) == t_c).sum().float())
                        elif ignore_index < 0:
                            valid_count.add_((t_c != ignore_index).sum())
                            correct.add_((logits.detach().argmax(dim=-1) == t_c).sum().float())
                        else:
                            mask = t_c != ignore_index
                            valid_count.add_(mask.sum())
                            correct.add_((logits.detach().argmax(dim=-1)[mask] == t_c[mask]).sum().float())
                    logits.requires_grad_(need_grad)
                    chunk_loss = ce_fn(logits, t_c).float().sum()
                    if need_grad:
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
                total_loss.add_(chunk_loss.detach())
                del chunk_loss
        loss_out = total_loss * inv_norm if normalizer > 0.0 else total_loss
        denom = float(max(n_tokens, 1)) if all_valid else valid_count.clamp(min=1).float()
        token_acc = correct / denom
        ctx.inv_norm = inv_norm
        grad_w_out = grad_w if (grad_w is None or grad_w.dtype == weight.dtype) else grad_w.to(weight.dtype)
        ctx.save_for_backward(grad_h, grad_w_out)
        return loss_out, token_acc

    @staticmethod
    def backward(ctx, grad_loss, _grad_acc):
        grad_h, grad_w = ctx.saved_tensors
        scale = grad_loss.float() * ctx.inv_norm
        if grad_h is not None:
            grad_h.mul_(scale)
        if grad_w is not None:
            grad_w.mul_(scale)
        return (grad_h, grad_w, None, None, None, None, None, None)


def _resolve_fused_scoring(model: nn.Module, skip_logits: bool | None, has_labels: bool) -> tuple[bool, HeadTransform]:
    """Whether a forward scores through the fused loss (unset, a training forward with labels does), and the family's
    head transform; checked before the backbone runs."""
    if skip_logits and not has_labels:
        raise ValueError("skip_logits is True, but labels and shift_labels are None")
    if skip_logits is None:
        skip_logits = model.training and has_labels
    transform = resolve_head_transform_spec(type(model)).transform(model.config)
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
    weight, _ = transform.kept_rows(model.lm_head.weight, None)
    hidden_size, vocab_size = weight.shape[-1], weight.shape[0]
    if (
        fused_hidden_states.is_cuda
        and transform.softcap is not None
        and isinstance(model.lm_head, nn.Linear)
        and type(model.lm_head).forward is nn.Linear.forward
        and not kwargs.get("return_z_loss", False)
        and kwargs.get("label_smoothing", 0.0) == 0.0
        and not type(weight.data).__module__.startswith("torch.distributed")
        and not hasattr(weight, "_local_tensor")
    ):
        if shift_labels is None:
            shift_h = fused_hidden_states[..., :-1, :].reshape(-1, hidden_size)
            shift_t = labels[..., 1:].reshape(-1)
        else:
            shift_h = fused_hidden_states.reshape(-1, hidden_size)
            shift_t = shift_labels.reshape(-1)
        ign = kwargs.get("ignore_index", LABEL_IGNORE_INDEX)
        valid_idx = (shift_t != ign).nonzero(as_tuple=False).squeeze(-1)
        valid_count = int(valid_idx.shape[0])
        if valid_count == 0:
            zero_loss = (fused_hidden_states.sum() * 0.0).float() + (weight.sum() * 0.0).float()
            return zero_loss, torch.zeros((), device=fused_hidden_states.device, dtype=torch.float32)
        h_valid = shift_h.index_select(0, valid_idx).contiguous()
        t_valid = shift_t.index_select(0, valid_idx).contiguous()
        num_items = kwargs.get("num_items_in_batch")
        if num_items is not None:
            norm = float(num_items.item() if torch.is_tensor(num_items) else num_items)
        else:
            norm = float(valid_count)
        if norm <= 0.0:
            norm = float(valid_count)
        return _ChunkedSoftcapFusedCE.apply(
            h_valid,
            weight,
            t_valid,
            float(transform.softcap),
            ign,
            norm,
            _flce_chunk_rows(valid_count, vocab_size, h_valid.element_size()),
            True,
        )
    call_kwargs = dict(kwargs)
    if transform.softcap is not None:
        call_kwargs.setdefault("final_logit_softcapping", transform.softcap)
    result = LigerForCausalLMLoss(
        hidden_states=fused_hidden_states,
        lm_head_weight=weight,
        labels=labels,
        shift_labels=shift_labels,
        # Off the head, as a composite wrapper's `config.hidden_size` is the wrapper's.
        hidden_size=hidden_size,
        **call_kwargs,
    )
    loss, _, token_accuracy, _ = unpack_cross_entropy_result(result)
    return loss, token_accuracy


def build_lce_forward(router_aux_loss_in_head: bool = False, fp32_logits: bool = False) -> Callable:
    """A fused-loss ``forward`` applying the family's head transform. A logit scale folds onto the hidden states
    (``(s·h) @ Wᵀ == s·(h @ Wᵀ)``), bit-exact in bf16 for power-of-two scales; softcaps and vocabulary cuts run fused.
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
