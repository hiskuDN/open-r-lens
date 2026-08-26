# SPDX-License-Identifier: MIT
"""LRP rules for the R-lens backward pass.

R-lens is J-lens with three stop-gradients inserted into the model's backward
pass, following Rezaei Jafari et al. (RelP, arXiv:2508.21258) and the AttnLRP
rule set. The forward pass is left numerically untouched, so the only thing
that changes is the Jacobian that :func:`jlens.fitting.fit` estimates.

Rules (all three preserve forward values exactly):

LN-rule
    Detach the normalization denominator, so a norm's backward pass is the
    linear map ``g / rms(x)`` instead of the true projection that kills the
    radial direction. Prevents relevance collapse through deep norm stacks.

Identity-rule
    For an elementwise nonlinearity with ``act(0) == 0``, write
    ``act(z) = z * (act(z)/z)`` and detach the second factor. The backward pass
    becomes the per-element linear map ``act(z)/z``; for SiLU this is exactly
    ``sigmoid(z)`` rather than the full derivative
    ``sigmoid(z) + z*sigmoid'(z)``.

Half-rule
    For a multiplicative gate ``a(x) * b(x)``, evaluate
    ``0.5*(a*b.detach() + a.detach()*b)``. The value is unchanged but each
    branch receives half the relevance, instead of the product rule sending a
    full copy down both paths and double-counting.

Everything is applied by swapping bound methods on module *instances*, so an
already-loaded model is patched in place and can be restored. Nothing here
touches ``jlens``; fit a J-lens and an R-lens with the same ``jlens.fit`` call
and only this context manager differing.
"""

from __future__ import annotations

import contextlib
import logging
import math
import types
from collections.abc import Iterator
from dataclasses import dataclass, field, asdict

import torch
from torch import nn

logger = logging.getLogger(__name__)

_SQRT_2 = math.sqrt(2.0)
_SQRT_2_OVER_PI = math.sqrt(2.0 / math.pi)


@dataclass(frozen=True)
class RuleConfig:
    """Which rules to apply. The paper's R-lens is the default.

    ``attn_half_rule`` and ``router_identity_rule`` are extensions beyond the
    three rules the R-lens post describes; they default off so the default
    config reproduces the post. Toggle them for per-rule ablations.
    """

    ln_rule: bool = True
    identity_rule: bool = True
    half_rule: bool = True
    #: Relevance share the gate branch keeps; the other branch gets 1-beta.
    #: The released R-lenses record ``half_rule_beta: 0.5``. Only 0.5 keeps
    #: the forward pass bitwise exact (``0.5*p + 0.5*p == p`` in IEEE-754);
    #: other values may drift by one rounding.
    half_rule_beta: float = 0.5
    #: Not implemented. Declared because AttnLRP applies the half-rule to the
    #: attention softmax's two products, which the R-lens post does not; doing
    #: it here needs an eager attention path to patch, since SDPA/flash fuse
    #: the tensors away. :func:`lrp_rules` raises rather than silently
    #: ignoring these, so an ablation cannot quietly return the same numbers.
    attn_half_rule: bool = False
    #: Not implemented; see :attr:`attn_half_rule`. Would apply the identity
    #: rule to the MoE router's softmax / top-k.
    router_identity_rule: bool = False
    #: Which norms the LN-rule touches. ``"residual"`` (the post's wording:
    #: "applied to residual-stream RMSNorms") restricts it to norms whose
    #: width is d_model, which excludes the per-head q_norm/k_norm inside
    #: Qwen3-style attention. ``"all"`` patches every norm, as AttnLRP does.
    ln_scope: str = "residual"

    def __post_init__(self) -> None:
        if self.ln_scope not in ("residual", "all"):
            raise ValueError(f"ln_scope must be 'residual' or 'all', got {self.ln_scope!r}")
        if not 0.0 <= self.half_rule_beta <= 1.0:
            raise ValueError(
                f"half_rule_beta must be in [0, 1], got {self.half_rule_beta}"
            )

    def as_provenance(self) -> dict:
        """Rule settings in the shape the released lenses record them, so a
        fit can be diffed against ``camilablank/workspace-lenses``."""
        return {
            "estimator": "relp" if self.any_enabled() else "standard",
            "rules": {
                "ln_rule": self.ln_rule,
                "identity_rule": self.identity_rule,
                "half_rule": self.half_rule,
                "half_rule_beta": self.half_rule_beta,
                "include_qk_norms": self.ln_scope == "all",
            },
        }

    @classmethod
    def j_lens(cls) -> RuleConfig:
        """No rules: a plain J-lens. Patching is then a verified no-op."""
        return cls(
            ln_rule=False,
            identity_rule=False,
            half_rule=False,
            attn_half_rule=False,
            router_identity_rule=False,
        )

    def any_enabled(self) -> bool:
        flags = asdict(self)
        flags.pop("ln_scope", None)
        flags.pop("half_rule_beta", None)
        return any(flags.values())


@dataclass
class PatchReport:
    """What :func:`lrp_rules` actually patched, for provenance and sanity."""

    norms: list[str] = field(default_factory=list)
    gated_mlps: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    #: Norms left alone because they are not residual-stream width.
    out_of_scope_norms: list[str] = field(default_factory=list)
    max_forward_drift: float = 0.0

    def summary(self) -> str:
        return (
            f"patched {len(self.norms)} norms, {len(self.gated_mlps)} gated MLPs; "
            f"{len(self.out_of_scope_norms)} norms out of scope, "
            f"{len(self.skipped)} skipped; "
            f"max forward drift {self.max_forward_drift:.2e}"
        )


# --------------------------------------------------------------------------
# Identity-rule: elementwise activations
# --------------------------------------------------------------------------


def _act_name(act_fn: object) -> str:
    for attr in ("__name__", "_get_name"):
        value = getattr(act_fn, attr, None)
        if callable(value):
            with contextlib.suppress(Exception):
                return str(value()).lower()
        elif isinstance(value, str):
            return value.lower()
    return type(act_fn).__name__.lower()


class _ElementwiseWithSlope(torch.autograd.Function):
    """Forward is ``value`` bitwise; backward multiplies by ``slope``.

    Writing the identity rule as ``z * slope.detach()`` would recompute the
    activation out of unfused primitives and round differently from the fused
    kernel, leaving a few percent of drift accumulated over a bf16 model's
    depth. Passing the real kernel's output straight through instead makes the
    patch *bitwise* forward-identical, so a J-lens/R-lens comparison differs
    only in the backward pass.
    """

    @staticmethod
    def forward(ctx, z: torch.Tensor, value: torch.Tensor, slope: torch.Tensor):
        ctx.save_for_backward(slope)
        return value

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        (slope,) = ctx.saved_tensors
        return grad_output * slope, None, None


def _identity_rule_slope(act_fn, z: torch.Tensor) -> torch.Tensor:
    """The per-element linear slope the identity rule assigns to ``act``.

    Closed forms for the SiLU/GELU/ReLU families; otherwise the generic ratio
    ``act(z)/z``, which is the same rule for any elementwise ``act`` with
    ``act(0) == 0``. The generic branch guards ``z`` near zero, where the ratio
    tends to the finite limit ``act'(0)``.
    """
    name = _act_name(act_fn)
    if "silu" in name or "swish" in name:
        return torch.sigmoid(z)
    if "gelu" in name:
        if "tanh" in name or "new" in name or "fast" in name:
            inner = _SQRT_2_OVER_PI * (z + 0.044715 * z.pow(3))
            return 0.5 * (1.0 + torch.tanh(inner))
        return (0.5 * (1.0 + torch.erf(z.float() / _SQRT_2))).to(z.dtype)
    if "relu" in name:
        return (z > 0).to(z.dtype)

    eps = torch.finfo(z.dtype).eps
    safe_z = torch.where(z.abs() > eps, z, torch.full_like(z, eps))
    return torch.where(z.abs() > eps, act_fn(z) / safe_z, act_fn(safe_z) / safe_z)


def identity_rule_act(act_fn, z: torch.Tensor) -> torch.Tensor:
    """``act(z)``, bitwise, with a backward pass of ``act(z)/z`` per element."""
    with torch.no_grad():
        value = act_fn(z)
        slope = _identity_rule_slope(act_fn, z)
    return _ElementwiseWithSlope.apply(z, value, slope)


def half_rule_product(
    a: torch.Tensor, b: torch.Tensor, beta: float = 0.5
) -> torch.Tensor:
    """``a * b`` with relevance split ``beta`` / ``1 - beta`` across branches.

    At the default ``beta=0.5`` this is bitwise identical to ``a * b``: both
    halves compute the same float ``p``, and ``0.5 * (p + p)`` is exact in
    IEEE-754. Gradients are ``beta * b`` and ``(1 - beta) * a``.
    """
    if beta == 0.5:
        return 0.5 * (a * b.detach() + a.detach() * b)
    return beta * (a * b.detach()) + (1.0 - beta) * (a.detach() * b)


# --------------------------------------------------------------------------
# LN-rule: RMSNorm / LayerNorm
# --------------------------------------------------------------------------


def _is_rms_norm(module: nn.Module) -> bool:
    return (
        hasattr(module, "weight")
        and any(
            hasattr(module, a)
            for a in ("variance_epsilon", "eps", "variance_eps")
        )
        and "norm" in type(module).__name__.lower()
        and not isinstance(module, (nn.LayerNorm, nn.GroupNorm, nn.BatchNorm1d))
    )


def _norm_eps(module: nn.Module) -> float:
    for attr in ("variance_epsilon", "eps", "variance_eps"):
        value = getattr(module, attr, None)
        if isinstance(value, (int, float)):
            return float(value)
    return 1e-6


def _rms_norm_forward_lrp(self, hidden_states: torch.Tensor) -> torch.Tensor:
    """RMSNorm with the 1/rms factor detached (LN-rule).

    Covers the two weight conventions in the wild: ``weight * x_hat`` (Llama,
    Qwen, Mistral, DeepSeek) and ``(1 + weight) * x_hat`` (Gemma). Which one
    applies is recorded on the instance by :func:`_verify_norm_patch`.
    """
    input_dtype = hidden_states.dtype
    h = hidden_states.to(torch.float32)
    variance = h.pow(2).mean(-1, keepdim=True)
    # LN-rule: the denominator is a constant, making the norm a linear map.
    scale = torch.rsqrt(variance + self._rlens_eps).detach()
    h = (h * scale).to(input_dtype)
    weight = self.weight
    if self._rlens_gemma_style:
        return h * (1.0 + weight.float()).to(input_dtype)
    return weight * h


def _layer_norm_forward_lrp(self, hidden_states: torch.Tensor) -> torch.Tensor:
    """nn.LayerNorm with the std detached. Centering stays differentiable
    because it is already linear."""
    input_dtype = hidden_states.dtype
    h = hidden_states.to(torch.float32)
    centered = h - h.mean(-1, keepdim=True)
    variance = centered.pow(2).mean(-1, keepdim=True)
    scale = torch.rsqrt(variance + self.eps).detach()
    out = (centered * scale).to(input_dtype)
    if self.weight is not None:
        out = out * self.weight
    if self.bias is not None:
        out = out + self.bias
    return out


# --------------------------------------------------------------------------
# Gated MLP: identity-rule + half-rule
# --------------------------------------------------------------------------


def _is_gated_mlp(module: nn.Module) -> bool:
    return all(
        hasattr(module, a) for a in ("gate_proj", "up_proj", "down_proj", "act_fn")
    )


def _gated_mlp_forward_lrp(self, x: torch.Tensor) -> torch.Tensor:
    """``down(act(gate(x)) * up(x))`` under the identity- and half-rules."""
    gate = self.gate_proj(x)
    up = self.up_proj(x)
    cfg: RuleConfig = self._rlens_cfg
    activated = (
        identity_rule_act(self.act_fn, gate) if cfg.identity_rule else self.act_fn(gate)
    )
    hidden = (
        half_rule_product(activated, up, cfg.half_rule_beta)
        if cfg.half_rule
        else activated * up
    )
    return self.down_proj(hidden)


# --------------------------------------------------------------------------
# Verification
# --------------------------------------------------------------------------


def _relative_drift(got: torch.Tensor, expected: torch.Tensor) -> float:
    """Relative RMS difference. Robust to the odd worst-case rounding in a way
    that a max-abs comparison is not."""
    denominator = expected.float().norm()
    if denominator == 0:
        return got.float().norm().item()
    return ((got.float() - expected.float()).norm() / denominator).item()


def _drift_tolerance(dtype: torch.dtype, *, slack: float = 16.0) -> float:
    """Rounding budget for a value-preserving rewrite, scaled to the dtype.

    All three rules are algebraically exact, so the only legitimate difference
    is float rounding: ~eps in relative RMS. bf16 has eps ~= 7.8e-3, so a
    fixed 1e-4 threshold would reject correct patches on a real bf16 model.
    A genuinely wrong rewrite (e.g. the wrong RMSNorm weight convention)
    lands at O(1) relative error and is still caught easily.
    """
    return slack * torch.finfo(dtype).eps


def _verify_norm_patch(module: nn.Module, original_forward, probe: torch.Tensor) -> float:
    """Pick the weight convention that reproduces the original forward, and
    return the residual drift. Raises if neither convention matches."""
    with torch.no_grad():
        expected = original_forward(probe)
        candidates: list[tuple[float, bool]] = []
        for gemma_style in (False, True):
            module._rlens_gemma_style = gemma_style
            candidates.append((_relative_drift(module.forward(probe), expected), gemma_style))
        best_drift, best_style = min(candidates)
        module._rlens_gemma_style = best_style

    tol = _drift_tolerance(probe.dtype)
    if best_drift > tol:
        raise RuntimeError(
            f"LN-rule patch changed the forward pass of "
            f"{type(module).__name__} by {best_drift:.3e} relative "
            f"(tol {tol:.3e}); its forward is not a recognised norm "
            "convention. Patch it explicitly or disable ln_rule."
        )
    return best_drift


def _verify_forward_unchanged(
    module: nn.Module, original_forward, probe: torch.Tensor, label: str
) -> float:
    with torch.no_grad():
        expected = original_forward(probe)
        got = module.forward(probe)
    drift = _relative_drift(got, expected)
    tol = _drift_tolerance(probe.dtype)
    if drift > tol:
        raise RuntimeError(
            f"rule patch changed the forward pass of {label} by {drift:.3e} "
            f"relative (tol {tol:.3e}); this is a bug, not a rule."
        )
    return drift


# --------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------


def _infer_d_model(model: nn.Module) -> int | None:
    """Residual width, from an HF config if there is one."""
    config = getattr(model, "config", None)
    if config is not None:
        get_text_config = getattr(config, "get_text_config", None)
        if callable(get_text_config):
            with contextlib.suppress(Exception):
                config = get_text_config()
        width = getattr(config, "hidden_size", None)
        if isinstance(width, int):
            return width
    # A bare norm module patched on its own: treat its own width as residual.
    if _is_rms_norm(model) or isinstance(model, nn.LayerNorm):
        weight = getattr(model, "weight", None)
        if weight is not None and weight.ndim == 1:
            return int(weight.shape[0])
    return None


@contextlib.contextmanager
def lrp_rules(
    model: nn.Module,
    cfg: RuleConfig | None = None,
    *,
    verify: bool = True,
    probe_batch: int = 2,
    probe_seq: int = 8,
) -> Iterator[PatchReport]:
    """Patch ``model`` in place so its backward pass follows the LRP rules.

    Wrap the fit, not the model construction::

        with lrp_rules(hf_model, RuleConfig()):
            r_lens = jlens.fit(model, prompts, ...)

    Args:
        model: A loaded HF causal LM (or any ``nn.Module``).
        cfg: Which rules to enable. Defaults to the paper's three.
        verify: Check that every patched module's forward is numerically
            unchanged, and raise if not. Cheap; leave it on.
        probe_batch, probe_seq: Shape of the random probe used for that check.

    Yields:
        A :class:`PatchReport` describing what was patched.
    """
    cfg = RuleConfig() if cfg is None else cfg
    report = PatchReport()
    originals: list[tuple[nn.Module, str, object]] = []
    unimplemented = [
        name
        for name in ("attn_half_rule", "router_identity_rule")
        if getattr(cfg, name)
    ]
    if unimplemented:
        raise NotImplementedError(
            f"{', '.join(unimplemented)} is not implemented yet. Silently "
            "ignoring it would make an ablation over it return the same "
            "numbers as the baseline and read as a null result."
        )
    d_model = _infer_d_model(model)
    if cfg.ln_rule and cfg.ln_scope == "residual" and d_model is None:
        raise ValueError(
            "ln_scope='residual' needs the residual width, which could not be "
            "inferred from this module; pass ln_scope='all' or set "
            "model.config.hidden_size"
        )

    def stash(module: nn.Module, new_forward) -> None:
        originals.append((module, "forward", module.forward))
        module.forward = types.MethodType(new_forward, module)

    try:
        for name, module in model.named_modules():
            if cfg.ln_rule and (_is_rms_norm(module) or isinstance(module, nn.LayerNorm)):
                weight = getattr(module, "weight", None)
                if (
                    cfg.ln_scope == "residual"
                    and weight is not None
                    and weight.ndim == 1
                    and weight.shape[0] != d_model
                ):
                    # Not a residual-stream norm: Qwen3-style per-head q_norm /
                    # k_norm live at head_dim, and the post scopes the LN-rule
                    # to the residual stream.
                    report.out_of_scope_norms.append(name)
                    continue
                is_rms = not isinstance(module, nn.LayerNorm)
                if is_rms:
                    module._rlens_eps = _norm_eps(module)
                    module._rlens_gemma_style = False
                original = module.forward
                stash(module, _rms_norm_forward_lrp if is_rms else _layer_norm_forward_lrp)
                if verify:
                    width = getattr(module, "weight", None)
                    if width is None or width.ndim != 1:
                        report.skipped.append(f"{name} (no 1-D weight)")
                        module.forward = original
                        originals.pop()
                        continue
                    probe = torch.randn(
                        probe_batch, probe_seq, width.shape[0],
                        device=width.device, dtype=width.dtype,
                    )
                    drift = (
                        _verify_norm_patch(module, original, probe)
                        if is_rms
                        else _verify_forward_unchanged(module, original, probe, name)
                    )
                    report.max_forward_drift = max(report.max_forward_drift, drift)
                report.norms.append(name)

            elif _is_gated_mlp(module) and (cfg.identity_rule or cfg.half_rule):
                module._rlens_cfg = cfg
                original = module.forward
                stash(module, _gated_mlp_forward_lrp)
                if verify:
                    weight = module.gate_proj.weight
                    probe = torch.randn(
                        probe_batch, probe_seq, weight.shape[1],
                        device=weight.device, dtype=weight.dtype,
                    )
                    drift = _verify_forward_unchanged(module, original, probe, name)
                    report.max_forward_drift = max(report.max_forward_drift, drift)
                report.gated_mlps.append(name)

        logger.info("lrp_rules: %s", report.summary())
        yield report
    finally:
        for module, attr, original in reversed(originals):
            setattr(module, attr, original)
        for module in model.modules():
            for tmp in ("_rlens_eps", "_rlens_gemma_style", "_rlens_cfg"):
                if hasattr(module, tmp):
                    with contextlib.suppress(AttributeError):
                        delattr(module, tmp)
