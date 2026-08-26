# SPDX-License-Identifier: MIT
"""Tests for the R-lens LRP rules.

The rules are forward-value-preserving by construction, so the tests split
into three groups: (a) analytic checks that each rule's backward pass is
exactly the map the paper describes, (b) whole-model checks that patching
never perturbs the forward pass and is exactly reversible, and (c) an
integration check that jlens.fit yields a different Jacobian under the rules.
"""

from __future__ import annotations

import math

import pytest
import torch
from torch import nn

from rlens.rules import (
    RuleConfig,
    half_rule_product,
    identity_rule_act,
    lrp_rules,
)


@pytest.fixture(scope="module")
def tiny_model():
    """A small randomly-initialised Qwen3, built from config so no download."""
    from transformers.models.qwen3 import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(0)
    config = Qwen3Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=128,
    )
    model = Qwen3ForCausalLM(config).to(torch.float32).eval()
    for param in model.parameters():
        param.requires_grad_(False)
    return model


# --------------------------------------------------------------------------
# (a) analytic: each rule's backward is the map the paper specifies
# --------------------------------------------------------------------------


def test_identity_rule_silu_gradient_is_sigmoid():
    """SiLU's identity-rule gradient is sigmoid(z), not sigmoid + z*sigmoid'."""
    z = torch.randn(1000, dtype=torch.float64, requires_grad=True)
    out = identity_rule_act(nn.SiLU(), z)
    out.sum().backward()

    # Bitwise, not merely close: the real kernel's output is passed through.
    assert torch.equal(out.detach(), torch.nn.functional.silu(z.detach()))
    torch.testing.assert_close(z.grad, torch.sigmoid(z.detach()))

    # And it genuinely differs from the true derivative.
    z2 = z.detach().clone().requires_grad_(True)
    torch.nn.functional.silu(z2).sum().backward()
    assert not torch.allclose(z.grad, z2.grad, atol=1e-6)


def test_identity_rule_gelu_gradient_is_the_gaussian_cdf():
    z = torch.randn(1000, dtype=torch.float64, requires_grad=True)
    out = identity_rule_act(nn.GELU(), z)
    out.sum().backward()

    assert torch.equal(out.detach(), torch.nn.functional.gelu(z.detach()))
    expected = 0.5 * (1.0 + torch.erf(z.detach() / math.sqrt(2.0)))
    torch.testing.assert_close(z.grad, expected, atol=1e-6, rtol=1e-5)


def test_identity_rule_generic_fallback_matches_forward():
    """An activation with no closed form still preserves its forward value."""

    class Cube(nn.Module):
        def forward(self, z):
            return z.pow(3)

    z = torch.randn(500, dtype=torch.float64, requires_grad=True)
    out = identity_rule_act(Cube(), z)
    assert torch.equal(out.detach(), z.detach().pow(3))
    out.sum().backward()
    # slope = act(z)/z = z^2, versus the true derivative 3z^2
    torch.testing.assert_close(z.grad, z.detach().pow(2))


def test_half_rule_is_bitwise_exact_and_halves_both_branches():
    a = torch.randn(64, 32, dtype=torch.float64, requires_grad=True)
    b = torch.randn(64, 32, dtype=torch.float64, requires_grad=True)

    out = half_rule_product(a, b)
    # Value must be bitwise identical to the plain product.
    assert torch.equal(out.detach(), a.detach() * b.detach())

    out.sum().backward()
    torch.testing.assert_close(a.grad, 0.5 * b.detach())
    torch.testing.assert_close(b.grad, 0.5 * a.detach())


def test_ln_rule_restores_the_radial_direction():
    """The true RMSNorm Jacobian annihilates x (0-homogeneity); the LN-rule
    Jacobian does not. That is the whole point of the rule."""
    from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm

    torch.manual_seed(0)
    norm = Qwen3RMSNorm(32).to(torch.float64)
    norm.weight.data = torch.randn(32, dtype=torch.float64)
    norm.weight.requires_grad_(False)
    x = torch.randn(1, 4, 32, dtype=torch.float64)

    def jacobian_of(module) -> torch.Tensor:
        return torch.autograd.functional.jacobian(
            lambda v: module(v.view(1, 1, -1)).view(-1), x[0, 0].clone()
        )

    # Tolerances are fp32-scale, not fp64: HF RMSNorm casts to float32
    # internally whatever dtype it is handed, so that is the precision floor.
    def radial_ratio(jacobian: torch.Tensor) -> float:
        """||J @ x|| relative to what a generic matrix of this size would give."""
        return (
            (jacobian @ x[0, 0]).norm() / (jacobian.norm() * x[0, 0].norm())
        ).item()

    true_jacobian = jacobian_of(norm)
    # J @ x == 0 for the unpatched norm: RMSNorm is 0-homogeneous in x.
    assert radial_ratio(true_jacobian) < 1e-6, radial_ratio(true_jacobian)

    with lrp_rules(norm, RuleConfig(ln_rule=True, identity_rule=False, half_rule=False)):
        ln_jacobian = jacobian_of(norm)
        # The LN-rule Jacobian is exactly diag(weight) / rms(x).
        rms = x[0, 0].pow(2).mean().add(norm.variance_epsilon).rsqrt()
        expected = torch.diag(norm.weight * rms)
        torch.testing.assert_close(ln_jacobian, expected, atol=1e-6, rtol=1e-5)
        # ...and it no longer annihilates the radial direction.
        assert radial_ratio(ln_jacobian) > 0.01, radial_ratio(ln_jacobian)


# --------------------------------------------------------------------------
# (b) whole-model: forward untouched, patch reversible, gradients changed
# --------------------------------------------------------------------------


def _forward_and_input_grad(model, ids):
    """Return (final hidden state, grad wrt the layer-0 residual)."""
    decoder = model.model
    captured = {}

    def hook(_module, _inputs, output):
        tensor = output if torch.is_tensor(output) else output[0]
        tensor.requires_grad_(True)
        captured["h0"] = tensor

    handle = decoder.layers[0].register_forward_hook(hook)
    try:
        with torch.enable_grad():
            out = decoder(input_ids=ids, use_cache=False)
            final = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
            cotangent = torch.ones_like(final)
            (grad,) = torch.autograd.grad(final, captured["h0"], cotangent)
        return final.detach(), grad.detach()
    finally:
        handle.remove()


def test_patching_never_changes_the_forward_pass(tiny_model):
    ids = torch.randint(0, 256, (2, 24))
    baseline, _ = _forward_and_input_grad(tiny_model, ids)

    with lrp_rules(tiny_model, RuleConfig()) as report:
        patched, _ = _forward_and_input_grad(tiny_model, ids)
        assert report.norms, "no norms were patched"
        assert report.gated_mlps, "no gated MLPs were patched"
        assert report.max_forward_drift < 1e-4, report.summary()

    torch.testing.assert_close(baseline, patched, atol=1e-5, rtol=1e-4)


def test_rules_change_the_backward_pass(tiny_model):
    ids = torch.randint(0, 256, (2, 24))
    _, j_grad = _forward_and_input_grad(tiny_model, ids)

    with lrp_rules(tiny_model, RuleConfig()):
        _, r_grad = _forward_and_input_grad(tiny_model, ids)

    assert not torch.allclose(j_grad, r_grad, atol=1e-5), "rules were a no-op"
    relative = (r_grad - j_grad).norm() / j_grad.norm()
    assert relative > 1e-3, f"suspiciously small change: {relative:.2e}"


def test_j_lens_config_is_a_verified_noop(tiny_model):
    ids = torch.randint(0, 256, (2, 24))
    _, before = _forward_and_input_grad(tiny_model, ids)

    with lrp_rules(tiny_model, RuleConfig.j_lens()) as report:
        _, during = _forward_and_input_grad(tiny_model, ids)
        assert not report.norms and not report.gated_mlps

    assert torch.equal(before, during)


def test_patch_is_exactly_reversible(tiny_model):
    ids = torch.randint(0, 256, (2, 24))
    before_out, before_grad = _forward_and_input_grad(tiny_model, ids)

    with lrp_rules(tiny_model, RuleConfig()):
        pass

    after_out, after_grad = _forward_and_input_grad(tiny_model, ids)
    assert torch.equal(before_out, after_out)
    assert torch.equal(before_grad, after_grad)
    for module in tiny_model.modules():
        for tmp in ("_rlens_eps", "_rlens_gemma_style", "_rlens_cfg"):
            assert not hasattr(module, tmp), f"{tmp} leaked on {type(module).__name__}"


@pytest.mark.parametrize(
    "cfg",
    [
        RuleConfig(ln_rule=True, identity_rule=False, half_rule=False),
        RuleConfig(ln_rule=False, identity_rule=True, half_rule=False),
        RuleConfig(ln_rule=False, identity_rule=False, half_rule=True),
    ],
    ids=["ln_only", "identity_only", "half_only"],
)
def test_each_rule_alone_changes_gradients(tiny_model, cfg):
    """Per-rule ablation harness: every rule must move the backward pass on
    its own, or an ablation over it is meaningless."""
    ids = torch.randint(0, 256, (2, 24))
    _, j_grad = _forward_and_input_grad(tiny_model, ids)

    with lrp_rules(tiny_model, cfg):
        _, r_grad = _forward_and_input_grad(tiny_model, ids)

    assert not torch.allclose(j_grad, r_grad, atol=1e-6), f"{cfg} was a no-op"


# --------------------------------------------------------------------------
# (c) integration with jlens.fit
# --------------------------------------------------------------------------


def test_fit_produces_a_different_lens_under_the_rules(tiny_model):
    import jlens

    tokenizer = _CharTokenizer()
    model = jlens.from_hf(tiny_model, tokenizer, force_bos=False)
    prompts = ["the quick brown fox jumps over the lazy dog again and again " * 3]
    kwargs = dict(
        source_layers=[1],
        dim_batch=16,
        max_seq_len=48,
        skip_first=4,
        checkpoint_every=None,
    )

    j_lens = jlens.fit(model, prompts, **kwargs)
    with lrp_rules(tiny_model, RuleConfig()):
        r_lens = jlens.fit(model, prompts, **kwargs)

    j_matrix, r_matrix = j_lens.jacobians[1], r_lens.jacobians[1]
    assert j_matrix.shape == (64, 64)
    assert not torch.allclose(j_matrix, r_matrix, atol=1e-5)
    # Both should be non-degenerate.
    assert j_matrix.norm() > 0 and r_matrix.norm() > 0


class _CharTokenizer:
    """Minimal byte-level stand-in so the integration test needs no download."""

    bos_token_id = None

    def __call__(self, text, return_tensors=None, truncation=False, max_length=None):
        ids = [b % 256 for b in text.encode()][: (max_length or len(text))]

        class _Encoded:
            input_ids = torch.tensor([ids])

        return _Encoded()

    def decode(self, token_ids):
        return "".join(chr(int(t) % 128) for t in torch.as_tensor(token_ids).flatten())


# --------------------------------------------------------------------------
# (d) LN-rule scope
# --------------------------------------------------------------------------


def test_ln_scope_residual_skips_per_head_qk_norms(tiny_model):
    """Qwen3 puts an RMSNorm at head_dim inside attention. The post scopes the
    LN-rule to residual-stream norms, so those must be left alone."""
    with lrp_rules(tiny_model, RuleConfig(ln_scope="residual")) as report:
        patched, out_of_scope = list(report.norms), list(report.out_of_scope_norms)

    assert out_of_scope, "expected the per-head q_norm/k_norm to be out of scope"
    assert all(n.endswith(("q_norm", "k_norm")) for n in out_of_scope), out_of_scope
    assert not any(n.endswith(("q_norm", "k_norm")) for n in patched)

    with lrp_rules(tiny_model, RuleConfig(ln_scope="all")) as report_all:
        assert not report_all.out_of_scope_norms
        assert len(report_all.norms) == len(patched) + len(out_of_scope)


def test_ln_scope_changes_the_backward_pass(tiny_model):
    """The two scopes must actually differ, or the flag is decoration."""
    ids = torch.randint(0, 256, (2, 24))
    with lrp_rules(tiny_model, RuleConfig(ln_scope="residual")):
        _, residual_grad = _forward_and_input_grad(tiny_model, ids)
    with lrp_rules(tiny_model, RuleConfig(ln_scope="all")):
        _, all_grad = _forward_and_input_grad(tiny_model, ids)

    assert not torch.allclose(residual_grad, all_grad, atol=1e-6)


def test_bad_ln_scope_is_rejected():
    with pytest.raises(ValueError, match="ln_scope"):
        RuleConfig(ln_scope="residual-stream")


# --------------------------------------------------------------------------
# (e) evaluator plumbing
# --------------------------------------------------------------------------


def test_evaluator_runs_and_shapes_are_right(tiny_model):
    """Smoke-test the pass@k path against a real eval file on the tiny model.

    The tiny model's vocabulary is meaningless, so the *values* say nothing;
    this pins the plumbing — position resolution, per-layer rank shapes, and
    that pass_at_k respects its layer window.
    """
    import json
    from pathlib import Path

    import jlens

    from rlens.evaluate import evaluate_category, load_eval_set

    path = Path("data/evaluations/lens-eval-multihop.json")
    category, items = load_eval_set(path)
    assert category == "multihop"
    items = items[:3]

    tokenizer = _CharTokenizer()
    model = jlens.from_hf(tiny_model, tokenizer, force_bos=False)
    lens = jlens.fit(
        model,
        ["the quick brown fox jumps over the lazy dog again and again " * 3],
        source_layers=[1, 2],
        dim_batch=16,
        max_seq_len=48,
        skip_first=4,
        checkpoint_every=None,
    )

    result = evaluate_category(lens, model, category, items, max_seq_len=48)
    assert result.layers == [1, 2]
    assert len(result.items) == 3
    for item, source in zip(result.items, items, strict=True):
        assert set(item.ranks) == set(source["intermediates"])
        for per_layer in item.ranks.values():
            assert len(per_layer) == 2, "one rank per fitted layer"
            assert all(r == -1 or 0 <= r < 256 for r in per_layer)

    # pass@k is a probability, and a narrower layer window cannot beat a wider
    # one (the metric mins the rank over the window).
    wide = result.pass_at_k(10)
    narrow = result.pass_at_k(10, layer_window=(1, 1))
    assert 0.0 <= wide <= 1.0 and 0.0 <= narrow <= 1.0
    assert narrow <= wide + 1e-9

    # Round-trips through JSON.
    from rlens.evaluate import CategoryResult

    restored = CategoryResult.from_dict(json.loads(json.dumps(result.to_dict())))
    assert restored.pass_at_k(10) == wide


def test_pass_at_k_hits_and_misses_are_counted_right():
    """A hand-built result: 2 intermediates, one hit at layer 5, one missed."""
    from rlens.evaluate import CategoryResult, ItemResult

    result = CategoryResult(
        category="synthetic",
        layers=[0, 5, 10],
        items=[
            ItemResult(
                name="item",
                position=3,
                seq_len=4,
                ranks={"hit": [500, 2, 900], "miss": [500, 400, 900]},
            )
        ],
    )
    assert result.pass_at_k(10) == 0.5  # one of two intermediates
    assert result.pass_at_k(10, layer_window=(0, 4)) == 0.0  # layer 5 excluded
    assert result.pass_at_k(1000) == 1.0  # both under a loose cutoff


def test_unimplemented_rules_raise_rather_than_no_op(tiny_model):
    """A declared-but-inert flag would make an ablation look like a null
    result. It must fail loudly instead."""
    for flag in ("attn_half_rule", "router_identity_rule"):
        with pytest.raises(NotImplementedError, match=flag):
            with lrp_rules(tiny_model, RuleConfig(**{flag: True})):
                pass


def test_half_rule_beta_shifts_the_split():
    a = torch.randn(32, dtype=torch.float64, requires_grad=True)
    b = torch.randn(32, dtype=torch.float64, requires_grad=True)
    out = half_rule_product(a, b, beta=0.8)
    torch.testing.assert_close(out.detach(), a.detach() * b.detach())
    out.sum().backward()
    torch.testing.assert_close(a.grad, 0.8 * b.detach())
    torch.testing.assert_close(b.grad, 0.2 * a.detach())


def test_provenance_matches_the_released_shape():
    """The released R-lenses record this exact dict; ours must be diffable."""
    released = {
        "ln_rule": True,
        "identity_rule": True,
        "half_rule": True,
        "half_rule_beta": 0.5,
        "include_qk_norms": False,
    }
    got = RuleConfig().as_provenance()
    assert got["estimator"] == "relp"
    assert got["rules"] == released
    assert RuleConfig.j_lens().as_provenance()["estimator"] == "standard"


def test_bad_beta_is_rejected():
    with pytest.raises(ValueError, match="half_rule_beta"):
        RuleConfig(half_rule_beta=1.5)


def test_order_ops_synonyms_cover_every_intermediate():
    """Every order-ops key must have a synonym set, or that item is scored on
    the bare key and silently understates the lens."""
    import json

    from rlens.evaluate import ORDER_OPS_SYNONYMS

    items = json.load(open("data/evaluations/lens-eval-order-ops.json"))["items"]
    keys = {s for item in items for s in item["intermediates"]}
    missing = keys - set(ORDER_OPS_SYNONYMS)
    assert not missing, f"no synonym set for {sorted(missing)}"
    # Each set must include the key itself, so expansion can only add hits.
    for key, synonyms in ORDER_OPS_SYNONYMS.items():
        assert key in synonyms, f"{key!r} missing from its own synonym set"


def test_single_token_candidates_filters_multi_token_synonyms():
    from rlens.evaluate import single_token_candidates

    tokenizer = _CharTokenizer()
    # The char tokenizer makes every multi-character string multi-token, so
    # only single characters survive the filter.
    ids = single_token_candidates(tokenizer, ("5", "five"))
    assert ids == sorted({ord("5"), ord(" ")}) or ids == [ord("5")], ids


def test_candidate_ids_prefer_single_token_forms(tiny_model):
    """A multi-token bare form must not be scored on its bare first fragment:
    a hit on 'g' is not evidence the model surfaced 'grief'."""
    from transformers import AutoTokenizer

    from rlens.evaluate import _encode, candidate_token_ids

    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
    ids = candidate_token_ids(tokenizer, "grief")
    decoded = [tokenizer.decode([i]) for i in ids]
    assert decoded == [" grief"], decoded
    assert all(len(_encode(tokenizer, d)) == 1 for d in decoded)

    # A word that is single-token in both forms keeps both.
    both = candidate_token_ids(tokenizer, "lie")
    assert len(both) == 2, [tokenizer.decode([i]) for i in both]
