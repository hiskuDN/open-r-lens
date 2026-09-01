# SPDX-License-Identifier: MIT
"""Fit and evaluate matched J-lens / R-lens pairs on Modal.

    modal run modal_app.py::verify   --model-id Qwen/Qwen3-0.6B
    modal run modal_app.py::fit      --model-id Qwen/Qwen3-0.6B --variant both
    modal run modal_app.py::evaluate --model-id Qwen/Qwen3-0.6B

Fitting is sharded over disjoint prompt slices and merged with
``JacobianLens.merge`` (the upstream-supported parallel path), so wall-clock
scales with shard count rather than model size.
"""

from __future__ import annotations

import json
import os
import uuid

import modal

from rlens.artifacts import (
    artifact_lens_path,
    artifact_shard_path,
    artifact_variant_dir,
    lens_artifact_identity,
    model_slug,
    publish_latest,
    resolve_lens_artifact,
    write_json_atomic,
)

APP_NAME = "rlens"
CACHE_DIR = "/cache"
OUT_DIR = "/out"

image = (
    modal.Image.debian_slim(python_version="3.12")
    # git is needed to resolve the VCS install of jlens below.
    .apt_install("git")
    .uv_pip_install(
        "torch>=2.13.0",
        "transformers>=5.16.1",
        "datasets>=4.0.0",
        "accelerate>=1.0.0",
        "anthropic>=0.72.0",
        "huggingface-hub>=1.28.0",
        "numpy<3",
        "jlens @ git+https://github.com/anthropics/jacobian-lens.git",
    )
    .env(
        {
            "HF_XET_HIGH_PERFORMANCE": "1",
            "HF_HOME": f"{CACHE_DIR}/hf",
            "TOKENIZERS_PARALLELISM": "false",
        }
    )
    .add_local_python_source("rlens")
    .add_local_dir("data", "/root/data")
)

app = modal.App(APP_NAME, image=image)
hf_cache = modal.Volume.from_name("rlens-hf-cache", create_if_missing=True)
outputs = modal.Volume.from_name("rlens-outputs", create_if_missing=True)
VOLUMES = {CACHE_DIR: hf_cache, OUT_DIR: outputs}
HF_PUBLISH_SECRET = modal.Secret.from_name(
    "rlens-hf-publish", required_keys=["HF_TOKEN"]
)
ANTHROPIC_SECRET = modal.Secret.from_name(
    "hisku-secret", required_keys=["ANTHROPIC_API_KEY"]
)

# GPU per model size. Fitting needs weights + a
# len(source_layers)*d_model^2*4-byte fp32 accumulator resident.
GPU_FOR_MODEL = {
    "Qwen/Qwen3-0.6B": "L4",
    "Qwen/Qwen3-1.7B": "L4",
    "Qwen/Qwen3-4B": "L40S",
    # Qwen3.5-4B needs more than its parameter count suggests: intermediate_size
    # is 9216 and the retained graph covers 31 blocks x dim_batch copies of the
    # prompt, which OOMs a 48 GB L40S at dim_batch=32.
    "Qwen/Qwen3.5-4B": "H100",
    "Qwen/Qwen3-8B": "L40S",
    "Qwen/Qwen3-14B": "A100-80GB",
    # Scale series for the released-lens scale curve. Evaluation needs the
    # weights plus one d_model^2 fp32 Jacobian on device at a time; the 27B is
    # ~54 GB of bf16 weights plus a 6.8 GB lens, so it gets an H200 rather than
    # risking a wasted OOM on an 80 GB card.
    "Qwen/Qwen3.5-9B": "L40S",
    "Qwen/Qwen3.5-27B": "H200",
    "Qwen/Qwen3.6-27B": "H200",
    "Qwen/Qwen3-32B": "H100",
    "google/gemma-3-27b-it": "H100",
}
DEFAULT_GPU = "L40S"


def _gpu_for(model_id: str) -> str:
    return GPU_FOR_MODEL.get(model_id, DEFAULT_GPU)


def _load(model_id: str, dtype: str = "bfloat16"):
    """Load an HF causal LM + tokenizer and wrap it as a jlens LensModel."""
    import jlens
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch_dtype = getattr(torch, dtype)
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    hf_model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch_dtype, device_map="cuda" if torch.cuda.is_available() else "cpu"
    )
    return hf_model, jlens.from_hf(hf_model, tokenizer)


# --------------------------------------------------------------------------
# verify: does the patch behave on a real architecture?
# --------------------------------------------------------------------------


@app.function(gpu="L4", timeout=1800, volumes=VOLUMES)
def verify_rules(model_id: str = "Qwen/Qwen3-0.6B", dtype: str = "float32") -> dict:
    """Patch a real model and confirm: forward unchanged, backward changed.

    This is the gate to run before spending money on a fit. It reports what
    was patched, the worst forward drift, and the relative change in the
    layer-0 gradient — the quantity the whole lens is built from.

    The rules are algebraically value-preserving, so the forward pass should
    only move by float rounding. In bf16 that rounding accumulates over the
    depth of the model to a few percent, which is too loose to prove
    correctness; run this in ``float32``, where the bound is tight, and treat
    a bf16 run as informational only.
    """
    import math

    import torch

    from rlens.rules import RuleConfig, lrp_rules

    hf_model, model = _load(model_id, dtype)
    ids = model.encode("The capital of the country that invented paper is ", max_length=64)

    def final_grad() -> tuple[torch.Tensor, torch.Tensor]:
        from jlens.hooks import ActivationRecorder

        source = 1
        with ActivationRecorder(
            model.layers, at=[source, model.n_layers - 1], start_graph_at=source
        ) as rec, torch.enable_grad():
            model.forward(ids)
            final = rec.activations[model.n_layers - 1]
            (grad,) = torch.autograd.grad(final, rec.activations[source], torch.ones_like(final))
        return final.detach().float(), grad.detach().float()

    j_out, j_grad = final_grad()
    with lrp_rules(hf_model, RuleConfig()) as report:
        r_out, r_grad = final_grad()
        patch_summary = report.summary()
        n_norms, n_mlps = len(report.norms), len(report.gated_mlps)
        n_out_of_scope = len(report.out_of_scope_norms)
        drift = report.max_forward_drift
        skipped = list(report.skipped)

    # Relative, not absolute: the model runs in bf16, so a fixed absolute
    # threshold would trip on ordinary rounding of a large residual.
    forward_delta = ((r_out - j_out).norm() / j_out.norm()).item()
    grad_delta = ((r_grad - j_grad).norm() / j_grad.norm()).item()
    cosine = torch.nn.functional.cosine_similarity(
        j_grad.flatten(), r_grad.flatten(), dim=0
    ).item()

    # Rounding budget: ~eps per layer, accumulating as a random walk over depth.
    eps = torch.finfo(getattr(torch, dtype)).eps
    forward_budget = 16 * eps * math.sqrt(model.n_layers)

    result = {
        "model_id": model_id,
        "dtype": dtype,
        "n_layers": model.n_layers,
        "d_model": model.d_model,
        "patched_norms": n_norms,
        "patched_gated_mlps": n_mlps,
        "out_of_scope_norms": n_out_of_scope,
        "skipped": skipped,
        "max_module_forward_drift": drift,
        "whole_model_forward_delta": forward_delta,
        "forward_rounding_budget": forward_budget,
        "grad_relative_change": grad_delta,
        "grad_cosine_similarity": cosine,
        "summary": patch_summary,
    }
    print(json.dumps(result, indent=2))

    assert n_norms > 0 and n_mlps > 0, "nothing was patched — check the duck-typing"
    assert grad_delta > 1e-3, f"rules barely changed the backward pass ({grad_delta})"
    if dtype == "float32":
        assert forward_delta < forward_budget, (
            f"rules perturbed the fp32 forward pass by {forward_delta:.3e} "
            f"relative, over the {forward_budget:.3e} rounding budget — "
            "that is a bug in a rule, not rounding"
        )
    else:
        print(
            f"note: {dtype} forward drift {forward_delta:.3e} vs budget "
            f"{forward_budget:.3e}; run dtype=float32 to gate correctness"
        )
    return result


# --------------------------------------------------------------------------
# fit: one shard of one variant
# --------------------------------------------------------------------------


@app.function(timeout=24 * 3600, volumes=VOLUMES, retries=1)
def fit_shard(spec: dict) -> dict:
    """Fit ``J_l`` over this shard's prompt slice and save it to the volume."""
    # Set before torch's first CUDA allocation. The retained graph spans every
    # block from the lowest source layer to the target, so the allocator sees a
    # long-lived, highly fragmented pattern.
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    import hashlib
    import inspect
    import logging
    from dataclasses import asdict
    from importlib.metadata import distribution
    from pathlib import Path

    import jlens
    import torch

    from rlens.checkpoints import (
        CHECKPOINT_SPEC_SCHEMA_VERSION,
        prepare_checkpoint,
        prompt_digest,
    )
    from rlens.rules import RuleConfig, lrp_rules

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    model_id = spec["model_id"]
    variant = spec["variant"]
    shard, n_shards = spec["shard"], spec["n_shards"]

    hf_model, model = _load(model_id, spec.get("dtype", "bfloat16"))
    prompts = _corpus(
        spec["n_prompts"], source=spec.get("corpus", "pile-10k"), seed=spec.get("seed", 0)
    )
    my_prompts = prompts[shard::n_shards]
    print(f"shard {shard}/{n_shards}: {len(my_prompts)} prompts, variant={variant}")

    source_layers = spec.get("source_layers")
    target_layer = spec.get("target_layer")
    resolved_target = model.n_layers - 1 if target_layer is None else target_layer
    if resolved_target < 0:
        resolved_target += model.n_layers
    resolved_sources = (
        list(range(resolved_target))
        if source_layers is None
        else sorted({layer + model.n_layers if layer < 0 else layer for layer in source_layers})
    )

    is_j_lens = variant.startswith("j-lens")
    cfg = RuleConfig.j_lens() if is_j_lens else RuleConfig(**spec["rules"])

    def package_identity(name: str) -> dict:
        installed = distribution(name)
        direct_url = installed.read_text("direct_url.json")
        return {
            "version": installed.version,
            "direct_url": json.loads(direct_url) if direct_url else None,
        }

    rules_path = inspect.getsourcefile(lrp_rules)
    if rules_path is None:
        raise RuntimeError("cannot identify the R-lens rule source for checkpointing")
    rules_source = Path(rules_path).read_bytes()
    model_config = hf_model.config.to_json_string(use_diff=False).encode("utf-8")
    tokenizer_kwargs = getattr(model.tokenizer, "init_kwargs", {}) or {}
    run_spec = {
        "schema_version": CHECKPOINT_SPEC_SCHEMA_VERSION,
        "model": {
            "id": model_id,
            "revision": getattr(hf_model.config, "_commit_hash", None),
            "config_sha256": f"sha256:{hashlib.sha256(model_config).hexdigest()}",
            "tokenizer_revision": tokenizer_kwargs.get("_commit_hash"),
            "n_layers": model.n_layers,
            "d_model": model.d_model,
            "dtype": spec.get("dtype", "bfloat16"),
        },
        "data": {
            "corpus": spec.get("corpus", "pile-10k"),
            "seed": spec.get("seed", 0),
            "n_prompts_requested": spec["n_prompts"],
            "prompt_digest": prompt_digest(prompts),
        },
        "fit": {
            "source_layers": resolved_sources,
            "target_layer": resolved_target,
            "dim_batch": spec.get("dim_batch", 32),
            "max_seq_len": spec.get("max_seq_len", 128),
            "skip_first": spec.get("skip_first", 16),
            "checkpoint_every": spec.get("checkpoint_every", 10),
            "n_shards": n_shards,
        },
        "lens": {
            "variant": variant,
            "rule_config": asdict(cfg),
            "rule_provenance": cfg.as_provenance(),
        },
        "software": {
            "jlens": package_identity("jlens"),
            "numpy": package_identity("numpy"),
            "torch": package_identity("torch"),
            "transformers": package_identity("transformers"),
            "rules_source_sha256": f"sha256:{hashlib.sha256(rules_source).hexdigest()}",
        },
        "runtime": {
            "gpu_requested": spec.get("gpu"),
            "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "cuda": torch.version.cuda,
        },
    }
    checkpoint_path, checkpoint_run_id = prepare_checkpoint(
        artifact_variant_dir(f"{OUT_DIR}/ckpt", model_id, variant),
        run_spec,
        shard=shard,
        n_shards=n_shards,
    )
    print(f"checkpoint run {checkpoint_run_id}: {checkpoint_path}")

    fit_kwargs = dict(
        source_layers=source_layers,
        target_layer=target_layer,
        dim_batch=spec.get("dim_batch", 32),
        max_seq_len=spec.get("max_seq_len", 128),
        skip_first=spec.get("skip_first", 16),
        checkpoint_path=checkpoint_path,
        checkpoint_every=spec.get("checkpoint_every", 10),
    )

    print("rule provenance:", json.dumps(cfg.as_provenance()))
    if cfg.any_enabled():
        with lrp_rules(hf_model, cfg) as report:
            print("rules:", report.summary())
            lens = jlens.fit(model, my_prompts, **fit_kwargs)
    else:
        lens = jlens.fit(model, my_prompts, **fit_kwargs)

    path = artifact_shard_path(
        OUT_DIR,
        model_id,
        variant,
        checkpoint_run_id,
        shard=shard,
        n_shards=n_shards,
    )
    os.makedirs(os.path.dirname(path), exist_ok=True)
    lens.save(path, dtype=torch.float32)
    outputs.commit()
    print(f"saved {path}")
    return {
        "path": str(path),
        "run_id": checkpoint_run_id,
        "shard": shard,
        "n_shards": n_shards,
    }


@app.function(timeout=3600, volumes=VOLUMES, memory=32768)
def merge_shards(
    model_id: str, variant: str, shard_results: list[dict], meta: dict
) -> dict:
    """Merge shard lenses into the final lens, with provenance attached."""
    import torch
    from jlens import JacobianLens

    # A container reused from an earlier merge holds the volume state it saw at
    # mount time, so shards committed since then are invisible without this.
    # Skipping it fails with FileNotFoundError on a shard that plainly exists.
    outputs.reload()

    if not shard_results:
        raise ValueError("cannot merge an empty shard result list")
    run_ids = {result["run_id"] for result in shard_results}
    shard_counts = {result["n_shards"] for result in shard_results}
    if len(run_ids) != 1 or len(shard_counts) != 1:
        raise ValueError(
            f"shards do not identify one run: run_ids={run_ids}, n_shards={shard_counts}"
        )
    run_id = run_ids.pop()
    n_shards = shard_counts.pop()
    by_index = {result["shard"]: result for result in shard_results}
    if set(by_index) != set(range(n_shards)) or len(by_index) != len(shard_results):
        raise ValueError(
            f"expected shards 0..{n_shards - 1}, got {sorted(by_index)}"
        )
    ordered = [by_index[index] for index in range(n_shards)]
    shard_paths = [result["path"] for result in ordered]
    for result in ordered:
        if result.get("legacy"):
            continue
        expected = artifact_shard_path(
            OUT_DIR,
            model_id,
            variant,
            run_id,
            shard=result["shard"],
            n_shards=n_shards,
        )
        if result["path"] != str(expected):
            raise ValueError(
                f"shard {result['shard']} path does not match run {run_id}: "
                f"{result['path']}"
            )

    missing = [path for path in shard_paths if not os.path.exists(path)]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} shard(s) still missing after volume reload: {missing}"
        )

    path = artifact_lens_path(OUT_DIR, model_id, variant, run_id)
    provenance_path = path.parent / "provenance.json"
    if path.exists() and provenance_path.exists():
        existing_provenance = json.loads(provenance_path.read_text())
        if existing_provenance.get("artifact_run_id") != run_id:
            raise RuntimeError(f"completed artifact has the wrong run ID: {path}")
        if existing_provenance.get("shards") != shard_paths or any(
            existing_provenance.get(key) != value for key, value in meta.items()
        ):
            raise RuntimeError(f"completed artifact provenance mismatch: {path}")
        existing_blob = torch.load(path, map_location="cpu", weights_only=True)
        if existing_blob.get("provenance") != existing_provenance:
            raise RuntimeError(
                f"embedded and sidecar provenance disagree for completed artifact {path}"
            )
        latest_path = publish_latest(OUT_DIR, model_id, variant, run_id)
        outputs.commit()
        print(f"reused completed immutable artifact {path}")
        return {
            "path": str(path),
            "run_id": run_id,
            "latest": str(latest_path),
            "reused": True,
        }

    lenses = [JacobianLens.load(p) for p in shard_paths]
    merged = JacobianLens.merge(lenses)
    os.makedirs(os.path.dirname(path), exist_ok=True)

    provenance = {
        **meta,
        "artifact_run_id": run_id,
        "n_prompts": merged.n_prompts,
        "shards": shard_paths,
    }
    # Build beside the immutable destination, then atomically publish the
    # complete lens. Readers never see a partially rewritten run artifact.
    temporary_path = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        merged.save(temporary_path, dtype=torch.float32)
        blob = torch.load(temporary_path, map_location="cpu", weights_only=True)
        blob["provenance"] = provenance
        torch.save(blob, temporary_path)
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)

    write_json_atomic(provenance_path, provenance)
    latest_path = publish_latest(OUT_DIR, model_id, variant, run_id)
    outputs.commit()
    print(f"merged {len(lenses)} shards ({merged.n_prompts} prompts) -> {path}")
    return {"path": str(path), "run_id": run_id, "latest": str(latest_path)}


# --------------------------------------------------------------------------
# publish: copy one sanitized completed run to a private Hugging Face repo
# --------------------------------------------------------------------------


@app.function(
    timeout=12 * 3600,
    volumes=VOLUMES,
    secrets=[HF_PUBLISH_SECRET],
    memory=32768,
    max_containers=1,
    single_use_containers=True,
)
def publish_run_to_hf(
    model_id: str,
    variant: str,
    repo_id: str,
    run_id: str | None = None,
) -> dict:
    """Publish one allowlisted, sanitized run to a private HF dataset repo."""
    import tempfile
    from pathlib import Path

    import torch
    from huggingface_hub import CommitOperationAdd, HfApi
    from huggingface_hub.errors import RepositoryNotFoundError

    from rlens.publishing import (
        assert_publish_metadata_safe,
        bytes_sha256,
        file_sha256,
        hub_run_prefix,
        json_bytes,
        legacy_run_id,
        legacy_run_spec,
        release_manifest,
        run_readme,
        sanitize_legacy_provenance,
        sanitize_provenance,
        sanitize_run_spec,
    )

    outputs.reload()
    lens_path, resolved_run_id = resolve_lens_artifact(
        OUT_DIR, model_id, variant, run_id=run_id
    )
    provenance_path = lens_path.parent / "provenance.json"
    raw_provenance = json.loads(provenance_path.read_text())
    token = os.environ["HF_TOKEN"]
    api = HfApi(token=token)
    identity = api.whoami()
    token_role = (
        identity.get("auth", {}).get("accessToken", {}).get("role")
    )
    if token_role == "read":
        raise RuntimeError(
            f"HF_TOKEN for {identity.get('name', 'unknown')} is read-only; "
            "publishing requires a write token"
        )

    is_legacy = resolved_run_id is None or resolved_run_id.startswith("legacy-")
    if is_legacy:
        source_sha256 = file_sha256(lens_path)
        publish_run_id = legacy_run_id(source_sha256)
        public_provenance = sanitize_legacy_provenance(
            raw_provenance, publish_run_id, source_sha256
        )
        public_run_spec = legacy_run_spec(
            public_provenance, publish_run_id, source_sha256
        )
    else:
        publish_run_id = resolved_run_id
        public_provenance = sanitize_provenance(raw_provenance, publish_run_id)
        checkpoint_spec_path = (
            artifact_variant_dir(f"{OUT_DIR}/ckpt", model_id, variant)
            / publish_run_id
            / "run-spec.json"
        )
        if not checkpoint_spec_path.is_file():
            raise FileNotFoundError(
                f"checkpoint run specification is missing: {checkpoint_spec_path}"
            )
        raw_run_spec = json.loads(checkpoint_spec_path.read_text())
        public_run_spec = sanitize_run_spec(raw_run_spec, publish_run_id)

    try:
        repo = api.repo_info(repo_id, repo_type="dataset")
    except RepositoryNotFoundError:
        api.create_repo(
            repo_id,
            repo_type="dataset",
            private=True,
            exist_ok=False,
        )
        repo = api.repo_info(repo_id, repo_type="dataset")
    if repo.private is not True:
        raise RuntimeError(
            f"refusing to upload to public Hugging Face repository {repo_id}"
        )

    prefix = hub_run_prefix(model_id, variant, publish_run_id)
    with tempfile.TemporaryDirectory(
        prefix="rlens-publish-", dir=CACHE_DIR
    ) as staging:
        staged_lens = Path(staging) / "lens.pt"
        blob = torch.load(lens_path, map_location="cpu", weights_only=True)
        embedded_provenance = blob.get("provenance")
        if is_legacy:
            if embedded_provenance is not None:
                if not isinstance(embedded_provenance, dict):
                    raise RuntimeError(
                        "legacy lens has malformed embedded provenance; refusing upload"
                    )
                embedded_public = sanitize_legacy_provenance(
                    embedded_provenance, publish_run_id, source_sha256
                )
                if embedded_public != public_provenance:
                    raise RuntimeError(
                        "embedded and sidecar scientific provenance differ; refusing upload"
                    )
        else:
            if not isinstance(embedded_provenance, dict):
                raise RuntimeError("lens has no embedded provenance; refusing upload")
            if embedded_provenance != raw_provenance:
                raise RuntimeError(
                    "embedded lens provenance does not match its sidecar; refusing upload"
                )
        blob["provenance"] = public_provenance
        assert_publish_metadata_safe(
            {key: value for key, value in blob.items() if key != "J"},
            location="lens",
        )
        torch.save(blob, staged_lens)

        assets: dict[str, Path | bytes] = {
            "lens.pt": staged_lens,
            "provenance.json": json_bytes(public_provenance),
            "run-spec.json": json_bytes(public_run_spec),
            "README.md": run_readme(
                model_id, variant, publish_run_id, legacy=is_legacy
            ),
        }
        file_records = {}
        for name, source in assets.items():
            if isinstance(source, Path):
                file_records[name] = (source.stat().st_size, file_sha256(source))
            else:
                file_records[name] = (len(source), bytes_sha256(source))
        assets["manifest.json"] = json_bytes(
            release_manifest(
                model_id=model_id,
                variant=variant,
                run_id=publish_run_id,
                files=file_records,
                legacy=is_legacy,
            )
        )

        operations = [
            CommitOperationAdd(
                path_in_repo=f"{prefix}/{name}", path_or_fileobj=source
            )
            for name, source in assets.items()
        ]
        latest = {
            "schema_version": 1,
            "run_id": publish_run_id,
            "manifest": f"{prefix}/manifest.json",
            "legacy": is_legacy,
        }
        assert_publish_metadata_safe(latest, location="latest")
        operations.append(
            CommitOperationAdd(
                path_in_repo=f"{model_slug(model_id)}/{variant}/latest.json",
                path_or_fileobj=json_bytes(latest),
            )
        )
        commit = api.create_commit(
            repo_id,
            repo_type="dataset",
            operations=operations,
            commit_message=(
                f"Publish {model_id} {variant} run {publish_run_id}"
            ),
        )

    return {
        "repo_id": repo_id,
        "repo_type": "dataset",
        "private": True,
        "run_id": publish_run_id,
        "legacy": is_legacy,
        "path": prefix,
        "commit_url": commit.commit_url,
        "files": sorted(assets),
    }


#: Config recorded in the provenance of the released lenses at
#: huggingface.co/camilablank/workspace-lenses. Matching it is what makes a
#: fit comparable to theirs rather than merely similar.
RELEASED_CONFIG = {
    "corpus": "pile-10k",
    "n_prompts": 25,
    "max_seq_len": 128,
    "skip_first": 4,
    # Qwen3.5-4B has 32 blocks, so their target_layer=30 is the penultimate
    # one. Their source_layers run 0..30, but J at the target is trivially the
    # identity (verified against the released file), so we fit 0..29 and
    # compare over that range.
    "Qwen/Qwen3.5-4B": {"target_layer": 30, "n_source_layers": 30},
    # No 0.6B lens was released, so this is their *recipe* extrapolated rather
    # than a published config: target the penultimate block (26 of 28, matching
    # 30 of 32 for the 4B) and fit every layer below it.
    "Qwen/Qwen3-0.6B": {"target_layer": 26, "n_source_layers": 26},
}


def _corpus(
    n_prompts: int,
    *,
    source: str = "pile-10k",
    seed: int = 0,
    offset: int = 0,
) -> list[str]:
    """The fitting corpus.

    ``pile-10k`` is what the released lenses were fitted on
    (``dataset_id: NeelNanda/pile-10k`` in their provenance); documents are
    taken in dataset order and unfiltered, since their ``docs_consumed``
    equals their ``n_prompts``, meaning nothing was skipped.
    """
    if source == "wikitext":
        from jlens.examples import load_wikitext_prompts

        prompts = load_wikitext_prompts(n_prompts + offset)
        return prompts[offset:]
    if source == "pile-10k":
        from datasets import load_dataset

        dataset = load_dataset("NeelNanda/pile-10k", split="train")
        if offset < 0 or offset + n_prompts > len(dataset):
            raise ValueError("requested corpus slice is out of bounds")
        indices = list(range(offset, offset + n_prompts))
        if seed:
            import random

            # Seed changes ordering, not membership. The recorded offset is the
            # disjointness guarantee; ordering is useful for reproducible smoke runs.
            random.Random(seed).shuffle(indices)
        return [dataset[i]["text"] for i in indices]
    raise ValueError(f"unknown corpus {source!r}; use 'pile-10k' or 'wikitext'")


# --------------------------------------------------------------------------
# evaluate
# --------------------------------------------------------------------------


@app.function(timeout=6 * 3600, volumes=VOLUMES)
def evaluate_lens(
    model_id: str,
    variant: str,
    *,
    categories: list[str] | None = None,
    k: int = 10,
    use_jacobian: bool = True,
    run_id: str | None = None,
) -> dict:
    """Score a fitted lens with pass@k, keeping per-layer ranks.

    ``use_jacobian=False`` skips the ``J_l`` transport entirely, giving the
    vanilla logit-lens baseline. That is the floor any fitted lens must clear:
    if transporting through ``J_l`` does not beat not transporting at all,
    the lens is not doing anything.
    """
    import logging

    from jlens import JacobianLens

    from rlens.evaluate import evaluate_all

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    outputs.reload()
    _, model = _load(model_id)
    lens_path, resolved_run_id = resolve_lens_artifact(
        OUT_DIR, model_id, variant, run_id=run_id
    )
    lens = JacobianLens.load(lens_path)

    results = evaluate_all(
        lens,
        model,
        "/root/data/evaluations",
        categories=categories,
        use_jacobian=use_jacobian,
    )
    n_layers = model.n_layers
    early = (0, max(1, n_layers // 3))

    summary = {
        "model_id": model_id,
        "variant": variant,
        "artifact_run_id": resolved_run_id,
        "use_jacobian": use_jacobian,
        "k": k,
        "n_layers": n_layers,
        "early_window": early,
        "all_layers": {c: r.pass_at_k(k) for c, r in results.items()},
        "early_layers": {c: r.pass_at_k(k, layer_window=early) for c, r in results.items()},
    }

    suffix = "" if use_jacobian else "-logitlens"
    out_dir = lens_path.parent
    with open(out_dir / f"eval{suffix}-ranks.json", "w") as handle:
        json.dump({c: r.to_dict() for c, r in results.items()}, handle)
    with open(out_dir / f"eval{suffix}-summary.json", "w") as handle:
        json.dump(summary, handle, indent=2)
    outputs.commit()

    print(json.dumps(summary, indent=2))
    return summary


@app.function(timeout=6 * 3600, volumes=VOLUMES)
def evaluate_released(
    model_id: str = "Qwen/Qwen3.5-4B",
    released_slug: str = "qwen3.5-4b",
    variant: str = "r-lens",
    k: int = 10,
) -> dict:
    """Score the authors' *released* lens with our harness.

    This validates the scorer on known-good input. Our lens weights were
    checked against theirs, but the pass@k implementation was written from the
    eval README's prose and reproduces no published number. If their artifacts
    show the early-layer pattern under this harness, the harness is trustworthy
    on input we did not produce; if they do not, our own numbers are suspect.
    """
    import logging

    import torch
    from huggingface_hub import hf_hub_download
    from jlens import JacobianLens

    from rlens.evaluate import evaluate_all

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    _, model = _load(model_id)

    path = hf_hub_download(
        "camilablank/workspace-lenses",
        f"{released_slug}/{variant}/lens.pt",
        cache_dir=f"{CACHE_DIR}/released",
    )
    blob = torch.load(path, map_location="cpu", weights_only=True)
    print("released provenance:", blob.get("provenance"))
    # Drop the target layer: its J is exactly the identity, so a readout there
    # is the model's own final-layer distribution, not a lens readout.
    jacobians = {
        layer: matrix
        for layer, matrix in blob["J"].items()
        if not torch.allclose(
            matrix.float(), torch.eye(blob["d_model"]), atol=1e-3
        )
    }
    print(f"using {len(jacobians)} of {len(blob['J'])} layers (dropped identity)")
    lens = JacobianLens(
        jacobians=jacobians, n_prompts=blob["n_prompts"], d_model=blob["d_model"]
    )

    results = evaluate_all(lens, model, "/root/data/evaluations")
    n_layers = model.n_layers
    early = (0, max(1, n_layers // 3))
    summary = {
        "source": f"released:{released_slug}/{variant}",
        "model_id": model_id,
        "k": k,
        "all_layers": {c: r.pass_at_k(k) for c, r in results.items()},
        "early_layers": {c: r.pass_at_k(k, layer_window=early) for c, r in results.items()},
    }

    out_dir = f"{OUT_DIR}/{model_slug(model_id)}/released-{variant}"
    os.makedirs(out_dir, exist_ok=True)
    with open(f"{out_dir}/eval-ranks.json", "w") as handle:
        json.dump({c: r.to_dict() for c, r in results.items()}, handle)
    with open(f"{out_dir}/eval-summary.json", "w") as handle:
        json.dump(summary, handle, indent=2)
    outputs.commit()
    print(json.dumps(summary, indent=2))
    return summary


@app.function(timeout=1800, volumes=VOLUMES, memory=32768)
def shard_diagnostics(
    model_id: str,
    variant: str,
    n_shards: int,
    layers: list[int],
    run_id: str | None = None,
) -> dict:
    """Per-shard Frobenius norms at chosen layers, read from the volume.

    Distinguishes a systematic property of the fit from one shard blowing up,
    without downloading hundreds of MB per shard to do it.
    """
    import statistics

    import torch

    outputs.reload()
    lens_path, resolved_run_id = resolve_lens_artifact(
        OUT_DIR, model_id, variant, run_id=run_id
    )
    merged = torch.load(lens_path, map_location="cpu", weights_only=True)
    shard_paths = merged.get("provenance", {}).get("shards", [])
    if len(shard_paths) != n_shards:
        raise ValueError(
            f"artifact {resolved_run_id or 'legacy'} records {len(shard_paths)} "
            f"shards, expected {n_shards}"
        )
    out: dict[int, list[float]] = {layer: [] for layer in layers}
    for path in shard_paths:
        blob = torch.load(path, map_location="cpu", weights_only=True)
        for layer in layers:
            out[layer].append(blob["J"][layer].float().norm().item())

    # Pairwise shard agreement per layer. The merged lens is a mean, so shards
    # that point in different directions cancel; low pairwise cosine at one
    # layer explains a merged matrix whose norm collapses there.
    mats: dict[int, list] = {layer: [] for layer in layers}
    for path in shard_paths:
        blob = torch.load(path, map_location="cpu", weights_only=True)
        for layer in layers:
            mats[layer].append(blob["J"][layer].float())

    print(f"\n{variant}: pairwise shard cosine per layer")
    print(f"  {'layer':>5} {'mean cos':>9} {'min cos':>9} {'merged/meannorm':>16}")
    for layer in layers:
        ms = mats[layer]
        cosines = []
        for i in range(len(ms)):
            for j in range(i + 1, len(ms)):
                a, b = ms[i].flatten().double(), ms[j].flatten().double()
                cosines.append((a @ b / (a.norm() * b.norm())).item())
        merged = torch.stack(ms).mean(0)
        mean_norm = statistics.mean(m.norm().item() for m in ms)
        print(
            f"  {layer:5d} {statistics.mean(cosines):9.4f} {min(cosines):9.4f} "
            f"{merged.norm().item() / mean_norm:16.4f}"
        )

    print(f"\n{variant}: per-shard ||J_l|| over {n_shards} shards")
    print(f"  {'layer':>5} {'mean':>9} {'stdev':>9} {'cv':>7}  per-shard")
    summary = {}
    for layer in layers:
        values = out[layer]
        mean = statistics.mean(values)
        stdev = statistics.stdev(values) if len(values) > 1 else 0.0
        summary[layer] = {"mean": mean, "stdev": stdev, "cv": stdev / mean if mean else 0.0}
        pretty = " ".join(f"{v:7.1f}" for v in values)
        print(f"  {layer:5d} {mean:9.2f} {stdev:9.3f} {stdev / mean:7.4f}  {pretty}")
    return summary


@app.function(timeout=3600, volumes=VOLUMES, memory=65536)
def compare_to_released(
    model_id: str = "Qwen/Qwen3.5-4B",
    released_slug: str = "qwen3.5-4b",
    variant_j: str = "j-lens",
    variant_r: str = "r-lens",
    run_id_j: str | None = None,
    run_id_r: str | None = None,
) -> dict:
    """2x2 cross-similarity against the released lenses, computed on Modal.

    Both operands already live here -- ours on the volume, theirs one HF cache
    hop away -- so there is no reason to move hundreds of MB to a laptop to
    multiply them. Doing this locally also exposes the comparison to
    partially-downloaded ``.pt`` files, which ``torch.load`` accepts silently.
    """
    import statistics

    import torch
    from huggingface_hub import hf_hub_download

    outputs.reload()

    def ours(variant: str, run_id: str | None) -> tuple[dict, str | None]:
        path, resolved_run_id = resolve_lens_artifact(
            OUT_DIR, model_id, variant, run_id=run_id
        )
        return (
            torch.load(path, map_location="cpu", weights_only=True),
            resolved_run_id,
        )

    def released(variant: str) -> dict:
        path = hf_hub_download(
            "camilablank/workspace-lenses",
            f"{released_slug}/{variant}/lens.pt",
            cache_dir=f"{CACHE_DIR}/released",
        )
        return torch.load(path, map_location="cpu", weights_only=True)

    (oj, resolved_j), (orr, resolved_r) = ours(variant_j, run_id_j), ours(
        variant_r, run_id_r
    )
    tj, tr = released("j-lens"), released("r-lens")

    def cos(a, b):
        a, b = a.flatten().double(), b.flatten().double()
        return (a @ b / (a.norm() * b.norm())).item()

    def rel(a, b):
        return ((a.double() - b.double()).norm() / b.double().norm()).item()

    eye = None
    layers = []
    for layer in sorted(set(oj["J"]) & set(tj["J"]) & set(orr["J"]) & set(tr["J"])):
        matrix = tj["J"][layer].float()
        if eye is None or eye.shape[0] != matrix.shape[0]:
            eye = torch.eye(matrix.shape[0])
        if rel(matrix, eye) < 1e-3:  # trivially-identity target layer
            continue
        layers.append(layer)

    scores = {k: [] for k in ("jj", "jr", "rj", "rr", "dd", "ej", "er")}
    print(f"  {'L':>3} {'J~J':>8} {'R~R':>8} {'dR~dR':>8} {'relerrJ':>9} {'relerrR':>9}")
    for layer in layers:
        a, b = oj["J"][layer].float(), orr["J"][layer].float()
        c, d = tj["J"][layer].float(), tr["J"][layer].float()
        row = {
            "jj": cos(a, c), "jr": cos(a, d), "rj": cos(b, c), "rr": cos(b, d),
            "dd": cos(b - a, d - c), "ej": rel(a, c), "er": rel(b, d),
        }
        for key, value in row.items():
            scores[key].append(value)
        if layer < 6 or layer % 8 == 0 or layer == layers[-1]:
            print(
                f"  {layer:>3} {row['jj']:8.4f} {row['rr']:8.4f} {row['dd']:8.4f} "
                f"{row['ej']:9.4f} {row['er']:9.4f}"
            )

    mean = {k: statistics.mean(v) for k, v in scores.items()}
    median = {k: statistics.median(v) for k, v in scores.items()}
    print(f"\n  2x2 mean cosine over {len(layers)} layers")
    print(f"  {'':12}{'theirs J':>10}{'theirs R':>10}")
    print(f"  {'ours J':12}{mean['jj']:10.4f}{mean['jr']:10.4f}")
    print(f"  {'ours R':12}{mean['rj']:10.4f}{mean['rr']:10.4f}")
    print(f"\n  rule delta cos: median {median['dd']:.4f}  mean {mean['dd']:.4f}")
    print(f"  J relerr: median {median['ej']:.4f}  mean {mean['ej']:.4f}")
    print(f"  R relerr: median {median['er']:.4f}  mean {mean['er']:.4f}")
    outliers = [
        (l, scores["er"][i]) for i, l in enumerate(layers) if scores["er"][i] > 4 * median["er"]
    ]
    print(f"  per-layer R outliers (>4x median): {outliers}")
    return {
        "mean": mean,
        "median": median,
        "outliers": outliers,
        "n_layers": len(layers),
        "artifact_runs": {variant_j: resolved_j, variant_r: resolved_r},
    }


@app.function(timeout=1800, volumes=VOLUMES, memory=65536)
def verify_merge(
    model_id: str,
    variant: str,
    n_shards: int,
    run_id: str | None = None,
) -> dict:
    """Check a merged lens on the volume against a fresh mean of its shards.

    The merge is an unweighted mean when every shard has the same prompt count,
    so any layer where the stored merge differs from a recomputed mean points
    at a corrupted read or write rather than at the estimator.
    """
    import torch

    outputs.reload()
    lens_path, resolved_run_id = resolve_lens_artifact(
        OUT_DIR, model_id, variant, run_id=run_id
    )
    merged = torch.load(lens_path, map_location="cpu", weights_only=True)
    shard_paths = merged.get("provenance", {}).get("shards", [])
    if len(shard_paths) != n_shards:
        raise ValueError(
            f"artifact {resolved_run_id or 'legacy'} records {len(shard_paths)} "
            f"shards, expected {n_shards}"
        )
    shards = [
        torch.load(path, map_location="cpu", weights_only=True)
        for path in shard_paths
    ]

    bad = {}
    print(f"  {'L':>3} {'stored':>9} {'recomputed':>11} {'relerr':>9}")
    for layer in sorted(merged["J"]):
        stored = merged["J"][layer].float()
        fresh = torch.stack([s["J"][layer].float() for s in shards]).mean(0)
        relerr = ((stored - fresh).norm() / fresh.norm()).item()
        if relerr > 1e-3:
            bad[layer] = relerr
        if layer < 5 or relerr > 1e-3:
            print(f"  {layer:>3} {stored.norm():9.2f} {fresh.norm():11.2f} {relerr:9.5f}")
    print(f"\n  layers disagreeing with their own shards: {sorted(bad)}")
    return {"bad_layers": bad, "artifact_run_id": resolved_run_id}



# --------------------------------------------------------------------------
# calibrated concept evidence
# --------------------------------------------------------------------------


def _safe_artifact_id(value: str, label: str) -> str:
    if not value or len(value) > 128 or any(
        not (character.isalnum() or character in "._+-") for character in value
    ):
        raise ValueError(f"invalid {label}: {value!r}")
    return value


def _profile_path(lens_path, profile_id: str):
    from pathlib import Path

    return Path(lens_path).parent / "null-profiles" / f"{_safe_artifact_id(profile_id, 'profile ID')}.pt"


def _runtime_model_identity(model) -> dict:
    revision = getattr(model._hf_model.config, "_commit_hash", None)
    tokenizer_revision = getattr(model.tokenizer, "init_kwargs", {}).get("_commit_hash")
    return {
        "model_revision": revision,
        "tokenizer_revision": tokenizer_revision or revision,
        "tokenizer_class": type(model.tokenizer).__name__,
        "tokenizer_vocabulary_size": len(model.tokenizer),
    }


@app.function(image=image, volumes=VOLUMES, timeout=300)
def migrate_manifest(model_id: str, variant: str) -> dict:
    """Explicitly content-bind an existing v1 latest run pointer."""
    from rlens.artifacts import migrate_latest_manifest

    outputs.reload()
    path = migrate_latest_manifest(OUT_DIR, model_id, variant)
    outputs.commit()
    return json.loads(path.read_text())


@app.function(image=image, volumes=VOLUMES, timeout=1800)
def import_legacy_lens(model_id: str, variant: str) -> dict:
    """Explicitly import a flat private-volume lens without exposing it."""
    from rlens.artifacts import import_legacy_artifact

    outputs.reload()
    path, run_id = import_legacy_artifact(OUT_DIR, model_id, variant)
    outputs.commit()
    return {
        "path": str(path), "run_id": run_id,
        "identity": lens_artifact_identity(path, run_id),
    }


def _load_profile(lens_path, profile_id: str | None):
    import torch
    from pathlib import Path

    directory = Path(lens_path).parent / "null-profiles"
    if profile_id is None:
        latest_path = directory / "latest.json"
        if not latest_path.is_file():
            raise FileNotFoundError("no null profile is selected or published")
        latest = json.loads(latest_path.read_text())
        profile_id = _safe_artifact_id(str(latest["profile_id"]), "profile ID")
    path = _profile_path(lens_path, profile_id)
    if not path.is_file():
        raise FileNotFoundError(f"null profile does not exist: {path}")
    profile = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(profile, dict):
        raise ValueError(f"invalid null profile: {path}")
    return profile, profile_id, path


@app.function(timeout=6 * 3600, volumes=VOLUMES)
def build_null_profile(
    model_id: str,
    variant: str,
    profile_id: str,
    run_id: str | None = None,
    n_prompts: int = 256,
    corpus_offset: int = 8000,
    corpus_seed: int = 0,
) -> dict:
    """Measure a disjoint, content-addressed null distribution for one lens."""
    import hashlib
    import os
    import torch
    from jlens import JacobianLens

    from rlens.readout import NullProfileAccumulator

    if n_prompts < 2:
        raise ValueError("a null profile needs at least two prompts")
    _safe_artifact_id(profile_id, "profile ID")
    outputs.reload()
    _, model = _load(model_id)
    lens_path, resolved_run_id = resolve_lens_artifact(
        OUT_DIR, model_id, variant, run_id=run_id
    )
    identity = lens_artifact_identity(lens_path, resolved_run_id)
    model_identity = _runtime_model_identity(model)
    lens = JacobianLens.load(lens_path)
    provenance_path = lens_path.parent / "provenance.json"
    provenance = json.loads(provenance_path.read_text())
    fit_prompts = int(provenance.get("n_prompts", 0))
    if corpus_offset < fit_prompts:
        raise ValueError(
            "null corpus overlaps the fit corpus; choose an offset at or above "
            f"{fit_prompts}"
        )
    layers = list(lens.source_layers)
    prompts = _corpus(
        n_prompts, source="pile-10k", seed=corpus_seed, offset=corpus_offset
    )
    prompt_hash = hashlib.sha256()
    accumulator = None
    for index, prompt in enumerate(prompts):
        prompt_hash.update(len(prompt.encode()).to_bytes(8, "big"))
        prompt_hash.update(prompt.encode())
        encoded = model.encode(prompt, max_length=512)
        last = int(encoded.shape[1]) - 1
        positions = sorted({max(0, round(last * fraction))
                            for fraction in (0.25, 0.5, 0.75, 1.0)})
        logits, _, _ = lens.apply(
            model, prompt, layers=layers, positions=positions, max_seq_len=512
        )
        if accumulator is None:
            vocabulary_size = int(logits[layers[0]].shape[-1])
            accumulator = NullProfileAccumulator(layers, vocabulary_size)
        for layer in layers:
            accumulator.update(layer, logits[layer])
        if (index + 1) % 16 == 0:
            print(f"null profile {variant}: {index + 1}/{n_prompts}")
    if accumulator is None:
        raise RuntimeError("null corpus produced no logits")
    profile = accumulator.finalize(metadata={
        "model_id": model_id,
        "variant": variant,
        "run_id": resolved_run_id,
        **identity,
        "corpus": "NeelNanda/pile-10k",
        "corpus_offset": corpus_offset,
        "corpus_seed": corpus_seed,
        "n_prompts": n_prompts,
        "positions_per_prompt": "quartiles including final token",
        "prompt_digest": f"sha256:{prompt_hash.hexdigest()}",
        "estimator": "original-activation-null-z.v1",
        **model_identity,
    })
    destination = _profile_path(lens_path, profile_id)
    if destination.exists():
        raise FileExistsError(f"null profile already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.{uuid.uuid4().hex}.tmp")
    try:
        torch.save(profile, temporary)
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    write_json_atomic(destination.parent / "latest.json", {
        "schema": "null_profile_pointer.v1",
        "profile_id": profile_id,
        "lens_sha256": identity["lens_sha256"],
    })
    outputs.commit()
    return {
        "profile_id": profile_id,
        "profile_path": str(destination),
        "variant": variant,
        "run_id": resolved_run_id,
        "lens_identity": identity,
        "prompt_digest": profile["metadata"]["prompt_digest"],
    }


@app.function(image=image, volumes=VOLUMES, timeout=300)
def attach_profile_selection(
    model_id: str,
    variant: str,
    profile_id: str,
    selection: dict,
    run_id: str | None = None,
) -> dict:
    """Publish a calibrated copy without mutating the measured null profile."""
    import os
    import torch

    outputs.reload()
    lens_path, resolved_run_id = resolve_lens_artifact(
        OUT_DIR, model_id, variant, run_id=run_id
    )
    profile, _, source = _load_profile(lens_path, profile_id)
    if profile.get("selection"):
        raise ValueError("source profile already has a selection threshold")
    calibrated_id = _safe_artifact_id(f"{profile_id}-calibrated", "profile ID")
    destination = _profile_path(lens_path, calibrated_id)
    if destination.exists():
        raise FileExistsError(f"calibrated profile already exists: {destination}")
    calibrated = {**profile, "selection": dict(selection)}
    temporary = destination.with_name(f".{destination.name}.{uuid.uuid4().hex}.tmp")
    try:
        torch.save(calibrated, temporary)
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    identity = lens_artifact_identity(lens_path, resolved_run_id)
    write_json_atomic(destination.parent / "latest.json", {
        "schema": "null_profile_pointer.v1",
        "profile_id": calibrated_id,
        "lens_sha256": identity["lens_sha256"],
    })
    outputs.commit()
    return {"profile_id": calibrated_id, "profile_path": str(destination),
            "source_profile_path": str(source)}


@app.function(image=image, volumes=VOLUMES, timeout=300)
def save_validation_report(
    model_id: str,
    variant: str,
    run_id: str | None,
    validation_id: str,
    payload: dict,
) -> dict:
    """Persist one immutable private validation decision for auditing."""
    outputs.reload()
    lens_path, resolved_run_id = resolve_lens_artifact(
        OUT_DIR, model_id, variant, run_id=run_id
    )
    destination = (
        lens_path.parent / "validations"
        / f"{_safe_artifact_id(validation_id, 'validation ID')}.json"
    )
    if destination.exists():
        raise FileExistsError(f"validation report already exists: {destination}")
    document = {
        "schema": "lens_validation.v1", "validation_id": validation_id,
        "model_id": model_id, "variant": variant,
        "run_id": resolved_run_id, **payload,
    }
    write_json_atomic(destination, document)
    outputs.commit()
    return {"validation_path": str(destination)}


def _reference_concepts(tokenizer, category: str, item: dict) -> list[str]:
    from rlens.evaluate import ORDER_OPS_SYNONYMS, candidate_token_sequences
    from rlens.readout import token_text

    values = []
    for intermediate in item.get("intermediates", ()):
        values.extend(ORDER_OPS_SYNONYMS.get(intermediate, (intermediate,))
                      if category == "order-ops" else (intermediate,))
    concepts = set()
    for value in values:
        for sequence in candidate_token_sequences(tokenizer, value):
            for token_id in sequence["token_ids"]:
                token = token_text(tokenizer, token_id)
                if token is not None:
                    concepts.add(token["concept"])
    return sorted(concepts)


@app.function(timeout=6 * 3600, volumes=VOLUMES)
def inspect_concept_evidence(
    model_id: str,
    variant: str,
    category: str = "association",
    n_items: int = 4,
    top_k: int = 10,
    candidate_pool: int = 64,
    run_id: str | None = None,
    profile_id: str | None = None,
    baseline_variant: str | None = None,
    baseline_run_id: str | None = None,
    baseline_profile_id: str | None = None,
    item_name: str | None = None,
    item_sample_seed: int | None = None,
    report_group: str | None = None,
    evidence_limit: int = 8,
) -> dict:
    """Inspect all fitted layers using only the original activation."""
    from jlens import JacobianLens

    from rlens.calibration import item_answer_set
    from rlens.evaluate import READOUT_RULE, _readout_position, candidate_token_ids, load_eval_set
    from rlens.readout import (
        compare_concept_evidence, concept_evidence, readable_top_tokens, target_trace,
    )

    if n_items < 1 or top_k < 1 or candidate_pool < 1 or evidence_limit < 1:
        raise ValueError("item and candidate counts must be positive")
    if category not in READOUT_RULE:
        raise ValueError(f"unknown evaluation category {category!r}")
    outputs.reload()
    _, model = _load(model_id)
    model_identity = _runtime_model_identity(model)
    variants = [(variant, run_id, profile_id)]
    if baseline_variant and baseline_variant != variant:
        variants.insert(0, (baseline_variant, baseline_run_id, baseline_profile_id))
    lenses, paths, run_ids, profiles, profile_ids, identities = {}, {}, {}, {}, {}, {}
    for name, selected_run, selected_profile in variants:
        path, resolved_run = resolve_lens_artifact(
            OUT_DIR, model_id, name, run_id=selected_run
        )
        profile, resolved_profile, _ = _load_profile(path, selected_profile)
        lenses[name] = JacobianLens.load(path)
        paths[name], run_ids[name] = path, resolved_run
        profiles[name], profile_ids[name] = profile, resolved_profile
        identities[name] = lens_artifact_identity(path, resolved_run)
    layers = sorted(set.intersection(*(set(lens.source_layers) for lens in lenses.values())))
    if not layers:
        raise ValueError("selected lenses have no source layers in common")

    _, items = load_eval_set(f"/root/data/evaluations/lens-eval-{category}.json")
    if item_name:
        items = [item for item in items if item.get("name") == item_name]
        if not items:
            raise ValueError(f"category {category!r} has no item {item_name!r}")
    elif item_sample_seed is not None and n_items < len(items):
        import random
        indices = sorted(random.Random(f"{category}:{item_sample_seed}").sample(
            range(len(items)), n_items
        ))
        items = [items[index] for index in indices]
    else:
        items = items[:n_items]

    report = {
        "schema": "lens_inspection.v2", "model_id": model_id,
        "category": category, "variant": variant,
        "baseline_variant": baseline_variant, "run_ids": run_ids,
        "lens_artifact_identities": identities, "profile_ids": profile_ids,
        "layers": layers, "estimator": "original-activation-null-z.v1",
        "items": [],
    }
    rule = READOUT_RULE[category]
    for item in items:
        prompt = item["prompt"]
        if not isinstance(prompt, str):
            prompt = model.tokenizer.apply_chat_template(
                prompt, tokenize=False, add_generation_prompt=True
            )
        input_ids = model.encode(prompt, max_length=512)
        position = _readout_position(rule, input_ids, model.tokenizer)
        logits = {
            name: lens.apply(model, prompt, layers=layers, positions=[position],
                             max_seq_len=512)[0]
            for name, lens in lenses.items()
        }
        evidence = {
            name: concept_evidence(
                logits[name], layers, model.tokenizer, profiles[name], prompt=prompt,
                candidate_pool=candidate_pool, limit=evidence_limit,
                expected_identity={"model_id": model_id, "variant": name,
                                   **identities[name], **model_identity},
                namespace=f"{category}:{item.get('name', '')}:{name}",
            ) for name in lenses
        }
        targets = []
        for intermediate in item.get("intermediates", ()):
            ids = candidate_token_ids(model.tokenizer, intermediate)
            targets.append({
                "text": intermediate,
                "lenses": {name: target_trace(values, layers, ids, model.tokenizer)
                           for name, values in logits.items()},
            })
        row = {
            "name": item.get("name", ""), "prompt": prompt,
            "position": position, "seq_len": int(input_ids.shape[1]),
            "behavioral_target": item.get("target"),
            "behavioral_targets": item_answer_set(item),
            "intermediates": list(item.get("intermediates", ())),
            "reference_concepts": _reference_concepts(model.tokenizer, category, item),
            "targets": targets, "concept_evidence": evidence,
            "raw_readouts": {
                str(layer): {name: readable_top_tokens(values[layer], model.tokenizer, top_k)
                             for name, values in logits.items()}
                for layer in layers
            },
            "concept_comparison": None,
        }
        if baseline_variant and baseline_variant in evidence:
            row["concept_comparison"] = compare_concept_evidence(
                evidence[baseline_variant], evidence[variant]
            )
        report["items"].append(row)

    report_name = f"{category}--{item_name}.json" if item_name else f"{category}.json"
    parts = [os.path.dirname(paths[variant]), "readouts-v2"]
    if report_group:
        parts.extend(("calibrations", _safe_artifact_id(report_group, "report group")))
    report_path = os.path.join(*parts, report_name)
    write_json_atomic(report_path, report)
    outputs.commit()
    report["report_path"] = report_path
    return report


@app.function(
    image=image,
    volumes=VOLUMES,
    timeout=600,
    secrets=[ANTHROPIC_SECRET],
)
def summarize_concept_report(report_path: str, model: str = "claude-sonnet-5") -> dict:
    """Optionally render validated evidence; never alter the evidence itself."""
    import hashlib
    from datetime import datetime, timezone
    from pathlib import Path
    import anthropic

    from rlens.presentation import (
        SUMMARY_TEMPLATE, compact_summary_input, validate_summary,
    )

    resolved = Path(report_path).resolve()
    output_root = Path(OUT_DIR).resolve()
    if output_root not in resolved.parents:
        raise ValueError("summary input must be a private report on the output volume")
    report = json.loads(resolved.read_text())
    compact_items, valid_ids = compact_summary_input(report)
    schema = {
        "type": "object", "additionalProperties": False,
        "required": ["summary", "cited_evidence_ids", "caveats"],
        "properties": {
            "summary": {"type": "string"},
            "cited_evidence_ids": {"type": "array", "uniqueItems": True,
                                    "items": {"type": "string"}},
            "caveats": {"type": "array", "items": {"type": "string"}},
        },
    }
    prompt = SUMMARY_TEMPLATE + "\n\n" + json.dumps(compact_items, ensure_ascii=False)
    client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    response = client.messages.create(
        model=model, max_tokens=800,
        messages=[{"role": "user", "content": prompt}],
        output_config={"format": {"type": "json_schema", "schema": schema}},
    )
    if response.stop_reason != "end_turn" or not response.content:
        raise RuntimeError(f"Anthropic summary stopped with {response.stop_reason!r}")
    document = validate_summary(json.loads(response.content[0].text), valid_ids)
    summary = {
        "schema": "summary.v1", "source_report": str(resolved),
        "model": model,
        "prompt_template": "evidence-summary.v1",
        "prompt_template_sha256": "sha256:" + hashlib.sha256(
            SUMMARY_TEMPLATE.encode()
        ).hexdigest(),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "result": document,
        "usage": {"input_tokens": response.usage.input_tokens,
                  "output_tokens": response.usage.output_tokens},
    }
    destination = resolved.with_suffix(".summary.json")
    write_json_atomic(destination, summary)
    outputs.commit()
    return {"summary_path": str(destination), **summary}


@app.function(image=image, timeout=300, secrets=[ANTHROPIC_SECRET])
def verify_anthropic_summary_api(model: str = "claude-sonnet-5") -> dict:
    """Exercise authentication and structured output without exposing the key."""
    import anthropic

    response = anthropic.Anthropic(
        api_key=os.environ["ANTHROPIC_API_KEY"]
    ).messages.create(
        model=model,
        max_tokens=32,
        messages=[{"role": "user", "content": "Return ready=true."}],
        output_config={"format": {
            "type": "json_schema",
            "schema": {
                "type": "object", "additionalProperties": False,
                "required": ["ready"],
                "properties": {"ready": {"type": "boolean", "const": True}},
            },
        }},
    )
    result = json.loads(response.content[0].text)
    return {
        "authenticated": result == {"ready": True},
        "model": response.model,
        "stop_reason": response.stop_reason,
    }


@app.function(timeout=6 * 3600, volumes=VOLUMES)
def validate_causal_reports(
    model_id: str,
    reports: list[dict],
    thresholds: dict[str, float],
    run_ids: dict[str, str | None],
    test_keys: list[str],
    seed: int = 0,
) -> dict:
    """Validate selected hypotheses by ablating their Jacobian directions."""
    import torch
    from jlens import JacobianLens

    from rlens.calibration import causal_reliability, normalize_answer_sets
    from rlens.causal import (
        DirectionAblation, continuation_equivalence_log_likelihood,
        matched_control_token, token_direction,
    )

    outputs.reload()
    hf_model, model = _load(model_id)
    lenses = {}
    for variant, run_id in run_ids.items():
        path, _ = resolve_lens_artifact(OUT_DIR, model_id, variant, run_id=run_id)
        lenses[variant] = JacobianLens.load(path)
    test = set(test_keys)
    candidates_by_lens = {variant: [] for variant in lenses}
    jobs = []
    for report in reports:
        category = report["category"]
        if category in {"association", "typo"}:
            continue
        for item in report.get("items", ()):
            key = f"{category}:{item['name']}"
            if key not in test:
                continue
            targets = item.get("behavioral_targets")
            if targets is None:
                target = item.get("behavioral_target")
                targets = [target] if target else []
            if not targets and category == "poetry":
                targets = item.get("intermediates", [None])[:1]
            targets = [target for target in targets if isinstance(target, str)]
            if not targets:
                continue
            targets = normalize_answer_sets([targets])[0]
            for variant, result in item["concept_evidence"].items():
                references = set(item["reference_concepts"])
                eligible = [row for row in result["evidence"]
                            if row["concept"] in references
                            and not row.get("prompt_copy", False)
                            and float(row["peak_null_z"]) >= thresholds[variant]]
                if not eligible:
                    continue
                selected = max(eligible, key=lambda row: row["peak_null_z"])
                jobs.append((report, item, variant, selected, targets))
                peak = next(row for row in selected["layer_trace"]
                            if row["layer"] == selected["peak_layer"])
                candidates_by_lens[variant].append(int(peak["token_id"]))

    rows = []
    shuffle_offsets = {variant: 0 for variant in lenses}
    with torch.no_grad():
        for report, item, variant, selected, targets in jobs:
            prompt = item["prompt"]
            prefix_ids = model.encode(prompt, max_length=512)
            prefix_length = prefix_ids.shape[1]
            target_id_sequences = []
            rejected_targets = []
            for target in targets:
                full_ids = model.encode(prompt + target, max_length=512)
                if (full_ids.shape[1] <= prefix_length
                        or not torch.equal(full_ids[:, :prefix_length], prefix_ids)):
                    rejected_targets.append(target)
                    continue
                target_id_sequences.append(full_ids[:, prefix_length:])
            if not target_id_sequences:
                rows.append({
                    "category": report["category"], "item_id": item["name"],
                    "lens": variant, "status": "skipped_tokenization_boundary",
                    "targets": targets,
                })
                continue
            position = int(item["position"])
            lens = lenses[variant]
            logits, _, _ = lens.apply(
                model, prompt, layers=report["layers"], positions=[position]
            )
            peak_layer = int(selected["peak_layer"])
            peak_trace = next(row for row in selected["layer_trace"]
                              if int(row["layer"]) == peak_layer)
            candidate_id = int(peak_trace["token_id"])
            peak_logits = logits[peak_layer].reshape(-1)
            order = peak_logits.argsort(descending=True)
            ranks = torch.empty_like(order)
            ranks[order] = torch.arange(order.numel(), device=order.device)
            unembedding = model._lm_head.weight.detach().cpu()
            control_id = matched_control_token(
                candidate_id, ranks.cpu(), unembedding,
                seed=seed + len(rows),
            )
            pool = candidates_by_lens[variant]
            shuffle_offsets[variant] += 1
            shuffled_id = pool[shuffle_offsets[variant] % len(pool)]
            if shuffled_id == candidate_id:
                shuffled_id = control_id
            episodes = [episode for episode in selected.get("episodes", ())
                        if episode["start_layer"] <= peak_layer <= episode["end_layer"]]
            layers = (list(range(episodes[0]["start_layer"],
                                 episodes[0]["end_layer"] + 1))
                      if episodes else [peak_layer])

            def directions(token_id: int):
                return {layer: token_direction(
                    lens.jacobians[layer], unembedding, token_id
                ) for layer in layers}

            baseline = continuation_equivalence_log_likelihood(
                hf_model, prefix_ids, target_id_sequences
            )
            losses = {}
            for name, token_id in (("candidate", candidate_id),
                                   ("matched", control_id),
                                   ("shuffled", shuffled_id)):
                with DirectionAblation(model.layers, directions(token_id),
                                       position=position, strength=1.0):
                    ablated = continuation_equivalence_log_likelihood(
                        hf_model, prefix_ids, target_id_sequences
                    )
                losses[name] = baseline - ablated
            rows.append({
                "category": report["category"], "item_id": item["name"],
                "lens": variant, "status": "measured",
                "concept": selected["concept"], "evidence_id": selected["evidence_id"],
                "layers": layers, "target": targets[0], "targets": targets,
                "rejected_targets": rejected_targets,
                "candidate_target_loss": losses["candidate"],
                "matched_control_target_loss": losses["matched"],
                "shuffled_control_target_loss": losses["shuffled"],
                "control_target_loss": (losses["matched"] + losses["shuffled"]) / 2,
            })
    measured = [row for row in rows if row.get("status") == "measured"]
    return {
        "schema": "causal_validation.v1", "rows": rows,
        "by_lens": {
            variant: causal_reliability(
                [row for row in measured if row["lens"] == variant], seed=seed
            ) for variant in lenses
        },
    }


# --------------------------------------------------------------------------
# entrypoints
# --------------------------------------------------------------------------


@app.local_entrypoint()
def verify(model_id: str = "Qwen/Qwen3-0.6B", dtype: str = "float32"):
    verify_rules.with_options(gpu=_gpu_for(model_id)).remote(model_id, dtype)


#: Rule presets. "all" is the paper's R-lens; the rest exist so a per-rule
#: ablation can be run without editing code.
RULE_PRESETS: dict[str, dict] = {
    "all": {"ln_rule": True, "identity_rule": True, "half_rule": True},
    "ln": {"ln_rule": True, "identity_rule": False, "half_rule": False},
    "identity": {"ln_rule": False, "identity_rule": True, "half_rule": False},
    "half": {"ln_rule": False, "identity_rule": False, "half_rule": True},
    "ln+identity": {"ln_rule": True, "identity_rule": True, "half_rule": False},
    "ln+half": {"ln_rule": True, "identity_rule": False, "half_rule": True},
    "identity+half": {"ln_rule": False, "identity_rule": True, "half_rule": True},
}


@app.local_entrypoint()
def fit(
    model_id: str = "Qwen/Qwen3-0.6B",
    variant: str = "both",
    n_prompts: int = 100,
    n_shards: int = 4,
    dim_batch: int = 32,
    max_seq_len: int = 128,
    rules_preset: str = "all",
    ln_scope: str = "residual",
    gpu: str = "",
):
    """Fit J-lens, R-lens, or both, sharded across containers.

    ``--rules-preset`` selects which rules the R-lens gets; anything other
    than ``all`` is tagged into the variant name so ablation lenses do not
    overwrite the headline pair.
    """
    if rules_preset not in RULE_PRESETS:
        raise SystemExit(
            f"unknown --rules-preset {rules_preset!r}; "
            f"choose from {sorted(RULE_PRESETS)}"
        )
    rules = {**RULE_PRESETS[rules_preset], "ln_scope": ln_scope}
    r_name = "r-lens" if rules_preset == "all" else f"r-lens-{rules_preset}"
    variants = ["j-lens", r_name] if variant == "both" else [
        r_name if variant == "r-lens" else variant
    ]
    gpu = gpu or _gpu_for(model_id)
    sharded = fit_shard.with_options(gpu=gpu)

    for name in variants:
        specs = [
            {
                "model_id": model_id,
                "variant": name,
                "shard": s,
                "n_shards": n_shards,
                "n_prompts": n_prompts,
                "dim_batch": dim_batch,
                "max_seq_len": max_seq_len,
                "rules": rules,
                "gpu": gpu,
            }
            for s in range(n_shards)
        ]
        shard_results = list(sharded.map(specs))
        meta = {
            "model_id": model_id,
            "variant": name,
            "rules_preset": rules_preset if name != "j-lens" else "none",
            "rules": rules if name != "j-lens" else {},
            "n_prompts_requested": n_prompts,
            "n_shards": n_shards,
            "dim_batch": dim_batch,
            "max_seq_len": max_seq_len,
            "gpu": gpu,
            "corpus": "pile-10k",
            "corpus_offset": 0,
            "corpus_seed": 0,
        }
        merge_shards.remote(model_id, name, shard_results, meta)


@app.local_entrypoint()
def publish_hf(
    model_id: str = "Qwen/Qwen3-0.6B",
    variant: str = "r-lens",
    repo_id: str = "hisku/open-r-lens-artifacts",
    run_id: str = "",
):
    """Publish one completed run to a private Hugging Face dataset repo."""
    result = publish_run_to_hf.remote(
        model_id, variant, repo_id, run_id=run_id or None
    )
    print(json.dumps(result, indent=2))


@app.local_entrypoint()
def released_compare(
    model_id: str = "Qwen/Qwen3.5-4B",
    released_slug: str = "qwen3.5-4b",
    run_id_j: str = "",
    run_id_r: str = "",
):
    """Run the 2x2 comparison on Modal, where both lenses already are."""
    compare_to_released.remote(
        model_id,
        released_slug,
        run_id_j=run_id_j or None,
        run_id_r=run_id_r or None,
    )


@app.local_entrypoint()
def merge_check(
    model_id: str = "Qwen/Qwen3.5-4B",
    variant: str = "r-lens",
    n_shards: int = 5,
    run_id: str = "",
):
    verify_merge.remote(model_id, variant, n_shards, run_id or None)


@app.local_entrypoint()
def shard_check(
    model_id: str = "Qwen/Qwen3.5-4B",
    n_shards: int = 5,
    layers: str = "0,1,2,3,10",
    run_id_j: str = "",
    run_id_r: str = "",
):
    """Compare per-shard spread of J and R at given layers."""
    wanted = [int(x) for x in layers.split(",")]
    fn = shard_diagnostics
    for variant, run_id in (("j-lens", run_id_j), ("r-lens", run_id_r)):
        fn.remote(model_id, variant, n_shards, wanted, run_id or None)


@app.local_entrypoint()
def merge_existing(
    model_id: str = "Qwen/Qwen3-0.6B",
    variant: str = "r-lens-paper",
    n_shards: int = 5,
    run_id: str = "",
):
    """Merge shards already on the volume, without refitting.

    Fitting is the expensive half; a merge that fails for an unrelated reason
    should not cost a refit.
    """
    legacy = not run_id
    if legacy:
        from rlens.checkpoints import checkpoint_run_id

        slug = model_slug(model_id)
        paths = [
            f"{OUT_DIR}/{slug}/{variant}-shard{s}of{n_shards}/lens.pt"
            for s in range(n_shards)
        ]
        run_id = "legacy-" + checkpoint_run_id(
            {
                "schema_version": 1,
                "model_id": model_id,
                "variant": variant,
                "n_shards": n_shards,
                "paths": paths,
            }
        )
    else:
        paths = [
            str(
                artifact_shard_path(
                    OUT_DIR,
                    model_id,
                    variant,
                    run_id,
                    shard=shard,
                    n_shards=n_shards,
                )
            )
            for shard in range(n_shards)
        ]
    shard_results = [
        {
            "path": path,
            "run_id": run_id,
            "shard": shard,
            "n_shards": n_shards,
            "legacy": legacy,
        }
        for shard, path in enumerate(paths)
    ]
    merge_shards.remote(
        model_id,
        variant,
        shard_results,
        {"model_id": model_id, "variant": variant, "n_shards": n_shards,
         "note": "merged from existing shards", "legacy_shards": legacy},
    )


@app.local_entrypoint()
def logit_lens_floor(
    model_id: str = "Qwen/Qwen3-0.6B",
    variant: str = "j-lens",
    k: int = 10,
    run_id: str = "",
):
    """The sanity floor: does transporting through J_l beat not transporting?"""
    scorer = evaluate_lens.with_options(gpu=_gpu_for(model_id))
    with_j = scorer.remote(
        model_id, variant, k=k, use_jacobian=True, run_id=run_id or None
    )
    without = scorer.remote(
        model_id, variant, k=k, use_jacobian=False, run_id=run_id or None
    )
    print(f"\n=== pass@{k}: {variant} transport vs raw logit lens ===")
    for window in ("all_layers", "early_layers"):
        print(f"\n{window}:")
        for category in sorted(with_j[window]):
            a, b = with_j[window][category], without[window][category]
            print(f"  {category:14s} J_l={a:.3f}  logit-lens={b:.3f}  delta={a - b:+.3f}")


@app.local_entrypoint()
def eval_released(
    model_id: str = "Qwen/Qwen3.5-4B",
    released_slug: str = "qwen3.5-4b",
    k: int = 10,
):
    """Score both released lenses with our harness and print the delta."""
    scorer = evaluate_released.with_options(gpu=_gpu_for(model_id))
    results = {
        v: scorer.remote(model_id, released_slug, v, k=k) for v in ("j-lens", "r-lens")
    }
    print(f"\n=== released {released_slug}: pass@{k}, r-lens minus j-lens ===")
    for window in ("all_layers", "early_layers"):
        print(f"\n{window}:")
        for category in sorted(results["j-lens"][window]):
            j = results["j-lens"][window][category]
            r = results["r-lens"][window][category]
            print(f"  {category:14s} j={j:.3f}  r={r:.3f}  delta={r - j:+.3f}")



@app.local_entrypoint()
def upgrade_manifest(
    model_id: str = "Qwen/Qwen3-0.6B",
    variants: str = "j-lens,r-lens",
):
    """Explicitly migrate selected v1 latest manifests to hash-bound v2."""
    for variant in (value.strip() for value in variants.split(",") if value.strip()):
        result = migrate_manifest.remote(model_id, variant)
        print(f"{variant}: {result['lens_sha256']}")


@app.local_entrypoint()
def import_legacy(
    model_id: str = "Qwen/Qwen3-0.6B",
    variants: str = "j-lens,r-lens",
):
    """Import flat Modal lenses into private immutable run directories."""
    for variant in (value.strip() for value in variants.split(",") if value.strip()):
        result = import_legacy_lens.remote(model_id, variant)
        print(f"{variant}: {result['run_id']} {result['identity']['lens_sha256']}")


@app.local_entrypoint()
def profile_null(
    model_id: str = "Qwen/Qwen3-0.6B",
    variant: str = "r-lens",
    profile_id: str = "",
    run_id: str = "",
    n_prompts: int = 256,
    corpus_offset: int = 8000,
    corpus_seed: int = 0,
):
    """Build an independent null profile; this does not make it calibrated."""
    profile_id = profile_id or uuid.uuid4().hex
    result = build_null_profile.with_options(gpu=_gpu_for(model_id)).remote(
        model_id, variant, profile_id, run_id or None,
        n_prompts, corpus_offset, corpus_seed,
    )
    print(json.dumps(result, indent=2))


@app.local_entrypoint()
def inspect(
    model_id: str = "Qwen/Qwen3-0.6B",
    variant: str = "r-lens",
    baseline_variant: str = "j-lens",
    category: str = "association",
    n_items: int = 4,
    top_k: int = 10,
    candidate_pool: int = 64,
    evidence_limit: int = 8,
    run_id: str = "",
    baseline_run_id: str = "",
    profile_id: str = "",
    baseline_profile_id: str = "",
    item_name: str = "",
):
    """Compare null-adjusted evidence from the original activation."""
    result = inspect_concept_evidence.with_options(gpu=_gpu_for(model_id)).remote(
        model_id, variant, category, n_items, top_k, candidate_pool,
        run_id or None, profile_id or None,
        baseline_variant or None, baseline_run_id or None,
        baseline_profile_id or None, item_name or None,
        evidence_limit=evidence_limit,
    )
    print(f"structured report: {result['report_path']}")
    for item in result["items"]:
        print(f"\n{item['name']}")
        for lens, evidence in item["concept_evidence"].items():
            supported = [row for row in evidence["evidence"] if row["supported"]]
            rendered = ", ".join(
                f"{row['display']} (z={row['peak_null_z']:.2f}, L{row['peak_layer']})"
                for row in supported
            )
            print(f"  {lens}: {rendered or '(abstained)'}")


@app.function(image=image, timeout=24 * 3600)
def run_calibration(
    model_id: str = "Qwen/Qwen3-0.6B",
    variant: str = "r-lens",
    baseline_variant: str = "j-lens",
    categories: str = "association,multihop,multilingual,order-ops,poetry,typo",
    items_per_category: int = 0,
    split_seed: int = 0,
    null_prompts: int = 256,
    null_offset: int = 8000,
    run_id: str = "",
    baseline_run_id: str = "",
    profile_id: str = "",
):
    """Run concept-disjoint held-out and causal gates before publishing profiles."""
    from rlens.calibration import concept_disjoint_split, evidence_records, validate_reliability

    selected_categories = [value.strip() for value in categories.split(",") if value.strip()]
    if not selected_categories or len(selected_categories) != len(set(selected_categories)):
        raise ValueError("categories must be non-empty and unique")
    reuse_profiles = bool(profile_id)
    profile_id = profile_id or uuid.uuid4().hex
    selected_variants = [baseline_variant, variant] if baseline_variant else [variant]
    selected_runs = {
        variant: run_id or None,
        **({baseline_variant: baseline_run_id or None} if baseline_variant else {}),
    }
    if not reuse_profiles:
        profiler = build_null_profile.with_options(gpu=_gpu_for(model_id))
        profile_calls = [
            profiler.spawn(
                model_id, name, profile_id, selected_runs[name],
                null_prompts, null_offset, split_seed,
            )
            for name in selected_variants
        ]
        for call in profile_calls:
            call.get()

    inspector = inspect_concept_evidence.with_options(gpu=_gpu_for(model_id))
    report_calls = [
        inspector.spawn(
            model_id, variant, category,
            items_per_category or 100000, 10, 64,
            selected_runs[variant], profile_id,
            baseline_variant or None,
            selected_runs.get(baseline_variant) if baseline_variant else None,
            profile_id if baseline_variant else None,
            item_sample_seed=split_seed if items_per_category else None,
            report_group=profile_id, evidence_limit=64,
        )
        for category in selected_categories
    ]
    reports = [call.get() for call in report_calls]
    records = evidence_records(reports)
    splits = concept_disjoint_split(records, seed=split_seed)
    reliability = {
        name: validate_reliability(
            splits["validation"], splits["test"], name,
            minimum_precision=0.8, minimum_coverage=0.25,
            minimum_category_precision=0.7,
        ) for name in selected_variants
    }
    failed = [name for name, result in reliability.items()
              if result["status"] != "passed"]
    print(json.dumps({"profile_id": profile_id, "reliability": reliability}, indent=2))
    if failed:
        save_validation_report.remote(
            model_id, variant, reports[0]["run_ids"][variant], profile_id,
            {"status": "failed_held_out", "profile_id": profile_id,
             "split_seed": split_seed, "reliability": reliability},
        )
        raise SystemExit(
            "held-out reliability gate failed for " + ", ".join(failed)
            + "; profiles remain unpublished and the PR must not be merged"
        )
    thresholds = {
        name: float(result["selection"]["threshold_z"])
        for name, result in reliability.items()
    }
    test_keys = [f"{row['category']}:{row['item_id']}" for row in splits["test"]]
    resolved_runs = reports[0]["run_ids"]
    causal = validate_causal_reports.with_options(gpu=_gpu_for(model_id)).remote(
        model_id, reports, thresholds, resolved_runs, test_keys, split_seed
    )
    print(json.dumps({"causal": causal["by_lens"]}, indent=2))
    causal_failed = [name for name, result in causal["by_lens"].items()
                     if result["status"] != "passed"]
    if causal_failed:
        save_validation_report.remote(
            model_id, variant, resolved_runs[variant], profile_id,
            {"status": "failed_causal", "profile_id": profile_id,
             "split_seed": split_seed, "reliability": reliability,
             "causal": causal},
        )
        raise SystemExit(
            "causal reliability gate failed for " + ", ".join(causal_failed)
            + "; profiles remain unpublished and the PR must not be merged"
        )
    for name in selected_variants:
        attach_profile_selection.remote(
            model_id, name, profile_id,
            {
                "threshold_z": thresholds[name],
                "validation": reliability[name]["selection"],
                "held_out_test": reliability[name]["test"],
                "causal": causal["by_lens"][name],
            },
            resolved_runs[name],
        )
    saved = save_validation_report.remote(
        model_id, variant, resolved_runs[variant], profile_id,
        {"status": "passed", "profile_id": profile_id,
         "published_profile_id": f"{profile_id}-calibrated",
         "split_seed": split_seed, "reliability": reliability,
         "causal": causal},
    )
    print(f"validation passed; published profile {profile_id}-calibrated")
    print(f"validation report: {saved['validation_path']}")
    return {
        "status": "passed",
        "profile_id": profile_id,
        "published_profile_id": f"{profile_id}-calibrated",
        "validation_path": saved["validation_path"],
    }


@app.local_entrypoint()
def calibrate(
    model_id: str = "Qwen/Qwen3-0.6B",
    variant: str = "r-lens",
    baseline_variant: str = "j-lens",
    categories: str = "association,multihop,multilingual,order-ops,poetry,typo",
    items_per_category: int = 0,
    split_seed: int = 0,
    null_prompts: int = 256,
    null_offset: int = 8000,
    run_id: str = "",
    baseline_run_id: str = "",
    profile_id: str = "",
):
    """Run calibration in a server-side orchestrator."""
    result = run_calibration.remote(
        model_id, variant, baseline_variant, categories, items_per_category,
        split_seed, null_prompts, null_offset, run_id, baseline_run_id, profile_id,
    )
    print(json.dumps(result, indent=2))


@app.local_entrypoint()
def summarize(report_path: str, model: str = "claude-sonnet-5"):
    """Explicitly send one private prompt/evidence report to Anthropic."""
    result = summarize_concept_report.remote(report_path, model)
    print(f"summary: {result['summary_path']}")
    print(result["result"]["summary"])


@app.local_entrypoint()
def verify_summary_api(model: str = "claude-sonnet-5"):
    """Verify the Modal secret and Anthropic structured-output integration."""
    print(json.dumps(verify_anthropic_summary_api.remote(model), indent=2))


@app.local_entrypoint()
def replicate(
    model_id: str = "Qwen/Qwen3.5-4B",
    n_shards: int = 5,
    dim_batch: int = 8,
    gpu: str = "",
    tag: str = "",
):
    """Fit a J/R pair under the released lenses' exact recorded provenance.

    Corpus, prompt count, truncation, skipped positions and target layer are
    all taken from :data:`RELEASED_CONFIG`, so the result is comparable to
    ``camilablank/workspace-lenses`` rather than merely similar. Compare with
    ``scripts/compare_to_released.py``.
    """
    per_model = RELEASED_CONFIG.get(model_id)
    if per_model is None:
        raise SystemExit(
            f"no released-lens config recorded for {model_id}; "
            f"known: {[k for k in RELEASED_CONFIG if '/' in k]}"
        )
    gpu = gpu or _gpu_for(model_id)
    rules = {**RULE_PRESETS["all"], "ln_scope": "residual", "half_rule_beta": 0.5}
    common = {
        "model_id": model_id,
        "n_prompts": RELEASED_CONFIG["n_prompts"],
        "corpus": RELEASED_CONFIG["corpus"],
        "max_seq_len": RELEASED_CONFIG["max_seq_len"],
        "skip_first": RELEASED_CONFIG["skip_first"],
        "target_layer": per_model["target_layer"],
        "source_layers": list(range(per_model["n_source_layers"])),
        "dim_batch": dim_batch,
        "n_shards": n_shards,
        "rules": rules,
        "checkpoint_every": 5,
        "gpu": gpu,
    }
    sharded = fit_shard.with_options(gpu=gpu)

    # A tag gives replications their own human-readable variant channel. Run
    # IDs prevent artifact collisions even when the tag is omitted.
    suffix = f"-{tag}" if tag else ""
    for name in (f"j-lens{suffix}", f"r-lens{suffix}"):
        specs = [{**common, "variant": name, "shard": s} for s in range(n_shards)]
        shard_results = list(sharded.map(specs))
        merge_shards.remote(
            model_id,
            name,
            shard_results,
            {**{k: v for k, v in common.items() if k != "rules"},
             "variant": name,
             "rules": rules if name.startswith("r-lens") else {},
             "replicating": "camilablank/workspace-lenses",
             "gpu": gpu},
        )


@app.local_entrypoint()
def evaluate(
    model_id: str = "Qwen/Qwen3-0.6B",
    variant: str = "both",
    k: int = 10,
    run_id: str = "",
):
    """Score one variant, or a comma-separated list, or ``both``."""
    variants = (
        ["j-lens", "r-lens"]
        if variant == "both"
        else [v.strip() for v in variant.split(",") if v.strip()]
    )
    if run_id and len(variants) != 1:
        raise SystemExit("--run-id requires exactly one --variant")
    scorer = evaluate_lens.with_options(gpu=_gpu_for(model_id))
    results = {
        name: scorer.remote(model_id, name, k=k, run_id=run_id or None)
        for name in variants
    }
    if len(results) == 2:
        baseline = next(
            (n for n in results if n.startswith("j-lens")), sorted(results)[0]
        )
        other = next(n for n in results if n != baseline)
        print(f"\n=== pass@{k}: {other} minus {baseline} ===")
        for window in ("all_layers", "early_layers"):
            print(f"\n{window}:")
            for category in sorted(results[baseline][window]):
                j = results[baseline][window][category]
                r = results[other][window][category]
                print(f"  {category:14s} j={j:.3f}  r={r:.3f}  delta={r - j:+.3f}")
