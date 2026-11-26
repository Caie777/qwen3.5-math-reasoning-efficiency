#!/usr/bin/env python3
"""Rebuild the two released Qwen3.5-0.8B CLC-sel tensors; no model download or forward pass.

``apply(model)`` edits a CPU FP32 Base loaded by the caller and returns a receipt.
The CLI instead audits the local canonical safetensors shard without loading a model.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = ROOT / "outputs/weight_editing_reproduction_v1/clc/clc_sel.json"
GITHUB_REV = "f0c8d2b9d542bb02a170f2794d2bb2a93c79e7d1"
GITHUB_BLOB = "4cf66222138905028cb8dde92d367f44a603f5ba"
SPEC_URL = f"https://raw.githubusercontent.com/zichuanxu/closing-the-loop/{GITHUB_REV}/edits/clc_sel.json"
SPEC_SHA256 = "2b92aef798d1db797e5b7643b318387839458999115ec0d6ae6cc588bd6362f1"
HF_REV = "094ec1d5f4dcfb558db1ba354c42fd5d810c33fb"
RELEASE_HASHES_URL = f"https://huggingface.co/zichuanxu/Qwen3.5-0.8B-CLC-sel/raw/{HF_REV}/edits.json"
BASE_REV = "2fc06364715b967f1860aea9cf38778875588b17"
SHARD_NAME = "model.safetensors-00001-of-00001.safetensors"
SHARD_SIZE = 1746942600
SHARD_SHA256 = "04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696"
SHAPE = (1024, 3584)
LAYERS = (15, 19)
COLS_PER_LAYER = 64
ALPHA = 6.0
BASE_BF16 = {
    15: "ef60d2c687bab19464dca9c8bfd7777e46ad226df0c9e25643b0bab04b5a1cca",
    19: "638eedeb701b94aa861f4438e615c07ec6c60ee703db1bfee2de577bb6498c3e",
}
EDITED_BF16 = {
    15: "f641692f13ed96e24cd8e1b7e089f936fb71117328e80fc5ba92060726bbf6d9",
    19: "6f7efe93864334edf371af01f05d186bf68de66ae631369ed0711e60cfa4f7df",
}


def _checkpoint_key(layer):
    return f"model.language_model.layers.{layer}.mlp.down_proj.weight"


def _load_spec(path):
    with Path(path).open("rb") as handle:
        raw = handle.read(46881)
    if len(raw) != 46880 or hashlib.sha256(raw).hexdigest() != SPEC_SHA256:
        raise ValueError(f"CLC-sel spec does not match pinned SHA-256: {path}")
    spec = json.loads(raw)
    args = spec["args"]
    if (tuple(args["layers"]) != LAYERS or args["alpha"] != ALPHA or args["k"] != COLS_PER_LAYER
            or set(spec["tensors"]) != {_checkpoint_key(layer) for layer in LAYERS}):
        raise ValueError("CLC-sel spec has unexpected layers, strength or tensor names")
    return spec["tensors"]


def _bf16_sha(tensor, torch):
    # Canonical C-order, little-endian raw BF16 storage, identical to HF edits.json.
    return hashlib.sha256(tensor.contiguous().view(torch.int16).numpy().astype("<i2", copy=False).tobytes()).hexdigest()


def _rebuild(layer, base, spec, np, torch):
    name = _checkpoint_key(layer)
    if tuple(base.shape) != SHAPE or base.device.type != "cpu" or base.dtype != torch.bfloat16:
        raise ValueError(f"{name}: expected a {SHAPE} CPU BF16 source")
    base_sha = _bf16_sha(base, torch)
    if base_sha != BASE_BF16[layer]:
        raise ValueError(f"{name}: source tensor differs from the pinned Base revision (got {base_sha})")
    cols = spec["cols"]
    if (len(cols) != COLS_PER_LAYER or any(type(i) is not int or not 0 <= i < SHAPE[1] for i in cols)
            or sorted(set(cols)) != cols):
        raise ValueError(f"{name}: invalid selected column indices")
    direction = np.asarray(spec["u"], dtype=np.float64)
    norm = np.linalg.norm(direction)
    if direction.shape != (SHAPE[0],) or not np.isfinite(norm) or norm == 0:
        raise ValueError(f"{name}: invalid edit direction")
    unit = direction / norm
    indices = torch.tensor(cols, dtype=torch.long, device="cpu")
    original = base.index_select(1, indices)
    columns = original.float().numpy().astype(np.float64)
    # For c outside cols the rank-one update is zero. Work on the 64 columns
    # only, then use the same FP64 -> FP32 -> BF16 cast as the published build.
    write = unit @ columns
    edited = columns - ALPHA * np.multiply.outer(unit, write)
    replacement = torch.from_numpy(edited.astype(np.float32)).to(torch.bfloat16)
    target = base.contiguous().clone().index_copy_(1, indices, replacement)
    target_sha = _bf16_sha(target, torch)
    if target_sha != EDITED_BF16[layer]:
        raise ValueError(f"{name}: reconstructed BF16 checksum disagrees with HF release (got {target_sha})")
    difference = original.view(torch.int16) != replacement.view(torch.int16)
    receipt = {
        "base_bf16_sha256": base_sha,
        "edited_bf16_sha256": target_sha,
        "published_bf16_sha256": EDITED_BF16[layer],
        "changed_columns": int(difference.any(dim=0).sum()),
        "changed_bf16_entries": int(difference.sum()),
        "selected_columns": cols,
        "relative_frobenius_change_bf16": float((replacement.float() - original.float()).norm() / base.float().norm()),
        "shape": list(SHAPE),
    }
    return indices, replacement, receipt


def _receipt(tensors, mode, np, torch):
    return {
        "schema_version": 1,
        "status": "verified_two_released_bf16_tensors",
        "mode": mode,
        "sources": {
            "article": "https://zichuanxu.me/blog/closing-the-loop/",
            "github_revision": GITHUB_REV,
            "git_blob_sha1": GITHUB_BLOB,
            "spec_url": SPEC_URL,
            "spec_sha256": SPEC_SHA256,
            "base_model": "Qwen/Qwen3.5-0.8B",
            "base_revision": BASE_REV,
            "base_tree_url": f"https://huggingface.co/api/models/Qwen/Qwen3.5-0.8B/tree/{BASE_REV}",
            "hf_release_revision": HF_REV,
            "hf_release_hash_manifest": RELEASE_HASHES_URL,
        },
        "formula": "W[:,cols] -= alpha * outer(unit(u), unit(u) @ W[:,cols])",
        "rounding": "FP64 arithmetic -> FP32 -> BF16 release values; live CPU model receives their exact FP32 expansion",
        "alpha": ALPHA,
        "tensors": tensors,
        "total_selected_entries": len(LAYERS) * SHAPE[0] * COLS_PER_LAYER,
        "total_changed_bf16_entries": sum(row["changed_bf16_entries"] for row in tensors.values()),
        "software": {"numpy": np.__version__, "torch": torch.__version__},
        "scope": "Reconstruction from the public direction/column spec, not re-extraction of practice activations or A100/vLLM reproduction. The release's text-only config and tokenizer assets are not substituted.",
    }


def _parameter(model, layer):
    suffix = f"layers.{layer}.mlp.down_proj.weight"
    candidates = []
    for prefix in ("model.", "model.language_model."):
        try:
            parameter = model.get_parameter(prefix + suffix)
        except AttributeError:
            continue
        candidates.append((prefix + suffix, parameter))
    if len(candidates) != 1:
        raise ValueError(f"CLC-sel requires exactly one live parameter matching {suffix}")
    return candidates[0]


def apply(model, *, spec_path=SPEC):
    """In-place edit of an unmodified CPU FP32 Qwen3.5-0.8B; returns a receipt.

    Both source matrices and both released target hashes are checked before
    writing either matrix. Only the selected columns in those matrices are written.
    Caller must not use the model concurrently with this edit.
    """
    import numpy as np
    import torch

    spec = _load_spec(spec_path)
    changes, receipts = [], {}
    with torch.no_grad():
        for layer in LAYERS:
            live_name, param = _parameter(model, layer)
            if (param.device.type != "cpu" or param.dtype != torch.float32
                    or tuple(param.shape) != SHAPE or not param.is_contiguous()):
                raise ValueError(f"{live_name}: expected a contiguous {SHAPE} CPU FP32 parameter")
            base = param.to(torch.bfloat16)
            if not torch.equal(param, base.float()):
                raise ValueError(f"{live_name}: live FP32 values are not an exact expansion of BF16")
            name = _checkpoint_key(layer)
            indices, replacement, receipt = _rebuild(layer, base, spec[name], np, torch)
            changes.append((param, indices, replacement.float()))
            receipts[name] = {**receipt, "live_parameter": live_name}
        for param, indices, values in changes:
            param.index_copy_(1, indices, values)
    return _receipt(receipts, "apply_cpu_fp32", np, torch)


def audit(snapshot, spec_path=SPEC):
    """Check a local canonical weight shard and reconstruct just its two target tensors."""
    import numpy as np
    import torch
    from safetensors import safe_open

    spec = _load_spec(spec_path)
    shard = Path(snapshot) / SHARD_NAME
    if shard.stat().st_size != SHARD_SIZE:
        raise ValueError(f"Unexpected pinned Base shard size: {shard}")
    with shard.open("rb") as handle:
        shard_sha256 = hashlib.file_digest(handle, "sha256").hexdigest()
    if shard_sha256 != SHARD_SHA256:
        raise ValueError(f"Local Base shard SHA-256 disagrees with the pinned Hugging Face LFS object: {shard}")
    receipts = {}
    with safe_open(shard, framework="pt", device="cpu") as handle:
        for layer in LAYERS:
            name = _checkpoint_key(layer)
            _, _, receipts[name] = _rebuild(layer, handle.get_tensor(name), spec[name], np, torch)
    result = _receipt(receipts, "offline_safetensors_audit", np, torch)
    result["base_shard"] = {"file": shard.name, "bytes": SHARD_SIZE, "sha256": shard_sha256}
    return result


def main():
    from scripts.evaluate_thinking_sft import SNAPSHOT

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-snapshot", type=Path, default=SNAPSHOT, help="local official Base snapshot directory")
    parser.add_argument("--spec", type=Path, default=SPEC, help="copy of the pinned patch JSON")
    parser.add_argument("--output", type=Path, help="also write the audit JSON to a new file")
    args = parser.parse_args()
    body = json.dumps(audit(args.base_snapshot, spec_path=args.spec), indent=2, allow_nan=False)
    if args.output:
        with args.output.open("x", encoding="utf-8") as handle:
            print(body, file=handle)
    print(body)


if __name__ == "__main__":
    main()
