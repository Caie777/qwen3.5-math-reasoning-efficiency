"""Offline, exact replay of Astra's *evaluated BF16* Qwen3.5-0.8B p50c edit.

The author archives are data, not executable code. See the pinned log and the
release model card in the constants below. This module never fetches anything.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from math import prod
from pathlib import Path

import numpy as np

BASE_REPO = "Qwen/Qwen3.5-0.8B"
BASE_REVISION = "2fc06364715b967f1860aea9cf38778875588b17"
LOG_REVISION = "4d09ba6d6a7e891dd8063974dfe81b3d78e3494f"
LOG_ROOT = f"https://github.com/RikiyaT/lm_understand-logs/tree/{LOG_REVISION}/exp8_math/runs/p50c"
RELEASE = "https://huggingface.co/RikiyaT/Qwen3.5-0.8B-weight-space-programming"
DEFAULT_EDIT_DIR = Path(__file__).resolve().parents[1] / "outputs/weight_editing_reproduction_v1/astra"
ARTIFACTS = {
    "manifest.json": (1326, "83185c1db46e3dafb34af645f8c5ce033c09cc99d4512b9e1b8e3aba9d269225"),
    "edit.npz": (387619, "e92a92aafd1f1068b4fd94aa0fbe081ba3ddea2047ee7bcac7161d861be299e7"),
}
SHAPE = (1024, 3584)
LAYERS = (15, 19)
NAMES = tuple(f"model.language_model.layers.{i}.mlp.down_proj.weight" for i in LAYERS)


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _artifact(edit_dir, name):
    path = Path(edit_dir) / name
    size, digest = ARTIFACTS[name]
    with path.open("rb") as f:
        raw = f.read(size + 1)
    if len(raw) != size or _sha(raw) != digest:
        raise ValueError(f"Wrong Astra p50c artifact size or SHA-256: {path}")
    return raw


def _load(edit_dir):
    manifest = json.loads(_artifact(edit_dir, "manifest.json"))
    rows = manifest["tensors"]
    arrays = []
    with np.load(io.BytesIO(_artifact(edit_dir, "edit.npz")), allow_pickle=False) as patch:
        if tuple(row["name"] for row in rows) != NAMES or set(patch.files) != {
            "t0_idx", "t0_val", "t1_idx", "t1_val"
        }:
            raise ValueError("Unexpected Astra p50c manifest or archive schema")
        for i, row in enumerate(rows):
            idx, val = patch[f"t{i}_idx"], patch[f"t{i}_val"]
            if (row["form"], row["dtype"], tuple(row["shape"])) != ("sparse", "bfloat16", SHAPE):
                raise ValueError(f"Unexpected source tensor description: {row['name']}")
            if (idx.dtype != np.dtype("<i4") or val.dtype != np.dtype("<u2")
                or idx.shape != (row["changed_entries"],) or idx.shape != val.shape
                or not len(idx) or idx[0] < 0 or idx[-1] >= prod(SHAPE)
                or not np.all(idx[1:] > idx[:-1])
                or np.unique(idx % SHAPE[1]).size != row["changed_columns"]
                or np.unique(idx // SHAPE[1]).size != row["changed_rows"]):
                raise ValueError(f"Invalid Astra p50c sparse arrays: {row['name']}")
            arrays.append((row, idx, val))
    return {
        "run": "p50c", "base_repo": BASE_REPO, "base_revision": BASE_REVISION,
        "logs_revision": LOG_REVISION, "logs_url": LOG_ROOT, "release_url": RELEASE,
        "artifact_sha256": {name: item[1] for name, item in ARTIFACTS.items()},
        "target_representation": "evaluated_bf16_bits",
        "authored_recipe": "W0 - 6 * outer(u, mask64 * (u @ W0)) on layers 15 and 19",
        "touched_entries": 2 * 64 * SHAPE[0],
        "changed_entries": sum(row["changed_entries"] for row in rows),
        "tensors": [{k: v for k, v in row.items() if k != "submitted_file"} for row in rows],
    }, arrays


def _bf16_bits(tensor):
    import torch

    signed = tensor.detach().cpu().contiguous().view(torch.int16).numpy()
    return signed.view(np.uint16).astype("<u2", copy=False)


def _checked_rebuild(base, row, idx, val):
    name = row["name"]
    if base.shape != SHAPE or _sha(base.tobytes()) != row["base_sha256"]:
        raise ValueError(f"Incompatible Astra p50c base tensor: {name}")
    rebuilt = base.copy().reshape(-1)
    if np.any(rebuilt[idx] == val):
        raise ValueError(f"Astra p50c archive includes a non-changing entry: {name}")
    rebuilt[idx] = val
    if _sha(rebuilt.tobytes()) != row["edited_sha256"]:
        raise ValueError(f"Astra p50c edited tensor hash mismatch: {name}")
    return rebuilt.reshape(SHAPE)


def prepare(model_path=None, edit_dir=DEFAULT_EDIT_DIR):
    """Read pinned patch metadata; optionally verify reconstruction from a local Base file.

    model_path can be a .safetensors file or its snapshot directory. Only the two
    target tensors are read, and nothing is written. The result is JSON-safe.
    """
    metadata, arrays = _load(edit_dir)
    metadata["verified_against_base"] = False
    if model_path is not None:
        from safetensors import safe_open
        import torch

        path = Path(model_path)
        if path.is_dir():
            index = path / "model.safetensors.index.json"
            files = (json.loads(index.read_text(encoding="utf-8"))["weight_map"]
                     if index.is_file() else dict.fromkeys(NAMES, "model.safetensors"))
        else:
            files = dict.fromkeys(NAMES, path.name)
            path = path.parent
        for row, idx, val in arrays:
            name = row["name"]
            with safe_open(path / files[name], framework="pt", device="cpu") as f:
                tensor = f.get_tensor(name)
                if tensor.dtype != torch.bfloat16:
                    raise ValueError(f"Expected BF16 storage for {name}")
                _checked_rebuild(_bf16_bits(tensor), row, idx, val)
        metadata.update(verified_against_base=True, base_validation_scope="two author target tensors")
    return metadata


def apply(model, edit_dir=DEFAULT_EDIT_DIR):
    """Apply exact author BF16 substitutions to a live FP32 Base model in place.

    Both source and reconstructed hashes are validated before either parameter
    is edited. FP32 Base tensors must be exact widenings of the pinned BF16
    values. No other parameter is touched; applying twice rejects the new base.
    """
    import torch

    metadata, arrays = _load(edit_dir)
    pending = []
    with torch.no_grad():
        for row, idx, val in arrays:
            name = row["name"]
            alternate = name.replace('model.language_model.layers.', 'model.layers.', 1)
            matches = []
            for candidate in dict.fromkeys((name, alternate)):
                try:
                    matches.append((candidate, model.get_parameter(candidate)))
                except AttributeError:
                    continue
            if len(matches) != 1:
                raise ValueError(f'Expected exactly one live parameter binding for {name}')
            live_name, parameter = matches[0]
            row = {**row, 'live_name': live_name}
            if parameter.dtype != torch.float32 or tuple(parameter.shape) != SHAPE:
                raise ValueError(f"Expected FP32 parameter of shape {SHAPE}: {name}")
            src = parameter.detach().cpu().contiguous()
            bf = src.to(torch.bfloat16)
            if not torch.equal(src.view(torch.int32), bf.to(torch.float32).view(torch.int32)):
                raise ValueError(f"Live parameter is not an exact BF16-to-FP32 widening: {name}")
            _checked_rebuild(_bf16_bits(bf), row, idx, val)
            coords = (idx // SHAPE[1], idx % SHAPE[1])
            # Shift the BF16 bits into the high half of the FP32 encoding; no rounding.
            new_fp32 = (val.astype(np.uint32) << 16).view(np.float32)
            pending.append((row, parameter, *(torch.as_tensor(c, dtype=torch.long, device=parameter.device)
                                                 for c in coords), torch.from_numpy(new_fp32).to(parameter.device)))
        for row, parameter, ri, ci, values in pending:
            parameter[ri, ci] = values
            if _sha(_bf16_bits(parameter.to(torch.bfloat16)).tobytes()) != row["edited_sha256"]:
                raise RuntimeError(f"Astra p50c live readback mismatch: {row['name']}")
    metadata.update(verified_against_base=True, verified_live_readback=True,
                    base_validation_scope="two author target tensors", applied_dtype="float32")
    return metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--edit-dir", type=Path, default=DEFAULT_EDIT_DIR)
    parser.add_argument("--model-path", type=Path)
    args = parser.parse_args()
    print(json.dumps(prepare(args.model_path, args.edit_dir), indent=2, ensure_ascii=False))
