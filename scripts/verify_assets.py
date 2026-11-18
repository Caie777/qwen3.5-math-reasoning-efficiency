#!/usr/bin/env python3
"""Verify every downloaded research asset against its pinned upstream SHA256.

Reads `configs/assets.lock.json` (the pinned ledger) and checks file size + SHA256
for each entry. Offline: it never contacts the network - the expected hashes were
resolved once from the Hugging Face API and are recorded in the lock file.

Usage
-----
    python3 scripts/verify_assets.py                 # verify everything present
    python3 scripts/verify_assets.py --allow-missing # report missing files, exit 0
    python3 scripts/verify_assets.py --json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
LOCK = ROOT / "configs" / "assets.lock.json"


def sha256_of(path: Path, chunk: int = 1 << 22) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def verify(lock: dict, allow_missing: bool = False) -> dict:
    root = Path(os.environ.get(lock.get("root_env", "QWEN35_ASSETS"), lock["root"]))
    report = {"root": str(root), "files": [], "ok": True, "missing": [], "mismatched": []}
    for entry in lock["files"]:
        path = root / entry["path"]
        item = {"path": entry["path"], "role": entry.get("role", ""),
                "expected_bytes": entry.get("bytes"), "expected_sha256": entry.get("sha256")}
        if not path.is_file():
            item["status"] = "missing"
            report["missing"].append(entry["path"])
            report["files"].append(item)
            continue
        actual_bytes = path.stat().st_size
        item["actual_bytes"] = actual_bytes
        size_ok = entry.get("bytes") is None or actual_bytes == entry["bytes"]
        actual_sha = sha256_of(path)
        item["actual_sha256"] = actual_sha
        sha_ok = entry.get("sha256") is None or actual_sha == entry["sha256"]
        if size_ok and sha_ok:
            item["status"] = "ok"
        else:
            item["status"] = "mismatch"
            item["size_ok"] = size_ok
            item["sha_ok"] = sha_ok
            report["mismatched"].append(entry["path"])
        report["files"].append(item)
    if report["mismatched"] or (report["missing"] and not allow_missing):
        report["ok"] = False
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--allow-missing", action="store_true",
                        help="treat absent files as pending rather than as a failure")
    parser.add_argument("--json", action="store_true", help="machine-readable output")
    args = parser.parse_args(argv)
    if not LOCK.is_file():
        print(f"error: asset lock file not found: {LOCK}", file=sys.stderr)
        return 2
    lock = json.loads(LOCK.read_text(encoding="utf-8"))
    report = verify(lock, allow_missing=args.allow_missing)
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        for item in report["files"]:
            mark = {"ok": "OK  ", "missing": "MISS", "mismatch": "BAD "}[item["status"]]
            size = item.get("actual_bytes") or item.get("expected_bytes") or 0
            print(f"{mark} {size/1e9:7.2f} GB  {item['path']}")
        print(f"\nok={report['ok']} missing={len(report['missing'])} "
              f"mismatched={len(report['mismatched'])}")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
