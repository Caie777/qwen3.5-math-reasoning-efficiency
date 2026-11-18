"""Offline tests for the asset lock ledger and its verifier.

These never read the real 36 GB of weights: they build a tiny synthetic asset
tree in a temp dir and check that the verifier's contract holds -
present+correct => ok, wrong hash => mismatch, absent => missing.
"""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.verify_assets import verify  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


class AssetLockTests(unittest.TestCase):
    def test_lock_file_is_valid_and_pins_everything(self):
        lock = json.loads((ROOT / "configs" / "assets.lock.json").read_text(encoding="utf-8"))
        self.assertEqual(lock["schema_version"], 1)
        self.assertTrue(lock["files"])
        for entry in lock["files"]:
            with self.subTest(path=entry["path"]):
                # Every asset must be pinned by BOTH size and hash, or it cannot
                # be verified offline later.
                self.assertIsInstance(entry.get("bytes"), int)
                self.assertRegex(entry.get("sha256") or "", r"^[0-9a-f]{64}$")
                self.assertTrue(entry.get("revision"))
                self.assertRegex(entry["revision"], r"^[0-9a-f]{40}$")
                # No machine-absolute paths inside the lock.
                self.assertFalse(entry["path"].startswith("/"))

    def test_lock_covers_all_three_routes(self):
        lock = json.loads((ROOT / "configs" / "assets.lock.json").read_text(encoding="utf-8"))
        paths = [e["path"] for e in lock["files"]]
        self.assertTrue(any("4b/original" in p for p in paths), "4B BF16 missing from lock")
        for fmt in ("Q8_0", "Q6_K", "Q4_K_M"):
            self.assertTrue(any(f"Qwen_Qwen3.5-4B-{fmt}.gguf" in p for p in paths), fmt)
        for fmt in ("Q4_K_M", "Q3_K_M", "Q2_K"):
            self.assertTrue(any(f"Qwen_Qwen3.5-9B-{fmt}.gguf" in p for p in paths), fmt)


class VerifierContractTests(unittest.TestCase):
    def _lock(self, root: Path, files):
        return {"root": str(root), "root_env": "TEST_ASSETS_UNUSED", "files": files}

    def _entry(self, rel: str, data: bytes):
        return {"path": rel, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(),
                "revision": "0" * 40}

    def test_present_and_correct_is_ok(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "a.bin").write_bytes(b"hello")
            report = verify(self._lock(root, [self._entry("a.bin", b"hello")]))
            self.assertTrue(report["ok"])
            self.assertEqual(report["files"][0]["status"], "ok")

    def test_wrong_content_is_a_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "a.bin").write_bytes(b"tampered")
            report = verify(self._lock(root, [self._entry("a.bin", b"hello")]))
            self.assertFalse(report["ok"])
            self.assertEqual(report["files"][0]["status"], "mismatch")
            self.assertIn("a.bin", report["mismatched"])

    def test_wrong_size_is_a_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "a.bin").write_bytes(b"hello!")
            entry = self._entry("a.bin", b"hello")
            report = verify(self._lock(root, [entry]))
            self.assertEqual(report["files"][0]["status"], "mismatch")

    def test_absent_file_is_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            report = verify(self._lock(root, [self._entry("nope.bin", b"x")]))
            self.assertFalse(report["ok"])
            self.assertEqual(report["files"][0]["status"], "missing")
            self.assertIn("nope.bin", report["missing"])

    def test_allow_missing_tolerates_pending_downloads(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            report = verify(self._lock(root, [self._entry("nope.bin", b"x")]),
                            allow_missing=True)
            self.assertTrue(report["ok"])
            self.assertEqual(len(report["missing"]), 1)

    def test_mismatch_is_never_tolerated(self):
        """A corrupt file fails even with --allow-missing."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "a.bin").write_bytes(b"wrong")
            report = verify(self._lock(root, [self._entry("a.bin", b"hello")]),
                            allow_missing=True)
            self.assertFalse(report["ok"])


if __name__ == "__main__":
    unittest.main()
