"""Tests for the crash-safe sample journal (long-run resume).

These are the tests that make "an interrupted 4B CPU run does not lose hours of
work" a guarantee rather than an expectation.
"""
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from efficient_llm.evaluation.journal import JournalError, SampleJournal  # noqa: E402


class JournalBasics(unittest.TestCase):
    def test_append_then_read_back(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "j.jsonl"
            journal = SampleJournal(path, identity={"run": "a"}).load()
            journal.append({"sample_id": "1", "correct": True, "grading": {"method": "x"}})
            journal.append({"sample_id": "2", "correct": False})
            journal.close()
            again = SampleJournal(path, identity={"run": "a"}).load()
            self.assertEqual(len(again), 2)
            self.assertTrue(again.get("1")["correct"])
            self.assertFalse(again.get("2")["correct"])
            self.assertIsNone(again.get("3"))
            again.close()

    def test_identity_mismatch_is_refused(self):
        """Reusing another run's journal would mix measurements - refuse it."""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "j.jsonl"
            journal = SampleJournal(path, identity={"run": "a"}).load()
            journal.append({"sample_id": "1", "correct": True})
            journal.close()
            with self.assertRaises(JournalError):
                SampleJournal(path, identity={"run": "b"}).load()

    def test_same_identity_is_accepted(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "j.jsonl"
            journal = SampleJournal(path, identity={"run": "a", "tier": "smoke"}).load()
            journal.append({"sample_id": "1"})
            journal.close()
            again = SampleJournal(path, identity={"run": "a", "tier": "smoke"}).load()
            self.assertEqual(len(again), 1)
            again.close()

    def test_torn_final_line_is_discarded(self):
        """A crash during the last write must not poison the journal."""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "j.jsonl"
            journal = SampleJournal(path, identity={"run": "a"}).load()
            journal.append({"sample_id": "1", "correct": True})
            journal.close()
            with path.open("a", encoding="utf-8") as handle:
                handle.write('{"sample_id": "2", "corr')  # truncated
            again = SampleJournal(path, identity={"run": "a"}).load()
            self.assertEqual(len(again), 1)
            self.assertIn("1", again)
            again.append({"sample_id": "2", "correct": True, "text": "恢复"})
            again.close()
            reopened = SampleJournal(path, identity={"run": "a"}).load()
            self.assertEqual(reopened.completed_ids, ("1", "2"))
            self.assertEqual(reopened.get("2")["text"], "恢复")
            reopened.close()

    def test_identity_is_required_when_reusing_samples(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "j.jsonl"
            path.write_bytes(b'{"sample_id": "1"}\n')
            with self.assertRaisesRegex(JournalError, "missing its run identity"):
                SampleJournal(path, identity={"run": "a"}).load()

    def test_torn_identity_can_be_reinitialized(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "j.jsonl"
            path.write_bytes(b'{"__run_identity__": "\xe4\xbd')
            with SampleJournal(path, identity={"run": "a"}).load() as journal:
                self.assertEqual(len(journal), 0)
                journal.append({"sample_id": "1", "correct": True})
            with SampleJournal(path, identity={"run": "a"}).load() as reopened:
                self.assertEqual(reopened.completed_ids, ("1",))

    def test_corrupt_middle_line_is_an_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "j.jsonl"
            path.write_text('{"sample_id": "1"}\nnot json\n{"sample_id": "2"}\n', encoding="utf-8")
            with self.assertRaises(JournalError):
                SampleJournal(path, identity={}).load()

    def test_missing_file_is_empty_not_an_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            journal = SampleJournal(Path(tmp) / "absent.jsonl", identity={}).load()
            self.assertEqual(len(journal), 0)
            journal.close()

    def test_durable_append_survives_reopen_without_close(self):
        """Each append is flushed+fsync'd, so a reopen sees it."""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "j.jsonl"
            journal = SampleJournal(path, identity={}).load()
            journal.append({"sample_id": "1"})
            # Deliberately do NOT close: simulate a kill after the fsync.
            seen = SampleJournal(path, identity={}).load()
            self.assertEqual(len(seen), 1)
            seen.close()
            journal.close()

    def test_identity_header_is_not_counted_as_a_sample(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "j.jsonl"
            journal = SampleJournal(path, identity={"run": "a"}).load()
            journal.append({"sample_id": "1"})
            journal.close()
            lines = [l for l in path.read_text().splitlines() if l.strip()]
            self.assertEqual(len(lines), 2)  # header + one sample
            self.assertEqual(SampleJournal(path, identity={"run": "a"}).load().__len__(), 1)


if __name__ == "__main__":
    unittest.main()
