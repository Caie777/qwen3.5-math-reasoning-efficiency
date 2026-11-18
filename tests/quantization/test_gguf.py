"""Exercise bounded GGUF metadata traversal and opt-in tensor descriptors."""
import hashlib
import json
import struct
import unittest

from efficient_llm.quantization.gguf import GGUFError, iter_quantization_facts, parse_gguf_buffer


def gguf_string(text):
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def kv(key, type_id, payload):
    return gguf_string(key) + struct.pack("<I", type_id) + payload


def text_kv(key, value):
    return kv(key, 8, gguf_string(value))


def tensor(name, shape, type_id, offset):
    return (gguf_string(name) + struct.pack("<I", len(shape))
            + b"".join(struct.pack("<Q", length) for length in shape)
            + struct.pack("<IQ", type_id, offset))


def gguf_fixture(entries, descriptors=(), *, payload=b"", alignment=32,
                 tensor_count=None, version=3):
    if tensor_count is None:
        tensor_count = len(descriptors)
    blob = (struct.pack("<4sIQQ", b"GGUF", version, tensor_count, len(entries))
            + b"".join(entries) + b"".join(descriptors))
    return blob + b"\x00" * (-len(blob) % alignment) + payload if payload else blob


class MetadataTraversalTest(unittest.TestCase):
    def test_large_arrays_do_not_hide_later_keys_or_template_fingerprints(self):
        template = "{{ message }}\r\n回答：π"
        named = "Named template: keep me private"
        vocab_size = 4100
        numeric_size = 140_000
        blob = gguf_fixture([
            kv("tokenizer.ggml.tokens", 9,
               struct.pack("<IQ", 8, vocab_size) + gguf_string("a") * vocab_size),
            kv("large.numeric", 9, struct.pack("<IQ", 10, numeric_size) + b"\0" * (8 * numeric_size)),
            text_kv("tokenizer.chat_template", template),
            text_kv("tokenizer.chat_template.alternative", named),
            text_kv("general.architecture", "qwen35"),
        ])
        info = parse_gguf_buffer(blob)
        self.assertEqual(info.metadata["tokenizer.ggml.tokens"]["length"], vocab_size)
        self.assertEqual(info.metadata["large.numeric"]["length"], numeric_size)
        self.assertNotIn("__truncated_by_budget__", info.metadata)
        self.assertEqual(info.architecture, "qwen35")
        raw = template.encode("utf-8")
        expected = hashlib.sha256(raw).hexdigest()
        self.assertIsNone(info.sha256)
        self.assertEqual(info.chat_template_sha256, expected)
        self.assertEqual(info.metadata["tokenizer.chat_template"],
                         {"utf8_bytes": len(raw), "sha256": expected})
        self.assertEqual(info.metadata["tokenizer.chat_template.alternative"]["sha256"],
                         hashlib.sha256(named.encode()).hexdigest())
        serialized = json.dumps(info.as_dict(), ensure_ascii=False)
        self.assertNotIn("{{ message }}", serialized)
        self.assertNotIn(named, serialized)
        self.assertEqual(dict(iter_quantization_facts(info))["gguf_chat_template_sha256"], expected)

    def test_skipped_lengths_are_still_bounds_checked_after_budget_exhaustion(self):
        for type_id, truncated_value in (
            (8, struct.pack("<Q", 5) + b"a"),
            (9, struct.pack("<IQ", 8, 1) + struct.pack("<Q", 5) + b"a"),
            (9, struct.pack("<IQ", 4, 2) + struct.pack("<I", 1)),
        ):
            with self.subTest(type_id=type_id, truncated_value=truncated_value):
                blob = gguf_fixture([text_kv("first", "retained"), kv("truncated", type_id, truncated_value)])
                with self.assertRaisesRegex(GGUFError, "truncated GGUF"):
                    parse_gguf_buffer(blob, max_metadata_entries=1)


class TensorDescriptorTest(unittest.TestCase):
    def test_descriptor_summary_reads_past_omitted_metadata_and_hashes_whole_file(self):
        entries = [text_kv("general.architecture", "qwen35"), kv("general.alignment", 4, struct.pack("<I", 64))]
        descriptors = (tensor("norm", (1,), 0, 0), tensor("weight.a", (256, 1), 12, 64),
                       tensor("weight.b", (256, 1), 12, 256), tensor("unknown", (1,), 600, 448))
        payload = b"\xa5" * 452
        expected = {"F32": 1, "Q4_K": 2, "UNKNOWN_600": 1}
        for version in (2, 3):
            with self.subTest(version=version):
                blob = gguf_fixture(entries, descriptors, payload=payload, alignment=64, version=version)
                self.assertIsNone(parse_gguf_buffer(blob).tensor_type_counts)
                info = parse_gguf_buffer(blob, max_metadata_entries=1, with_sha256=True, with_tensor_types=True)
                self.assertEqual(info.metadata, {"general.architecture": "qwen35", "__truncated_by_budget__": True})
                self.assertEqual(info.tensor_type_counts, expected)
                self.assertEqual(info.as_dict()["tensor_type_counts"], expected)
                self.assertEqual(dict(iter_quantization_facts(info))["gguf_tensor_type_counts"], expected)
                self.assertEqual(sum(expected.values()), info.tensor_count)
                self.assertEqual(info.sha256, hashlib.sha256(blob).hexdigest())
                self.assertFalse(info.verified_by_container)

    def test_metadata_only_mode_does_not_require_descriptors(self):
        blob = gguf_fixture([], tensor_count=1)
        self.assertEqual(parse_gguf_buffer(blob).tensor_count, 1)
        with self.assertRaisesRegex(GGUFError, "truncated GGUF"):
            parse_gguf_buffer(blob, with_tensor_types=True)

    def test_rejects_invalid_dimensions_or_payload_offsets(self):
        for shape, offset, error in (
            ((), 0, "invalid dimension count"),
            ((1, 1, 1, 1, 1), 0, "invalid dimension count"),
            ((1, 0), 0, "zero-sized dimension"),
            ((1,), 1, "unaligned data offset"),
            ((1,), 32, "outside the GGUF buffer"),
        ):
            with self.subTest(shape=shape, offset=offset):
                blob = gguf_fixture([], [tensor("test", shape, 0, offset)], payload=b"\0" * 4)
                with self.assertRaisesRegex(GGUFError, error):
                    parse_gguf_buffer(blob, with_tensor_types=True)

    def test_invalid_size_cannot_extend_bounds_past_real_buffer(self):
        blob = gguf_fixture([])
        with self.assertRaisesRegex(GGUFError, "exceeds available"):
            parse_gguf_buffer(blob, size=len(blob) + 1, with_tensor_types=True)


if __name__ == "__main__":
    unittest.main()
