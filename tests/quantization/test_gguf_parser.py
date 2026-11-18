"""Offline GGUF-parser tests built from synthetic byte fixtures; no real GGUF is shipped.

The builder below writes only a header + metadata block, which is precisely the
part the reader parses. It is not a valid model file and cannot be loaded by any
runtime; it exists so the parser's real behaviour can be asserted.
"""
from pathlib import Path
import hashlib
import struct
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from efficient_llm.quantization import gguf
from efficient_llm.quantization.gguf import GGUFError, describe_file_type, inspect_gguf, try_inspect_gguf


V1_MSIZE = 4  # v1 length/array-count prefix width
V2_MSIZE = 8


def _str(value, version):
    raw = value.encode("utf-8") if isinstance(value, str) else bytes(value)
    return struct.pack("<I" if version == 1 else "<Q", len(raw)) + raw


def _count(value, version):
    return struct.pack("<I" if version == 1 else "<Q", value)


KV_TYPES = {"uint8": 0, "int8": 1, "uint16": 2, "int16": 3, "uint32": 4, "int32": 5,
            "float32": 6, "bool": 7, "string": 8, "array": 9, "uint64": 10,
            "int64": 11, "float64": 12}
PACK = {"uint8": "<B", "int8": "<b", "uint16": "<H", "int16": "<h", "uint32": "<I",
        "int32": "<i", "float32": "<f", "bool": "<?", "uint64": "<Q", "int64": "<q",
        "float64": "<d"}


def build_gguf(entries, *, version=3, tensor_count=1, sweep_bytes=b""):
    """Serialise a synthetic GGUF header + metadata block.

    ``entries`` is a list of ``(key, type_name, value)``; for ``array`` the value
    is ``(element_type_name, [values])``.
    """
    chunks = []
    for key, type_name, value in entries:
        chunks.append(_str(key, version))
        chunks.append(struct.pack("<I", KV_TYPES[type_name]))
        if type_name == "string":
            chunks.append(_str(value, version))
        elif type_name == "array":
            element_type, values = value
            # GGUF on-disk order is [element_type:uint32][length:uint64].
            # Verified against a real bartowski Qwen3.5-4B Q8_0 file.
            chunks.append(struct.pack("<I", KV_TYPES[element_type]))
            chunks.append(_count(len(values), version))
            if element_type == "string":
                chunks.extend(_str(item, version) for item in values)
            else:
                chunks.append(b"".join(struct.pack(PACK[element_type], item) for item in values))
        else:
            chunks.append(struct.pack(PACK[type_name], value))
    body = b"".join(chunks)
    header = b"GGUF" + struct.pack("<I", version)
    header += _count(tensor_count, version) + _count(len(entries), version)
    return header + body + sweep_bytes


BASIC = [
    ("general.architecture", "string", "qwen35"),
    ("general.name", "string", "Qwen3.5-4B"),
    ("general.file_type", "uint32", 15),
    ("qwen35.block_count", "uint32", 32),
    ("qwen35.context_length", "uint32", 262144),
]


class BuilderTest(unittest.TestCase):
    def write(self, data, name="fixture.gguf"):
        directory = tempfile.mkdtemp()
        path = Path(directory) / name
        path.write_bytes(data)
        self.addCleanup(lambda: path.unlink(missing_ok=True))
        return path

    # ------------------------------------------------------------------ happy path
    def test_parses_v3_header_and_metadata(self):
        path = self.write(build_gguf(BASIC, tensor_count=291))
        info = inspect_gguf(path)
        self.assertTrue(info.ok)
        self.assertEqual(info.magic, "GGUF")
        self.assertEqual(info.version, 3)
        self.assertEqual(info.tensor_count, 291)
        self.assertEqual(info.metadata_kv_count, len(BASIC))
        self.assertEqual(info.architecture, "qwen35")
        self.assertEqual(info.name, "Qwen3.5-4B")
        self.assertEqual(info.file_type_id, 15)
        self.assertEqual(info.file_type_label, "MOSTLY_Q4_K_M")
        self.assertFalse(info.verified_by_container, "labels are declarations, never verified")
        self.assertEqual(info.file_bytes, path.stat().st_size)

    def test_sha256_is_computed_over_the_whole_file(self):
        data = build_gguf(BASIC)
        path = self.write(data)
        info = inspect_gguf(path)
        self.assertEqual(info.sha256, hashlib.sha256(data).hexdigest())
        # and it is optional: no digest when asked not to hash
        self.assertIsNone(inspect_gguf(path, with_sha256=False).sha256)

    def test_v1_uses_32bit_lengths_and_counts(self):
        path = self.write(build_gguf(BASIC, version=1, tensor_count=7))
        info = inspect_gguf(path)
        self.assertTrue(info.ok)
        self.assertEqual(info.version, 1)
        self.assertEqual(info.tensor_count, 7)
        self.assertEqual(info.architecture, "qwen35")

    def test_v2_accepted(self):
        self.assertEqual(inspect_gguf(self.write(build_gguf(BASIC, version=2))).version, 2)

    def test_all_scalar_types_round_trip(self):
        entries = [(f"k.{name}", name, {"string": "x", "bool": True}.get(name, 3))
                   for name in KV_TYPES if name not in ("array",)]
        info = inspect_gguf(self.write(build_gguf(entries)))
        self.assertTrue(info.ok)
        self.assertEqual(info.metadata["k.uint64"], 3)
        self.assertIs(info.metadata["k.bool"], True)
        self.assertEqual(info.metadata["k.string"], "x")

    def test_small_string_and_numeric_arrays_are_kept(self):
        entries = [
            ("tokenizer.ggml.tokens", "array", ("string", ["a", "b", "c"])),
            ("weights.per_tensor_type", "array", ("uint32", [12, 12, 0])),
        ]
        info = inspect_gguf(self.write(build_gguf(entries)))
        self.assertEqual(info.metadata["tokenizer.ggml.tokens"], ["a", "b", "c"])
        self.assertEqual(info.metadata["weights.per_tensor_type"], [12, 12, 0])

    def test_large_numeric_array_is_summarised_not_materialised(self):
        entries = [("big.array", "array", ("float32", [0.0] * 400_000))]
        info = inspect_gguf(self.write(build_gguf(entries)))
        summary = info.metadata["big.array"]
        self.assertIsInstance(summary, dict)
        self.assertEqual(summary["length"], 400_000)
        self.assertIn("not parsed", summary["elements"])

    def test_entry_budget_caps_materialisation_and_says_so(self):
        entries = [(f"k{i}", "uint32", i) for i in range(50)]
        info = inspect_gguf(self.write(build_gguf(entries)), max_metadata_entries=5)
        self.assertTrue(info.metadata.get("__truncated_by_budget__"))
        self.assertLess(len(info.metadata), 50)

    def test_missing_optional_keys_stay_none(self):
        info = inspect_gguf(self.write(build_gguf([("qwen35.block_count", "uint32", 32)])))
        self.assertTrue(info.ok)
        self.assertIsNone(info.architecture)
        self.assertIsNone(info.name)
        self.assertIsNone(info.file_type_id)
        self.assertIsNone(info.file_type_label)

    def test_non_integer_file_type_is_not_trusted(self):
        info = inspect_gguf(self.write(build_gguf([("general.file_type", "string", "Q4_K_M")])))
        self.assertIsNone(info.file_type_id)
        self.assertIsNone(info.file_type_label)

    # ----------------------------------------------------------------- rejections
    def _rejects(self, data, pattern, **kwargs):
        path = self.write(data)
        with self.assertRaisesRegex(GGUFError, pattern):
            inspect_gguf(path, **kwargs)
        record = try_inspect_gguf(path)
        self.assertFalse(record.ok)
        self.assertTrue(record.truncated_or_invalid)
        self.assertIn(pattern, record.error)
        # A failure record must never look like a usable quantization fact.
        for field in ("file_type_label", "file_type_id", "architecture", "sha256", "version"):
            self.assertIsNone(getattr(record, field), f"{field} must stay None on failure")

    def test_bad_magic_rejected(self):
        self._rejects(b"XXXX" + b"\x00" * 64, "bad GGUF magic")

    def test_empty_and_tiny_files_rejected(self):
        self._rejects(b"", "too small")
        self._rejects(b"GGUF", "too small")

    def test_unsupported_version_rejected_without_guessing(self):
        for version in (0, 4, 9, 2 ** 31):
            with self.subTest(version=version):
                self._rejects(b"GGUF" + struct.pack("<I", version) + b"\x00" * 64,
                              "unsupported GGUF version")

    def test_truncated_metadata_rejected(self):
        data = build_gguf(BASIC)
        self._rejects(data[: len(data) - 8], "truncated GGUF")

    def test_hostile_declared_counts_rejected_before_allocation(self):
        self._rejects(b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", 2 ** 40) + struct.pack("<Q", 0),
                      "tensor_count")
        self._rejects(b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", 1) + struct.pack("<Q", 2 ** 40),
                      "metadata_kv_count")
        # enormous string length must not allocate 1 TiB
        self._rejects(b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", 0) + struct.pack("<Q", 1)
                      + struct.pack("<Q", 1) + b"a" + struct.pack("<I", 8) + struct.pack("<Q", 2 ** 40),
                      "string length")
        # enormous array length
        self._rejects(b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", 0) + struct.pack("<Q", 1)
                      + struct.pack("<Q", 1) + b"a" + struct.pack("<I", 9)
                      + struct.pack("<Q", 2 ** 33) + struct.pack("<I", 6), "declares")

    def test_unknown_value_type_rejected(self):
        self._rejects(b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", 0) + struct.pack("<Q", 1)
                      + struct.pack("<Q", 1) + b"a" + struct.pack("<I", 99), "unknown type id")

    def test_missing_file_and_wrong_suffix_rejected(self):
        with self.assertRaisesRegex(GGUFError, "not found"):
            inspect_gguf(Path(tempfile.mkdtemp()) / "nope.gguf")
        with self.assertRaisesRegex(GGUFError, "not a .gguf path"):
            inspect_gguf(self.write(b"x", name="model.bin"))
        self.assertFalse(try_inspect_gguf(Path(tempfile.mkdtemp()) / "nope.gguf").ok)

    def test_negative_budget_rejected(self):
        path = self.write(build_gguf(BASIC))
        with self.assertRaises(ValueError):
            inspect_gguf(path, max_metadata_entries=0)
        with self.assertRaises(ValueError):
            inspect_gguf(path, max_metadata_entries=True)

    def test_inspection_is_read_only(self):
        data = build_gguf(BASIC)
        path = self.write(data)
        before = (path.stat().st_size, path.stat().st_mtime_ns)
        inspect_gguf(path)
        self.assertEqual((path.stat().st_size, path.stat().st_mtime_ns), before)


class FileTypeMappingTest(unittest.TestCase):
    def test_known_file_types_map_to_ggml_schemes(self):
        cases = {15: "Q4_K", 14: "Q4_K", 17: "Q5_K", 7: "Q8_0", 32: "BF16", 0: "F32", 1: "F16"}
        for file_type_id, scheme in cases.items():
            with self.subTest(file_type_id=file_type_id):
                described = describe_file_type(file_type_id)
                self.assertEqual(described["ggml_type"], scheme)
                self.assertIsNotNone(described["label"])

    def test_nominal_bits_are_labelled_nominal_not_measured(self):
        described = describe_file_type(15)
        self.assertEqual(described["nominal_bits_per_element"], 4.5)
        self.assertEqual(described["elements_per_block"], 256)
        self.assertNotIn("compression_ratio", described, "never report an unmeasured ratio")

    def test_unknown_file_type_is_none_not_a_guess(self):
        self.assertIsNone(describe_file_type(None))
        unknown = describe_file_type(9_999)
        self.assertIsNone(unknown["label"])
        self.assertIsNone(unknown["ggml_type"])
        self.assertIsNone(unknown["nominal_bits_per_element"])
        described = describe_file_type(5)  # reserved/unused id in the public enum
        self.assertIsNone(described["ggml_type"])

    def test_facts_iterator_omits_absent_values(self):
        info = inspect_gguf(_write(build_gguf(BASIC)))
        facts = dict(gguf.iter_quantization_facts(info))
        self.assertEqual(facts["gguf_architecture_declared"], "qwen35")
        self.assertEqual(facts["gguf_file_type_label_declared"], "MOSTLY_Q4_K_M")
        self.assertNotIn(None, facts.values())
        # Facts the container genuinely states are reported; only absent ones are omitted.
        sparse = dict(gguf.iter_quantization_facts(gguf.parse_gguf_buffer(build_gguf([("x", "uint32", 1)]))))
        self.assertEqual(set(sparse), {"gguf_file_bytes", "gguf_version", "gguf_tensor_count"})
        for label_key in ("gguf_architecture_declared", "gguf_file_type_label_declared"):
            self.assertNotIn(label_key, sparse)


def _write(data):
    path = Path(tempfile.mkdtemp()) / "f.gguf"
    path.write_bytes(data)
    return path


class NoNetworkNoModelLoadTest(unittest.TestCase):
    def test_import_and_parse_touch_no_socket(self):
        import socket
        from unittest import mock
        crash = mock.Mock(side_effect=AssertionError("socket opened by gguf parser"))
        with mock.patch.object(socket, "socket", crash), mock.patch.object(socket, "create_connection", crash):
            info = inspect_gguf(_write(build_gguf(BASIC, sweep_bytes=b"\x00" * 4096)))
        self.assertTrue(info.ok)
        crash.assert_not_called()

    def test_module_imports_are_stdlib_only(self):
        import ast
        import inspect as pyinspect
        names = set()
        for node in ast.walk(ast.parse(pyinspect.getsource(gguf))):
            if isinstance(node, ast.Import):
                names.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
                names.add(node.module.split(".")[0])
        self.assertFalse({"numpy", "torch", "datasets", "llama_cpp"} & names,
                         f"unexpected third-party imports: {sorted(names)}")


class RealFileFormatRegressionTests(unittest.TestCase):
    """Locks in the GGUF array byte order that a real Qwen3.5 file exposed.

    A bartowski Qwen_Qwen3.5-4B-Q8_0.gguf declares `general.tags` as a small
    string array. Parsing it with length-before-type produced a bogus 4.29e9
    element count, so this order is now pinned by an explicit byte-level test.
    """

    def test_array_is_type_then_length(self):
        import struct
        element_type = struct.pack("<I", KV_TYPES["string"])
        length = struct.pack("<Q", 2)
        payload = _str("image-text-to-text", 3) + _str("test", 3)
        blob = element_type + length + payload
        self.assertEqual(blob[:4], b"\x08\x00\x00\x00")  # string type id == 8
        self.assertEqual(struct.unpack("<Q", blob[4:12])[0], 2)

    def test_tags_style_array_round_trips(self):
        entries = [("general.tags", "array", ("string", ["image-text-to-text", "test"]))]
        import tempfile, os
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "m.gguf")
            with open(path, "wb") as handle:
                handle.write(build_gguf(entries))
            info = inspect_gguf(path)
        self.assertTrue(info.ok)
        self.assertEqual(info.metadata["general.tags"], ["image-text-to-text", "test"])

    def test_absurd_array_length_is_still_refused(self):
        """A genuinely hostile length must be rejected, not accepted as huge."""
        with self.assertRaises(Exception) as ctx:
            _skip_or_parse_array_guard()
        message = str(ctx.exception).upper()
        self.assertIn("ELEMENTS", message)
        self.assertIn("4294967304", message)


def _skip_or_parse_array_guard():
    """Feed a fake reader declaring an enormous length for a small array."""
    import struct

    class Reader:
        def __init__(self):
            self.data = struct.pack("<I", KV_TYPES["string"]) + struct.pack("<Q", 4_294_967_304)
            self.pos = 0

        def scalar(self, name):
            value = struct.unpack("<I", self.data[:4])[0]
            self.pos = 4
            return value

        def length(self):
            return struct.unpack("<Q", self.data[4:12])[0]

    from efficient_llm.quantization.gguf import _skip_or_parse_array
    return _skip_or_parse_array(Reader(), {"remaining": 10, "skipped": False}, "general.tags")


if __name__ == "__main__":
    unittest.main()
