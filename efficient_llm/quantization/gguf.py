"""Offline GGUF container inspection: record quantization facts, never convert.

This module is a *reader*, not a quantizer.  It parses the GGUF header and
metadata and can optionally count types in the v2/v3 tensor descriptor table.
It never writes a GGUF, decodes tensor data, connects to a server or downloads.

Deliberate honesty rules:

* The file-type label is read from ``general.file_type``, a *declaration made by
  whoever produced the file*.  It is not proof that every tensor uses that
  scheme. Optional per-tensor type counts come from descriptors, not decoded
  tensor data. ``GGUFInfo.verified_by_container`` is always ``False``. A
  declared architecture also does not prove runtime support.
* The metadata budget limits retention, not traversal. Oversized arrays are
  summarized; chat templates are fingerprinted without exposing their text.
* Reads and skips within the parsed sections are bounds-checked. This is not
  full validation of the tensor payload.

The pure-stdlib import contract matters: ``efficient_llm.quantization`` must
import under ``/usr/bin/python3`` with no numpy/torch installed.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import mmap
from pathlib import Path
import struct
from typing import Iterator, Optional

GGUF_MAGIC = b"GGUF"

#: GGUF format versions this reader understands. v1 used 32-bit lengths and
#: uint32 enums; v2/v3 use 64-bit lengths and uint32 enums.  Later versions are
#: *not* silently accepted: a reader that guesses the layout would misparse.
SUPPORTED_VERSIONS = (1, 2, 3)

#: Sanity ceilings so a corrupt header cannot trigger a huge allocation.
MAX_STRING_BYTES = 64 * 1024 * 1024          # single string value/name
MAX_ARRAY_LENGTH = 10_000_000                # declared array element count
MAX_STRING_ELEMENTS = 4096                 # string-array materialization
MAX_ARRAY_BYTES = 1 << 20                  # materialized payload per array
MAX_TENSOR_COUNT = 10_000_000
MAX_TENSOR_DIMENSIONS = 4
MAX_KV_COUNT = 1_000_000
DEFAULT_ALIGNMENT = 32
CHAT_TEMPLATE_KEY = "tokenizer.chat_template"
#: Cap on retained metadata keys plus materialized array elements.
DEFAULT_MAX_METADATA_ENTRIES = 100_000

# GGUFMetadataValueType (stable across v1..v3)
GGUF_METADATA_VALUE_TYPE = {
    0: "uint8", 1: "int8", 2: "uint16", 3: "int16",
    4: "uint32", 5: "int32", 6: "float32", 7: "bool",
    8: "string", 9: "array", 10: "uint64", 11: "int64", 12: "float64",
}

# ggml_type -> (name, bits per element, elements per block).  Used ONLY to look
# up ``general.file_type`` and per-tensor ``tensor_type`` labels.  Presence of a
# name here does not mean this project implements or can produce that scheme.
GGML_TYPE_TABLE = {
    0: ("F32", 32.0, 1), 1: ("F16", 16.0, 1), 2: ("Q4_0", 4.5, 32),
    3: ("Q4_1", 5.0, 32), 6: ("Q5_0", 5.5, 32), 7: ("Q5_1", 6.0, 32),
    8: ("Q8_0", 8.5, 32), 9: ("Q8_1", 9.0, 32), 10: ("Q2_K", 2.625, 256),
    11: ("Q3_K", 3.4375, 256), 12: ("Q4_K", 4.5, 256), 13: ("Q5_K", 5.5, 256),
    14: ("Q6_K", 6.5625, 256), 15: ("Q8_K", 8.0, 256), 16: ("IQ2_XXS", 2.0625, 256),
    17: ("IQ2_XS", 2.3125, 256), 18: ("IQ3_XXS", 3.0625, 256), 19: ("IQ1_S", 1.5625, 256),
    20: ("IQ4_NL", 4.5, 32), 21: ("IQ3_S", 3.4375, 256), 22: ("IQ2_S", 2.5, 256),
    23: ("IQ4_XS", 4.25, 256), 24: ("I8", 8.0, 1), 25: ("I16", 16.0, 1),
    26: ("I32", 32.0, 1), 27: ("I64", 64.0, 1), 28: ("F64", 64.0, 1),
    29: ("IQ1_M", 1.75, 256), 30: ("BF16", 16.0, 1),
    34: ("TQ1_0", 1.6875, 256), 35: ("TQ2_0", 2.0625, 256),
    39: ("MXFP4", 4.25, 32),
}

# general.file_type enum -> commonly used label. LLAMA_FTYPE_ALL_F32 = 0 and
# most of this enum is historically llama.cpp-specific; labels follow that
# public enum. Unknown ids stay None rather than being guessed.
GGUF_FILE_TYPE_TABLE = {
    0: "ALL_F32", 1: "MOSTLY_F16", 2: "MOSTLY_Q4_0", 3: "MOSTLY_Q4_1",
    4: "MOSTLY_Q4_1_SOME_F16", 7: "MOSTLY_Q8_0", 8: "MOSTLY_Q5_0",
    9: "MOSTLY_Q5_1", 10: "MOSTLY_Q2_K", 11: "MOSTLY_Q3_K_S",
    12: "MOSTLY_Q3_K_M", 13: "MOSTLY_Q3_K_L", 14: "MOSTLY_Q4_K_S",
    15: "MOSTLY_Q4_K_M", 16: "MOSTLY_Q5_K_S", 17: "MOSTLY_Q5_K_M",
    18: "MOSTLY_Q6_K", 19: "MOSTLY_IQ2_XXS", 20: "MOSTLY_IQ2_XS",
    21: "MOSTLY_Q2_K_S", 22: "MOSTLY_IQ3_XS", 23: "MOSTLY_IQ3_XXS",
    24: "MOSTLY_IQ1_S", 25: "MOSTLY_IQ4_NL", 26: "MOSTLY_IQ3_S",
    27: "MOSTLY_IQ3_M", 28: "MOSTLY_IQ2_S", 29: "MOSTLY_IQ2_M",
    30: "MOSTLY_IQ4_XS", 31: "MOSTLY_IQ1_M", 32: "MOSTLY_BF16",
    36: "MOSTLY_TQ1_0", 37: "MOSTLY_TQ2_0", 38: "MOSTLY_MXFP4_MOE",
}

#: Keys this reader reports explicitly; everything else is kept by name in
#: ``metadata`` (small/scalar entries only) for operator inspection.
ANNOTATION_KEYS = ("general.name", "general.architecture", "general.file_type")

_SCALAR_FORMATS = {
    "uint8": "<B", "int8": "<b", "uint16": "<H", "int16": "<h",
    "uint32": "<I", "int32": "<i", "float32": "<f", "bool": "<?",
    "uint64": "<Q", "int64": "<q", "float64": "<d",
}
_SCALAR_WIDTH = {name: struct.calcsize(fmt) for name, fmt in _SCALAR_FORMATS.items()}


class GGUFError(ValueError):
    """The container is not a readable GGUF, or it violates declared bounds."""


@dataclass(frozen=True)
class GGUFInfo:
    """Facts read from a GGUF container. Absent/unreadable => ``None``."""

    path: str
    file_bytes: int
    sha256: Optional[str]
    magic: str
    version: Optional[int]
    tensor_count: Optional[int]
    metadata_kv_count: Optional[int]
    architecture: Optional[str]
    name: Optional[str]
    file_type_id: Optional[int]
    file_type_label: Optional[str]
    metadata: dict
    parse_seconds: Optional[float]
    truncated_or_invalid: bool = False
    error: Optional[str] = None
    chat_template_sha256: Optional[str] = None
    tensor_type_counts: Optional[dict[str, int]] = None

    @property
    def ok(self) -> bool:
        return not self.truncated_or_invalid and self.error is None

    @property
    def verified_by_container(self) -> bool:
        """Always False: labels are declarations, not verified per-tensor facts."""
        return False

    def as_dict(self) -> dict:
        return {
            "path": self.path,
            "file_bytes": self.file_bytes,
            "sha256": self.sha256,
            "magic": self.magic,
            "version": self.version,
            "tensor_count": self.tensor_count,
            "metadata_kv_count": self.metadata_kv_count,
            "architecture": self.architecture,
            "name": self.name,
            "file_type_id": self.file_type_id,
            "file_type_label": self.file_type_label,
            "metadata": dict(self.metadata),
            "chat_template_sha256": self.chat_template_sha256,
            "tensor_type_counts": (dict(self.tensor_type_counts)
                                   if self.tensor_type_counts is not None else None),
            "parse_seconds": self.parse_seconds,
            "truncated_or_invalid": self.truncated_or_invalid,
            "error": self.error,
            "verified_by_container": self.verified_by_container,
            "verification_note": (
                "Architecture and quantization labels and any tensor counts by type "
                "come from container declarations. Tensor data was not decoded or "
                "verified, and no inference was run."
            ),
        }


class _Reader:
    """Bounds-checked little-endian cursor over a buffer."""

    def __init__(self, buf: bytes, size: int):
        self.buf = buf
        self.size = size
        self.pos = 0

    def remaining(self) -> int:
        return self.size - self.pos

    def _need(self, count: int) -> None:
        if count < 0 or count > self.remaining():
            raise GGUFError(
                f"truncated GGUF: need {count} more bytes at offset {self.pos}, "
                f"only {self.remaining()} available"
            )

    def read(self, count: int) -> bytes:
        self._need(count)
        chunk = self.buf[self.pos:self.pos + count]
        self.pos += count
        return bytes(chunk)

    def scalar(self, type_name: str):
        fmt = _SCALAR_FORMATS[type_name]
        width = _SCALAR_WIDTH[type_name]
        self._need(width)
        (value,) = struct.unpack_from(fmt, self.buf, self.pos)
        self.pos += width
        return value

    def length(self) -> int:
        """Length prefix: uint32 in GGUF v1 (uint64 for the header counts of v2+)."""
        return int(self.scalar("uint32" if self.version == 1 else "uint64"))

    def skip(self, count: int) -> None:
        self._need(count)
        self.pos += count

    def string_length(self) -> int:
        length = self.length()
        if length > MAX_STRING_BYTES:
            raise GGUFError(f"declared string length {length} exceeds {MAX_STRING_BYTES}")
        return length

    def string(self) -> str:
        return self.read(self.string_length()).decode("utf-8", errors="replace")

    def string_fingerprint(self) -> dict:
        length = self.string_length()
        start = self.pos
        self.skip(length)
        # Hash the stored UTF-8 bytes, without decoding or normalizing them.
        with memoryview(self.buf)[start:self.pos] as raw:
            digest = hashlib.sha256(raw).hexdigest()
        return {"utf8_bytes": length, "sha256": digest}


def _skip_or_parse_array(reader: _Reader, budget: dict, key: str, *, retain: bool = True):
    """Retain small arrays; advance past large ones without exhausting the budget."""
    # GGUF stores [element_type:uint32][length:uint64] for v2/v3.
    type_id = reader.scalar("uint32")
    length = reader.length()
    if length > MAX_ARRAY_LENGTH:
        raise GGUFError(f"array {key!r} declares {length} elements > {MAX_ARRAY_LENGTH}")
    element_type = GGUF_METADATA_VALUE_TYPE.get(type_id)
    if element_type is None:
        raise GGUFError(f"array {key!r} has unknown element type id {type_id}")
    if element_type == "array":
        raise GGUFError(f"array {key!r} is nested arrays; unsupported")

    materialize = retain and length <= budget["remaining"]
    values = None
    if element_type == "string":
        values = [] if materialize and length <= MAX_STRING_ELEMENTS else None
        byte_count = 0
        for _ in range(length):
            size = reader.string_length()
            byte_count += size
            if values is not None and byte_count <= MAX_ARRAY_BYTES:
                values.append(reader.read(size).decode("utf-8", errors="replace"))
            else:
                values = None
                reader.skip(size)
    else:
        byte_count = length * _SCALAR_WIDTH[element_type]
        if materialize and byte_count <= MAX_ARRAY_BYTES:
            values = [reader.scalar(element_type) for _ in range(length)]
        else:
            reader.skip(byte_count)

    if values is not None:
        budget["remaining"] -= length
        return values
    if retain:
        return {"__array_element_type__": element_type, "length": length,
                "elements": "not parsed: exceeds metadata materialization limits"}
    return None


def _parse_metadata(reader: _Reader, kv_count: int, max_entries: int) -> tuple[dict, Optional[int]]:
    metadata: dict = {}
    budget = {"remaining": max_entries}
    alignment = DEFAULT_ALIGNMENT
    for index in range(kv_count):
        retain = budget["remaining"] > 0
        if retain:
            budget["remaining"] -= 1  # Reserve the key before any array elements.
        else:
            metadata["__truncated_by_budget__"] = True
        key = reader.string()
        type_id = reader.scalar("uint32")
        type_name = GGUF_METADATA_VALUE_TYPE.get(type_id)
        if type_name is None:
            raise GGUFError(f"metadata {key!r} (entry {index}) has unknown type id {type_id}")
        # The tensor table uses this alignment even if it is not retained in metadata.
        if key == "general.alignment":
            alignment = None
            if type_name == "uint32":
                alignment = reader.scalar(type_name)
                if retain:
                    metadata[key] = alignment
                continue
        if type_name == "array":
            value = _skip_or_parse_array(reader, budget, key, retain=retain)
        elif type_name == "string":
            if not retain:
                reader.skip(reader.string_length())
                continue
            if key == CHAT_TEMPLATE_KEY or key.startswith(CHAT_TEMPLATE_KEY + "."):
                value = reader.string_fingerprint()
            else:
                value = reader.string()
        elif retain:
            value = reader.scalar(type_name)
        else:
            reader.skip(_SCALAR_WIDTH[type_name])
            continue
        if retain:
            metadata[key] = value
    return metadata, alignment


def _count_tensor_types(reader: _Reader, count: int, alignment: Optional[int]) -> dict[str, int]:
    """Count v2/v3 tensor descriptors and bounds-check their payload start offsets."""
    if alignment is None or alignment <= 0 or alignment % 8:
        raise GGUFError("general.alignment must be a positive uint32 multiple of 8")
    counts: dict[str, int] = {}
    max_offset = -1
    for index in range(count):
        reader.skip(reader.string_length())  # No need to retain names.
        dimensions = reader.scalar("uint32")
        if not 1 <= dimensions <= MAX_TENSOR_DIMENSIONS:
            raise GGUFError(f"tensor {index} has invalid dimension count {dimensions}")
        for _ in range(dimensions):
            if reader.scalar("uint64") == 0:
                raise GGUFError(f"tensor {index} has a zero-sized dimension")
        type_id = reader.scalar("uint32")
        offset = reader.scalar("uint64")
        if offset % alignment:
            raise GGUFError(f"tensor {index} has an unaligned data offset {offset}")
        max_offset = max(max_offset, offset)
        ggml_type = GGML_TYPE_TABLE.get(type_id)
        label = ggml_type[0] if ggml_type is not None else f"UNKNOWN_{type_id}"
        counts[label] = counts.get(label, 0) + 1
    data_start = (reader.pos + alignment - 1) // alignment * alignment
    if count and data_start + max_offset >= reader.size:
        raise GGUFError("tensor data offset is outside the GGUF buffer")
    return counts


def parse_gguf_buffer(buf, size: Optional[int] = None, max_metadata_entries: int = DEFAULT_MAX_METADATA_ENTRIES,
                      with_sha256: bool = False, *, with_tensor_types: bool = False) -> GGUFInfo:
    """Parse a GGUF header and metadata (and optionally v2/v3 tensor descriptors).

    ``max_metadata_entries`` caps retained keys and array elements. Oversized
    arrays get summaries, and later metadata is still traversed. Fingerprints
    cover the stored template bytes, independent of the whole-file SHA-256.
    ``with_tensor_types`` counts descriptors by GGML label (``UNKNOWN_<id>``
    for unmapped ids); it does not decode or verify tensor payloads.
    """
    if isinstance(max_metadata_entries, bool) or not isinstance(max_metadata_entries, int) \
            or max_metadata_entries < 1:
        raise ValueError("max_metadata_entries must be a positive integer")
    total = len(buf) if size is None else int(size)
    if total < len(GGUF_MAGIC) + 4 + 8 + 8:
        raise GGUFError(f"file too small to be GGUF ({total} bytes)")
    if total > len(buf):
        raise GGUFError(f"declared buffer size {total} exceeds available {len(buf)} bytes")
    reader = _Reader(buf, total)
    reader.version = None
    magic = reader.read(4)
    if magic != GGUF_MAGIC:
        raise GGUFError(f"bad GGUF magic {magic!r}; expected b'GGUF'")
    version = reader.scalar("uint32")
    reader.version = version
    if version not in SUPPORTED_VERSIONS:
        raise GGUFError(
            f"unsupported GGUF version {version}; this reader supports {SUPPORTED_VERSIONS} "
            "and will not guess an unknown layout"
        )
    if version == 1:
        # GGUF v1 stores the two counts as uint32; v2+ as uint64.
        tensor_count = reader.scalar("uint32")
        kv_count = reader.scalar("uint32")
    else:
        tensor_count = reader.scalar("uint64")
        kv_count = reader.scalar("uint64")
    tensor_count, kv_count = int(tensor_count), int(kv_count)
    if tensor_count > MAX_TENSOR_COUNT:
        raise GGUFError(f"declared tensor_count {tensor_count} exceeds {MAX_TENSOR_COUNT}")
    if kv_count > MAX_KV_COUNT:
        raise GGUFError(f"declared metadata_kv_count {kv_count} exceeds {MAX_KV_COUNT}")
    metadata, alignment = _parse_metadata(reader, kv_count, max_metadata_entries)
    tensor_types = None
    if with_tensor_types:
        if version == 1:
            raise GGUFError("tensor descriptor inspection requires GGUF v2 or v3")
        tensor_types = _count_tensor_types(reader, tensor_count, alignment)

    digest = None
    if with_sha256:
        with memoryview(buf)[:total] as raw:
            digest = hashlib.sha256(raw).hexdigest()
    template = metadata.get(CHAT_TEMPLATE_KEY)
    template_sha256 = template.get("sha256") if isinstance(template, dict) else None
    architecture = metadata.get("general.architecture")
    architecture = architecture if isinstance(architecture, str) else None
    name = metadata.get("general.name")
    name = name if isinstance(name, str) else None
    raw_file_type = metadata.get("general.file_type")
    file_type_id = raw_file_type if isinstance(raw_file_type, int) and not isinstance(raw_file_type, bool) else None
    file_type_label = GGUF_FILE_TYPE_TABLE.get(file_type_id) if file_type_id is not None else None
    return GGUFInfo(
        path="<buffer>", file_bytes=total, sha256=digest, magic=magic.decode("ascii", "replace"),
        version=version, tensor_count=int(tensor_count), metadata_kv_count=int(kv_count),
        architecture=architecture, name=name, file_type_id=file_type_id,
        file_type_label=file_type_label, metadata=metadata, parse_seconds=None,
        chat_template_sha256=template_sha256, tensor_type_counts=tensor_types,
    )


def inspect_gguf(path, with_sha256: bool = True,
                 max_metadata_entries: int = DEFAULT_MAX_METADATA_ENTRIES, *,
                 with_tensor_types: bool = False) -> GGUFInfo:
    """Inspect an existing local ``.gguf`` file. Read-only; opens no socket.

    See :func:`parse_gguf_buffer` for the optional tensor descriptor summary.
    A missing file or a malformed container raises :class:`GGUFError`: callers
    must not receive a plausible-looking placeholder record.  Use
    :func:`try_inspect_gguf` when a recorded-failure record is wanted instead.
    """
    import time

    target = Path(path)
    if not target.is_file():
        raise GGUFError(f"GGUF file not found: {target}")
    if target.suffix.lower() != ".gguf":
        raise GGUFError(f"not a .gguf path: {target}")
    started = time.perf_counter()
    with target.open("rb") as handle:
        size = target.stat().st_size
        if size < 24:
            raise GGUFError(f"file too small to be GGUF ({size} bytes)")
        with mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as mapped:
            info = parse_gguf_buffer(mapped, size, max_metadata_entries, with_sha256,
                                     with_tensor_types=with_tensor_types)
    elapsed = round(time.perf_counter() - started, 6)
    return GGUFInfo(**{**info.__dict__, "path": str(target), "parse_seconds": elapsed})


def try_inspect_gguf(path, **kwargs) -> GGUFInfo:
    """Like :func:`inspect_gguf` but returns an explicit failure record.

    The failure record has ``ok=False``, every fact field ``None`` and the
    reason in ``error`` — it never substitutes a default quantization label.
    """
    import time

    target = Path(path)
    started = time.perf_counter()
    try:
        return inspect_gguf(target, **kwargs)
    except (GGUFError, OSError) as exc:
        try:
            size = target.stat().st_size if target.exists() else 0
        except OSError:
            size = 0
        return GGUFInfo(
            path=str(target), file_bytes=size, sha256=None, magic="", version=None,
            tensor_count=None, metadata_kv_count=None, architecture=None, name=None,
            file_type_id=None, file_type_label=None, metadata={},
            parse_seconds=round(time.perf_counter() - started, 6),
            truncated_or_invalid=True, error=f"{type(exc).__name__}: {exc}",
        )


def iter_quantization_facts(info: GGUFInfo) -> Iterator[tuple]:
    """Yield ``(key, value)`` fact pairs that may be recorded in an experiment log.

    Only facts actually present are yielded; a missing key yields nothing, so a
    downstream recorder writes ``null`` rather than a guess.
    """
    pairs = (
        ("gguf_file_bytes", info.file_bytes),
        ("gguf_sha256", info.sha256),
        ("gguf_version", info.version),
        ("gguf_tensor_count", info.tensor_count),
        ("gguf_architecture_declared", info.architecture),
        ("gguf_name_declared", info.name),
        ("gguf_file_type_id_declared", info.file_type_id),
        ("gguf_file_type_label_declared", info.file_type_label),
        ("gguf_chat_template_sha256", info.chat_template_sha256),
        ("gguf_tensor_type_counts", info.tensor_type_counts),
    )
    for key, value in pairs:
        if value is not None:
            yield key, value


# general.file_type enum -> ggml_type id of the dominant tensor type. Kept
# separate from the label table because names are presentation, not data.
FILE_TYPE_TO_GGML_TYPE = {
    0: 0, 1: 1, 2: 2, 3: 3, 4: 3, 7: 8, 8: 6, 9: 7, 10: 10, 11: 11, 12: 11,
    13: 11, 14: 12, 15: 12, 16: 13, 17: 13, 18: 14, 19: 16, 20: 17, 21: 10,
    22: 18, 23: 18, 24: 19, 25: 20, 26: 21, 27: 21, 28: 22, 29: 22, 30: 23,
    31: 29, 32: 30, 36: 34, 37: 35, 38: 39,
}


def describe_file_type(file_type_id: Optional[int]) -> Optional[dict]:
    """Map ``general.file_type`` to the ggml type usually associated with it.

    Returns ``None`` for unknown ids.  ``bits_per_weight`` is the *nominal*
    ggml block bit-width (e.g. Q4_K -> 4.5), which is not the on-disk bytes per
    weight once scales/mins/K-quant super-blocks are counted; never present it
    as a measured compression ratio.
    """
    if file_type_id is None:
        return None
    label = GGUF_FILE_TYPE_TABLE.get(file_type_id)
    ggml_type_id = FILE_TYPE_TO_GGML_TYPE.get(file_type_id)
    if ggml_type_id is None:
        return {"file_type_id": file_type_id, "label": label, "ggml_type": None,
                "ggml_type_id": None, "nominal_bits_per_element": None,
                "elements_per_block": None}
    ggml_name, bits, block = GGML_TYPE_TABLE[ggml_type_id]
    return {"file_type_id": file_type_id, "label": label, "ggml_type": ggml_name,
            "ggml_type_id": ggml_type_id, "nominal_bits_per_element": bits,
            "elements_per_block": block}


__all__ = [
    "GGUFError", "GGUFInfo", "GGUF_MAGIC", "SUPPORTED_VERSIONS", "GGML_TYPE_TABLE",
    "GGUF_FILE_TYPE_TABLE", "FILE_TYPE_TO_GGML_TYPE", "GGUF_METADATA_VALUE_TYPE", "inspect_gguf",
    "try_inspect_gguf", "parse_gguf_buffer", "iter_quantization_facts",
    "describe_file_type",
]
