"""The checks for one model folder."""
import math
import os
import re
import struct
from typing import Any, Dict, List, Optional, Set

from .model import Report
from .reader import StopError, parse

INDEX_NAME = "model.safetensors.index.json"
SUFFIX = ".safetensors"
MAX_INDEX_BYTES = 100000000
MAX_HEADER_BYTES = 100000000
MAX_DIMS = 64
LIST_LIMIT = 5

# A plain file name in the folder: no directory part, no leading dot.
FILE_RE = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.+-]{0,199}")
NUMBERED_RE = re.compile(r".+-[0-9]{5}-of-[0-9]{5}\.safetensors", re.S)
NAME_RE = re.compile(r"[A-Za-z0-9_.:/+-]{1,300}")
DTYPE_RE = re.compile(r"[A-Z0-9_]{1,32}")

DTYPE_SIZES: Dict[str, int] = {
    "F64": 8,
    "F32": 4,
    "F16": 2,
    "BF16": 2,
    "I64": 8,
    "I32": 4,
    "I16": 2,
    "I8": 1,
    "U64": 8,
    "U32": 4,
    "U16": 2,
    "U8": 1,
    "BOOL": 1,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
}


def show_name(name: str) -> str:
    """A tensor name as printed: itself when it matches NAME_RE, else '?'."""
    return name if NAME_RE.fullmatch(name) else "?"


def show_dtype(dtype: str) -> str:
    return dtype if DTYPE_RE.fullmatch(dtype) else "?"


def is_count(value: Any) -> bool:
    return type(value) is int and value >= 0


def is_plain_shard_name(value: Any) -> bool:
    return isinstance(value, str) and FILE_RE.fullmatch(value) is not None and value.endswith(SUFFIX)


def describe(value: Any) -> str:
    """Name the JSON kind of a total_size that is not a whole number."""
    if isinstance(value, bool):
        return "true or false"
    if isinstance(value, int):
        return "the negative number %d" % value
    if isinstance(value, float):
        return "the float %r" % value
    if isinstance(value, str):
        return "a string"
    if value is None:
        return "null"
    if isinstance(value, list):
        return "an array"
    return "an object"


def valid_entry(entry: Any) -> bool:
    """A header entry with a string dtype, a shape and two ordered offsets."""
    if not isinstance(entry, dict):
        return False
    dtype = entry.get("dtype")
    shape = entry.get("shape")
    offsets = entry.get("data_offsets")
    if not isinstance(dtype, str):
        return False
    if not isinstance(shape, list) or len(shape) > MAX_DIMS or not all(is_count(d) for d in shape):
        return False
    if not isinstance(offsets, list) or len(offsets) != 2 or not all(is_count(o) for o in offsets):
        return False
    return offsets[0] <= offsets[1]


def first(names: List[str]) -> str:
    if not names:
        return "none"
    return ", ".join(show_name(name) for name in names[:LIST_LIMIT])


class FolderChecker:
    """Checks one folder and adds every finding to the report."""

    def __init__(self, report: Report, fs: Any, display: str, path: str) -> None:
        self.report = report
        self.fs = fs
        self.display = display
        self.path = path

    def add(self, item: str, check: str, severity: str, message: str) -> None:
        self.report.add(self.display, item, check, severity, message)

    def stop(self, item: str, check: str, message: str) -> None:
        self.report.counts["unreadable"] += 1
        self.add(item, check, "error", message)

    def run(self) -> None:
        counts = self.report.counts
        counts["folders"] += 1
        try:
            names = self.fs.listdir(self.path)
        except OSError:
            self.stop("-", "input", "cannot list the folder")
            return
        if INDEX_NAME not in names:
            counts["no_index"] += 1
            self.add("-", "no-index", "info", "the folder has no %s; nothing checked" % INDEX_NAME)
            return
        counts["indexes"] += 1
        index = self.read_index()
        if index is None:
            return
        if not isinstance(index, dict):
            self.add(INDEX_NAME, "layout", "error", "the index is not a JSON object")
            return
        weight_map = index.get("weight_map")
        if not isinstance(weight_map, dict):
            self.add(INDEX_NAME, "layout", "error", "weight_map is missing or not a JSON object")
            return
        assigned: Dict[str, List[str]] = {}
        clean_map = True
        for tensor, value in weight_map.items():
            if is_plain_shard_name(value):
                assigned.setdefault(value, []).append(tensor)
            else:
                clean_map = False
                self.add(show_name(tensor), "layout", "error",
                         "the file name is not a plain file name ending .safetensors")
        total = self.total_size(index.get("metadata"))
        present = [name for name in names if name.endswith(SUFFIX)]
        self.add("-", "layout", "info", "%d named files, %d tensors, %d .safetensors files in the folder"
                 % (len(assigned), len(weight_map), len(present)))
        missing = [name for name in sorted(assigned) if name not in names]
        for name in missing:
            self.add(name, "missing-shard", "error", "named in the index but not in the folder")
        if len(missing) < len(assigned):
            for name in names:
                if NUMBERED_RE.fullmatch(name) and name not in assigned:
                    self.add(show(name), "stray-shard", "warning",
                             "a numbered shard file that the index does not name")
        span_sum: Optional[int] = 0
        for name in sorted(assigned):
            if name in missing:
                continue
            spans = self.check_shard(name, set(assigned[name]))
            if spans is None or span_sum is None:
                span_sum = None
            else:
                span_sum += spans
        if total is None or not clean_map or missing or span_sum is None:
            return
        counts["totals_compared"] += 1
        if total != span_sum:
            # Measured: an index total above the tensor bytes is common in real folders
            # (the cause was not worked out); a total below them was never seen.
            severity = "warning" if total > span_sum else "error"
            self.add(INDEX_NAME, "total-size", severity,
                     "metadata.total_size is %d but the tensors of the named files hold %d bytes (difference %+d)"
                     % (total, span_sum, total - span_sum))

    def read_index(self) -> Any:
        path = os.path.join(self.path, INDEX_NAME)
        try:
            data = self.fs.read_head(path, MAX_INDEX_BYTES + 1)
        except OSError:
            self.stop(INDEX_NAME, "input", "cannot read the file")
            return None
        if len(data) > MAX_INDEX_BYTES:
            self.stop(INDEX_NAME, "json", "the index is larger than %d bytes" % MAX_INDEX_BYTES)
            return None
        try:
            return parse(data)
        except StopError as error:
            self.stop(INDEX_NAME, "json", "the index %s" % error)
            return None

    def total_size(self, metadata: Any) -> Optional[int]:
        if not isinstance(metadata, dict) or "total_size" not in metadata:
            self.add(INDEX_NAME, "total-size-form", "warning", "metadata.total_size is missing")
            return None
        value = metadata["total_size"]
        if is_count(value):
            return value
        self.add(INDEX_NAME, "total-size-form", "warning",
                 "metadata.total_size is %s, not a whole JSON number" % describe(value))
        return None

    def check_shard(self, name: str, expected: Set[str]) -> Optional[int]:
        """Check one present shard. Returns the sum of its tensor spans, or None."""
        path = os.path.join(self.path, name)
        try:
            size = self.fs.size(path)
            head = self.fs.read_head(path, 8)
        except OSError:
            self.stop(name, "input", "cannot read the file")
            return None
        self.report.counts["shards_read"] += 1
        if len(head) < 8:
            self.add(name, "bad-header", "error", "the file is shorter than 8 bytes")
            return None
        length = struct.unpack("<Q", head[:8])[0]
        if length > MAX_HEADER_BYTES:
            self.add(name, "bad-header", "error", "the header length %d is over %d bytes" % (length, MAX_HEADER_BYTES))
            return None
        if 8 + length > size:
            self.add(name, "bad-header", "error",
                     "the header length %d runs past the end of the file (%d bytes)" % (length, size))
            return None
        try:
            data = self.fs.read_head(path, 8 + length)
        except OSError:
            self.stop(name, "input", "cannot read the file")
            return None
        if len(data) < 8 + length:
            self.add(name, "bad-header", "error", "the file ended inside the header")
            return None
        try:
            header = parse(data[8:])
        except StopError as error:
            self.add(name, "bad-header", "error", "the header %s" % error)
            return None
        if not isinstance(header, dict):
            self.add(name, "bad-header", "error", "the header is not a JSON object")
            return None
        entries = {key: value for key, value in header.items() if key != "__metadata__"}
        self.report.counts["tensors_read"] += len(entries)
        bad = [key for key, value in entries.items() if not valid_entry(value)]
        if bad:
            self.add(name, "bad-header", "error",
                     "%d header entries lack a valid dtype, shape or data_offsets (first: %s)"
                     % (len(bad), show_name(bad[0])))
        extra = sorted(set(entries) - expected)
        lacking = sorted(expected - set(entries))
        if extra or lacking:
            self.add(name, "tensor-set", "error",
                     "the header holds %d tensors the index does not give this file (%s) and lacks %d that it does (%s)"
                     % (len(extra), first(extra), len(lacking), first(lacking)))
        if bad:
            return None
        largest = max((entry["data_offsets"][1] for entry in entries.values()), default=0)
        if size != 8 + length + largest:
            self.add(name, "file-size", "error",
                     "the file is %d bytes but 8 + header %d + largest end offset %d is %d"
                     % (size, length, largest, 8 + length + largest))
        unknown: List[str] = []
        spans = 0
        for key in sorted(entries):
            entry = entries[key]
            begin, end = entry["data_offsets"]
            spans += end - begin
            dtype = entry["dtype"]
            if dtype not in DTYPE_SIZES:
                unknown.append(dtype)
                continue
            need = math.prod(entry["shape"]) * DTYPE_SIZES[dtype]
            if end - begin != need:
                self.add(show_name(key), "tensor-span", "error",
                         "data_offsets hold %d bytes but shape [%s] of %s needs %d"
                         % (end - begin, ",".join(str(d) for d in entry["shape"]), dtype, need))
        if unknown:
            self.add(name, "skipped", "info",
                     "%d tensors have a dtype this tool does not size (first: %s)" % (len(unknown), show_dtype(unknown[0])))
        return spans


def show(text: str) -> str:
    """Printable ASCII only: other characters become backslash escapes."""
    text = text.encode("ascii", "backslashreplace").decode("ascii")
    return re.sub(r"[\x00-\x1f\x7f]", lambda m: "\\x%02x" % ord(m.group()), text)
