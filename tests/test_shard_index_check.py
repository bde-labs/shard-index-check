"""Tests for shard_index_check. Every folder is made up and kept in memory; nothing is written."""
import io
import json
import struct
import unittest
from typing import Dict, List, Optional, Set, Tuple

from shard_index_check.cli import FOOTER, USAGE, main

INDEX = "model.safetensors.index.json"
ONE = "model-00001-of-00002.safetensors"
TWO = "model-00002-of-00002.safetensors"


class FakeFS:
    """An in-memory folder tree. Paths are 'folder/name'."""

    def __init__(self, files: Dict[str, bytes], dirs: Set[str], broken: Set[str] = frozenset(),
                 sizes: Optional[Dict[str, int]] = None) -> None:
        self.files = files
        self.dirs = dirs
        self.broken = broken
        self.sizes = sizes or {}

    def is_dir(self, path: str) -> bool:
        return path in self.dirs

    def listdir(self, path: str) -> List[str]:
        if path in self.broken:
            raise OSError("cannot list")
        prefix = path + "/"
        names = [p[len(prefix):] for p in list(self.files) + list(self.dirs) if p.startswith(prefix)]
        return sorted(name for name in names if "/" not in name)

    def size(self, path: str) -> int:
        if path not in self.files or path in self.broken:
            raise OSError("not a regular file")
        return self.sizes.get(path, len(self.files[path]))

    def read_head(self, path: str, count: int) -> bytes:
        if path not in self.files or path in self.broken:
            raise OSError("not a regular file")
        return self.files[path][:count]


def shard(entries: Dict[str, Tuple[str, List[int], int]], extra: bytes = b"") -> bytes:
    """Build shard bytes: entries map a tensor name to (dtype, shape, byte count)."""
    header = {}
    offset = 0
    for name, (dtype, shape, count) in entries.items():
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + count]}
        offset += count
    text = json.dumps(header, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return struct.pack("<Q", len(text)) + text + b"\x00" * offset + extra


def folder(index: Optional[object] = None, one: Optional[bytes] = None, extra: Optional[Dict[str, bytes]] = None) -> Dict[str, bytes]:
    """A clean made-up folder 'm': three tensors (18 bytes) in two shards."""
    if index is None:
        index = {"metadata": {"total_size": 18},
                 "weight_map": {"a.weight": ONE, "b.weight": ONE, "c.bias": TWO}}
    files = {
        "m/" + INDEX: index if isinstance(index, bytes) else json.dumps(index).encode("utf-8"),
        "m/" + ONE: one if one is not None else shard({"a.weight": ("F32", [2], 8), "b.weight": ("F16", [3], 6)}),
        "m/" + TWO: shard({"c.bias": ("U8", [2, 2], 4)}),
        "m/config.json": b"{}",
    }
    files.update(extra or {})
    return files


def run(files: Dict[str, bytes], argv: Optional[List[str]] = None, dirs: Optional[Set[str]] = None,
        broken: Set[str] = frozenset(), sizes: Optional[Dict[str, int]] = None) -> Tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    fs = FakeFS(files, dirs if dirs is not None else {"m"}, broken, sizes)
    code = main(argv if argv is not None else ["m"], out, err, fs)
    return code, out.getvalue(), err.getvalue()


def tail(folders: int = 1, no_index: int = 0, indexes: int = 1, unreadable: int = 0, shards: int = 2,
         tensors: int = 3, totals: int = 1, errors: int = 0, warnings: int = 0) -> str:
    return ("folders=%d no-index=%d indexes=%d unreadable=%d shards-read=%d tensors-read=%d totals-compared=%d\n"
            "result errors=%d warnings=%d\n%s\n"
            % (folders, no_index, indexes, unreadable, shards, tensors, totals, errors, warnings, FOOTER))


COUNTS = "m - layout info: 2 named files, 3 tensors, 2 .safetensors files in the folder\n"


class FolderTests(unittest.TestCase):
    def test_clean_folder_only_info(self) -> None:
        self.assertEqual(run(folder()), (0, COUNTS + tail(), ""))

    def test_missing_shard(self) -> None:
        files = folder()
        del files["m/" + TWO]
        expected = ("m - layout info: 2 named files, 3 tensors, 1 .safetensors files in the folder\n"
                    "m model-00002-of-00002.safetensors missing-shard error: named in the index but not in the folder\n")
        self.assertEqual(run(files), (1, expected + tail(shards=1, tensors=2, totals=0, errors=1), ""))

    def test_stray_shard(self) -> None:
        files = folder(extra={"m/model-00003-of-00003.safetensors": shard({}), "m/notes.safetensors": b""})
        expected = ("m - layout info: 2 named files, 3 tensors, 4 .safetensors files in the folder\n"
                    "m model-00003-of-00003.safetensors stray-shard warning: a numbered shard file that the index does not name\n")
        self.assertEqual(run(files), (0, expected + tail(warnings=1), ""))
        # With no named file present, stray files are not reported.
        files = folder(extra={"m/x-00009-of-00009.safetensors": b""})
        del files["m/" + ONE]
        del files["m/" + TWO]
        expected = ("m - layout info: 2 named files, 3 tensors, 1 .safetensors files in the folder\n"
                    "m model-00001-of-00002.safetensors missing-shard error: named in the index but not in the folder\n"
                    "m model-00002-of-00002.safetensors missing-shard error: named in the index but not in the folder\n")
        self.assertEqual(run(files), (1, expected + tail(shards=0, tensors=0, totals=0, errors=2), ""))

    def test_no_index(self) -> None:
        files = folder()
        del files["m/" + INDEX]
        expected = "m - no-index info: the folder has no model.safetensors.index.json; nothing checked\n"
        self.assertEqual(run(files), (0, expected + tail(no_index=1, indexes=0, shards=0, tensors=0, totals=0), ""))

    def test_layout_errors(self) -> None:
        stopped = tail(shards=0, tensors=0, totals=0, errors=1)
        self.assertEqual(run(folder(index=[1])),
                         (1, "m model.safetensors.index.json layout error: the index is not a JSON object\n" + stopped, ""))
        self.assertEqual(run(folder(index={"weight_map": []})),
                         (1, "m model.safetensors.index.json layout error: weight_map is missing or not a JSON object\n"
                          + stopped, ""))
        index = {"metadata": {"total_size": 18},
                 "weight_map": {"a.weight": ONE, "b.weight": ONE, "c.bias": TWO,
                                "d": "../" + TWO, "e": "x.bin", "f": 7, "g": ".safetensors"}}
        bad = "layout error: the file name is not a plain file name ending .safetensors\n"
        expected = ("m d " + bad + "m e " + bad + "m f " + bad + "m g " + bad
                    + "m - layout info: 2 named files, 7 tensors, 2 .safetensors files in the folder\n")
        self.assertEqual(run(folder(index=index)), (1, expected + tail(totals=0, errors=4), ""))

    def test_total_size_form(self) -> None:
        cases = [
            ({"total_size": 12.0}, "the float 12.0"),
            ({"total_size": True}, "true or false"),
            ({"total_size": "18"}, "a string"),
            ({"total_size": -18}, "the negative number -18"),
            ({"total_size": None}, "null"),
            ({"total_size": [18]}, "an array"),
            ({"total_size": {}}, "an object"),
            ({"total_size": 10 ** 25}, "the float 1e+25"),
        ]
        for metadata, kind in cases:
            index = {"metadata": metadata, "weight_map": {"a.weight": ONE, "b.weight": ONE, "c.bias": TWO}}
            expected = ("m model.safetensors.index.json total-size-form warning: metadata.total_size is %s, "
                        "not a whole JSON number\n" % kind) + COUNTS
            self.assertEqual(run(folder(index=index)), (0, expected + tail(totals=0, warnings=1), ""))
        for index in ({"weight_map": {"a.weight": ONE, "b.weight": ONE, "c.bias": TWO}},
                      {"metadata": 5, "weight_map": {"a.weight": ONE, "b.weight": ONE, "c.bias": TWO}}):
            expected = "m model.safetensors.index.json total-size-form warning: metadata.total_size is missing\n" + COUNTS
            self.assertEqual(run(folder(index=index)), (0, expected + tail(totals=0, warnings=1), ""))


class HeaderTests(unittest.TestCase):
    def test_tensor_set(self) -> None:
        index = {"metadata": {"total_size": 18},
                 "weight_map": {"a.weight": ONE, "bb.weight": ONE, "c.bias": TWO}}
        expected = (COUNTS + "m model-00001-of-00002.safetensors tensor-set error: the header holds 1 tensors the index "
                    "does not give this file (b.weight) and lacks 1 that it does (bb.weight)\n")
        self.assertEqual(run(folder(index=index)), (1, expected + tail(errors=1), ""))
        index = {"metadata": {"total_size": 18},
                 "weight_map": {"a.weight": ONE, "b.weight": TWO, "c.bias": TWO}}
        expected = (COUNTS +
                    "m model-00001-of-00002.safetensors tensor-set error: the header holds 1 tensors the index "
                    "does not give this file (b.weight) and lacks 0 that it does (none)\n"
                    "m model-00002-of-00002.safetensors tensor-set error: the header holds 0 tensors the index "
                    "does not give this file (none) and lacks 1 that it does (b.weight)\n")
        self.assertEqual(run(folder(index=index)), (1, expected + tail(errors=2), ""))
        one = shard({"t%d" % i: ("U8", [1], 1) for i in range(7)})
        expected = (COUNTS + "m model-00001-of-00002.safetensors tensor-set error: the header holds 7 tensors the index "
                    "does not give this file (t0, t1, t2, t3, t4) and lacks 2 that it does (a.weight, b.weight)\n"
                    "m model.safetensors.index.json total-size warning: metadata.total_size is 18 but the tensors of "
                    "the named files hold 11 bytes (difference +7)\n")
        self.assertEqual(run(folder(one=one)), (1, expected + tail(tensors=8, errors=1, warnings=1), ""))

    def test_file_size(self) -> None:
        one = shard({"a.weight": ("F32", [2], 8), "b.weight": ("F16", [3], 6)}, extra=b"abc")
        size = len(one)
        expected = (COUNTS + "m model-00001-of-00002.safetensors file-size error: the file is %d bytes but 8 + header %d "
                    "+ largest end offset 14 is %d\n" % (size, size - 25, size - 3))
        self.assertEqual(run(folder(one=one)), (1, expected + tail(errors=1), ""))

    def test_tensor_span(self) -> None:
        one = shard({"a.weight": ("F32", [3], 8), "b.weight": ("F16", [3], 6)})
        expected = COUNTS + "m a.weight tensor-span error: data_offsets hold 8 bytes but shape [3] of F32 needs 12\n"
        self.assertEqual(run(folder(one=one)), (1, expected + tail(errors=1), ""))

    def test_bad_header(self) -> None:
        def header(text: bytes, pad: int = 0) -> bytes:
            return struct.pack("<Q", len(text)) + text + b"\x00" * pad

        cases = [
            (b"\x01" * 7, "m model-00001-of-00002.safetensors bad-header error: the file is shorter than 8 bytes\n", 0),
            (struct.pack("<Q", 100000001) + b"{}",
             "m model-00001-of-00002.safetensors bad-header error: the header length 100000001 is over 100000000 bytes\n", 0),
            (struct.pack("<Q", 5) + b"{}",
             "m model-00001-of-00002.safetensors bad-header error: the header length 5 runs past the end of the file (10 bytes)\n", 0),
            (header(b"{\"a.weight\":"),
             "m model-00001-of-00002.safetensors bad-header error: the header is not valid JSON\n", 0),
            (header(b"{\"a\":1,\"a\":2}"),
             "m model-00001-of-00002.safetensors bad-header error: the header repeats a key\n", 0),
            (header(b"\xff"), "m model-00001-of-00002.safetensors bad-header error: the header is not UTF-8\n", 0),
            (header(b"[]"), "m model-00001-of-00002.safetensors bad-header error: the header is not a JSON object\n", 0),
            (header(json.dumps({
                "__metadata__": {"format": "pt"},
                "a.weight": {"dtype": "F32", "shape": [2], "data_offsets": [8, 0]},
                "b.weight": {"dtype": "F16", "shape": [3.0], "data_offsets": [8, 14]},
            }).encode("utf-8")),
             "m model-00001-of-00002.safetensors bad-header error: 2 header entries lack a valid dtype, shape or "
             "data_offsets (first: a.weight)\n", 2),
            (header(json.dumps({
                "a.weight": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]},
                "b.weight": {"dtype": "F16", "shape": [1] * 64 + [3], "data_offsets": [8, 14]},
            }).encode("utf-8"), 14),
             "m model-00001-of-00002.safetensors bad-header error: 1 header entries lack a valid dtype, shape or "
             "data_offsets (first: b.weight)\n", 2),
        ]
        for one, line, tensors in cases:
            self.assertEqual(run(folder(one=one)),
                             (1, COUNTS + line + tail(tensors=1 + tensors, totals=0, errors=1), ""), line)
        # The file is shorter than its size said (it changed while being read).
        one = struct.pack("<Q", 12) + b"{}"
        line = "m model-00001-of-00002.safetensors bad-header error: the file ended inside the header\n"
        self.assertEqual(run(folder(one=one), sizes={"m/" + ONE: 20}),
                         (1, COUNTS + line + tail(tensors=1, totals=0, errors=1), ""))

    def test_unknown_dtype_skipped(self) -> None:
        one = shard({"a.weight": ("F8_E8M0", [7], 8), "b.weight": ("F16", [3], 6)})
        expected = (COUNTS + "m model-00001-of-00002.safetensors skipped info: 1 tensors have a dtype this tool "
                    "does not size (first: F8_E8M0)\n")
        self.assertEqual(run(folder(one=one)), (0, expected + tail(), ""))

    def test_total_size(self) -> None:
        index = {"metadata": {"total_size": 19}, "weight_map": {"a.weight": ONE, "b.weight": ONE, "c.bias": TWO}}
        expected = (COUNTS + "m model.safetensors.index.json total-size warning: metadata.total_size is 19 but the "
                    "tensors of the named files hold 18 bytes (difference +1)\n")
        self.assertEqual(run(folder(index=index)), (0, expected + tail(warnings=1), ""))
        index = {"metadata": {"total_size": 17}, "weight_map": {"a.weight": ONE, "b.weight": ONE, "c.bias": TWO}}
        expected = (COUNTS + "m model.safetensors.index.json total-size error: metadata.total_size is 17 but the "
                    "tensors of the named files hold 18 bytes (difference -1)\n")
        self.assertEqual(run(folder(index=index)), (1, expected + tail(errors=1), ""))


class CliTests(unittest.TestCase):
    def test_usage_errors(self) -> None:
        for argv, problem in (([], "at least one DIR is required"),
                              (["--json", "--json", "m"], "--json given twice"),
                              (["-x\x1b", "m"], 'unexpected option "-x\\x1b"')):
            self.assertEqual(run(folder(), argv=argv), (2, "", "error: %s\n%s\n" % (problem, USAGE)))

    def test_input_errors(self) -> None:
        expected = "nope - input error: not a folder\n" + COUNTS
        self.assertEqual(run(folder(), argv=["nope", "m"]),
                         (2, expected + tail(folders=2, unreadable=1, errors=1), ""))
        self.assertEqual(run(folder(), broken={"m"}),
                         (2, "m - input error: cannot list the folder\n"
                          + tail(indexes=0, unreadable=1, shards=0, tensors=0, totals=0, errors=1), ""))
        self.assertEqual(run(folder(), broken={"m/" + INDEX}),
                         (2, "m model.safetensors.index.json input error: cannot read the file\n"
                          + tail(unreadable=1, shards=0, tensors=0, totals=0, errors=1), ""))
        self.assertEqual(run(folder(index=b"{\"weight_map\":")),
                         (2, "m model.safetensors.index.json json error: the index is not valid JSON\n"
                          + tail(unreadable=1, shards=0, tensors=0, totals=0, errors=1), ""))
        self.assertEqual(run(folder(index=b"\xff")),
                         (2, "m model.safetensors.index.json json error: the index is not UTF-8\n"
                          + tail(unreadable=1, shards=0, tensors=0, totals=0, errors=1), ""))
        self.assertEqual(run(folder(index=b"{\"weight_map\": {}, \"weight_map\": {}}")),
                         (2, "m model.safetensors.index.json json error: the index repeats a key\n"
                          + tail(unreadable=1, shards=0, tensors=0, totals=0, errors=1), ""))
        self.assertEqual(run(folder(index=b" " * 100000001)),
                         (2, "m model.safetensors.index.json json error: the index is larger than 100000000 bytes\n"
                          + tail(unreadable=1, shards=0, tensors=0, totals=0, errors=1), ""))
        self.assertEqual(run(folder(), broken={"m/" + TWO}),
                         (2, COUNTS + "m model-00002-of-00002.safetensors input error: cannot read the file\n"
                          + tail(unreadable=1, shards=1, tensors=2, totals=0, errors=1), ""))

    def test_json_output(self) -> None:
        files = folder(extra={"m/model-00003-of-00003.safetensors": b""})
        code, out, err = run(files, argv=["--json", "m"])
        self.assertEqual((code, err), (0, ""))
        self.assertEqual(json.loads(out), {
            "errors": 0, "warnings": 1, "folders": 1, "no_index": 0, "indexes": 1, "unreadable": 0,
            "shards_read": 2, "tensors_read": 3, "totals_compared": 1, "not_checked": FOOTER,
            "findings": [
                {"folder": "m", "item": "-", "check": "layout", "severity": "info",
                 "message": "2 named files, 3 tensors, 3 .safetensors files in the folder"},
                {"folder": "m", "item": "model-00003-of-00003.safetensors", "check": "stray-shard",
                 "severity": "warning", "message": "a numbered shard file that the index does not name"},
            ]})
        self.assertTrue(out.endswith("}\n"))

    def test_display_is_sanitized(self) -> None:
        index = {"metadata": {"total_size": 18},
                 "weight_map": {"a.weight": ONE, "b.weight": ONE, "c.bias": TWO, "x\x1b[2J": "y\n.safetensors"}}
        files = folder(index=index, extra={"m/\x1b-00001-of-00009.safetensors": b"",
                                           "m/\xe9-00002-of-00009.safetensors": b""})
        files = {key.replace("m/", "m\x1f\x7f/", 1): value for key, value in files.items()}
        expected = ("m\\x1f\\x7f ? layout error: the file name is not a plain file name ending .safetensors\n"
                    "m\\x1f\\x7f - layout info: 2 named files, 4 tensors, 4 .safetensors files in the folder\n"
                    "m\\x1f\\x7f \\x1b-00001-of-00009.safetensors stray-shard warning: a numbered shard file that the index does not name\n"
                    "m\\x1f\\x7f \\xe9-00002-of-00009.safetensors stray-shard warning: a numbered shard file that the index does not name\n")
        self.assertEqual(run(files, argv=["m\x1f\x7f"], dirs={"m\x1f\x7f"}),
                         (1, expected + tail(totals=0, errors=1, warnings=2), ""))


if __name__ == "__main__":
    unittest.main()
