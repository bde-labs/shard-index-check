"""Write two made-up sharded model folders into DIR: clean-model and broken-model.

Shard files hold NUL bytes, so they are built here instead of being stored in the
repository. Each folder has three zero-filled tensors (18 bytes) in two shards.
broken-model has a total_size that is too small and one stray numbered shard.

Usage: python3 -B samples/make_samples.py DIR
"""
import json
import os
import struct
import sys

INDEX = "model.safetensors.index.json"
ONE = "model-00001-of-00002.safetensors"
TWO = "model-00002-of-00002.safetensors"
STRAY = "model-00003-of-00003.safetensors"


def shard(entries):
    """Shard bytes: entries is a list of (name, dtype, shape, byte count)."""
    header = {}
    offset = 0
    for name, dtype, shape, count in entries:
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + count]}
        offset += count
    text = json.dumps(header, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return struct.pack("<Q", len(text)) + text + b"\x00" * offset


def folder(total_size, extra):
    files = {
        INDEX: json.dumps({"metadata": {"total_size": total_size},
                           "weight_map": {"a.weight": ONE, "b.weight": ONE, "c.bias": TWO}}, indent=2).encode("utf-8") + b"\n",
        ONE: shard([("a.weight", "F32", [2], 8), ("b.weight", "F16", [3], 6)]),
        TWO: shard([("c.bias", "U8", [2, 2], 4)]),
        "config.json": b"{}\n",
    }
    files.update(extra)
    return files


def main(argv):
    if len(argv) != 1:
        print("usage: python3 -B samples/make_samples.py DIR", file=sys.stderr)
        return 2
    folders = {
        "clean-model": folder(18, {}),
        "broken-model": folder(16, {STRAY: shard([("d.bias", "U8", [2], 2)])}),
    }
    for name, files in folders.items():
        path = os.path.join(argv[0], name)
        os.makedirs(path, exist_ok=True)
        for file_name, data in files.items():
            with open(os.path.join(path, file_name), "wb") as handle:
                handle.write(data)
        print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
