# shard-index-check

Find missing shards, stray shards, wrong tensor sets and a bad `total_size` in sharded safetensors model folders, without reading tensor data.

[![Checks](https://github.com/bde-labs/shard-index-check/actions/workflows/checks.yml/badge.svg)](https://github.com/bde-labs/shard-index-check/actions/workflows/checks.yml) ![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue) ![Zero Dependencies](https://img.shields.io/badge/dependencies-none-brightgreen) ![MIT License](https://img.shields.io/badge/license-MIT-green)

## Quickstart

Run directly with `uvx` or install with `pipx` (Python 3.9+, zero dependencies):

```sh
# Run without installing
uvx --from git+https://github.com/bde-labs/shard-index-check shard-index-check path/to/model-folder

# Or install as a CLI command
pipx install git+https://github.com/bde-labs/shard-index-check
shard-index-check path/to/model-folder

# Or clone the repository, write the made-up sample folders, and run the module on them
git clone https://github.com/bde-labs/shard-index-check.git && cd shard-index-check
python3 -B samples/make_samples.py /tmp/shard-demo
python3 -B -m shard_index_check /tmp/shard-demo/broken-model
python3 -B -m shard_index_check /tmp/shard-demo/clean-model
bash check
```

Output of `python3 -B -m shard_index_check /tmp/shard-demo/broken-model` (exit code 1):

```text
/tmp/shard-demo/broken-model - layout info: 2 named files, 3 tensors, 3 .safetensors files in the folder
/tmp/shard-demo/broken-model model-00003-of-00003.safetensors stray-shard warning: a numbered shard file that the index does not name
/tmp/shard-demo/broken-model model.safetensors.index.json total-size error: metadata.total_size is 16 but the tensors of the named files hold 18 bytes (difference -2)
folders=1 no-index=0 indexes=1 unreadable=0 shards-read=2 tensors-read=3 totals-compared=1
result errors=1 warnings=1
not checked: tensor values, hashes, whether a loader accepts the folder, config.json, pytorch_model.bin indexes, single-file models
```

An offline checker for model folders that keep their weights in several `.safetensors` files plus an index file, `model.safetensors.index.json`. The index says which file holds each tensor and gives a total size. This tool checks that the index and the files in the folder agree, and prints each problem with the folder, the file or tensor, and a plain reason.

It reads the index and only the first `8 + N` bytes of each shard file: the 8-byte header length `N` and the JSON header. It never reads tensor data, never loads or unpickles anything, writes nothing and never uses the network. Python 3.9 or later, standard library only.

This is consistency between the index and the files only. A folder that passes can still hold bad weights. Whether a given loader fails on a given finding was not tested; some tools read every `.safetensors` file in a folder and never look at the index. The `total-size` rule (the total equals the sum of the tensor byte spans) was measured on public model folders read in December 2026, where most indexes follow it exactly; the format itself does not define the total. A total larger than the tensor bytes is only a warning, because several well-known folders have one (the cause was not worked out); a smaller total was not seen.

## Run

```
python3 -B -m shard_index_check [--json] DIR...
```

Each `DIR` is a model folder. A folder without `model.safetensors.index.json` gets one `no-index` info line and nothing else.

Each finding is one line: `<folder> <item> <check> <severity>: <message>`. The item is a file name, a tensor name, or `-` for the whole folder. A tensor name that is not 1 to 300 letters, digits or `_ . : / + -` prints as `?`. Characters in a folder or file name outside printable ASCII print as Python backslash escapes, for example `\x1b`. Then a counts line, `result errors=<n> warnings=<n>` and a `not checked:` line. `--json` prints the same as one JSON object instead.

Exit code: 2 when a folder, the index or a named file cannot be read (a FIFO or other file that is not a regular file included), or the index is larger than 100,000,000 bytes or is not UTF-8 JSON without repeated keys; else 1 when there is any error; else 0.

Symbolic links to files are followed, so a cache folder made of links works; the target must be a regular file, and its contents are never printed.

## Checks

| Check | Severity | When |
|---|---|---|
| `layout` | error | The index is not a JSON object; `weight_map` is missing or not an object; a `weight_map` value is not a plain file name (no folder part, no leading dot) ending `.safetensors`. |
| `total-size-form` | warning | `metadata.total_size` is missing or is not a whole JSON number (`12.0` counts as not whole). |
| `layout` | info | The number of named files, tensors and `.safetensors` files in the folder. |
| `missing-shard` | error | A file named in `weight_map` is not in the folder. |
| `stray-shard` | warning | A file named like `*-00005-of-00029.safetensors` is in the folder but `weight_map` never names it. Only reported when at least one named file is present. |
| `bad-header` | error | The header length or JSON cannot be read (shorter than 8 bytes, a length over 100,000,000 bytes or past the end of the file, not UTF-8, not valid JSON, a repeated key, not an object), or entries lack a string `dtype`, a `shape` of up to 64 whole numbers, or `data_offsets` of two whole numbers in order. The `__metadata__` entry is ignored. |
| `tensor-set` | error | The tensor names in a file's header differ from the names `weight_map` gives that file. The first 5 of each side are listed. |
| `file-size` | error | The file size is not `8 + N + the largest end offset`. |
| `tensor-span` | error | A tensor's `end - begin` is not the product of its shape times its type size, for `F64 F32 F16 BF16 I64 I32 I16 I8 U64 U32 U16 U8 BOOL F8_E4M3 F8_E5M2`. |
| `skipped` | info | A file has tensors of another dtype; their spans are not checked. |
| `total-size` | error or warning | `total_size` differs from the sum of `end - begin` over the tensors of the named files: an error when it is smaller, a warning when it is larger. Only tested when `total_size` is a whole number, every `weight_map` value is valid, every named file is present and every header was read. |
| `no-index`, `input`, `json` | info, error | A folder without an index; a path that cannot be read; an index that is not JSON. |

## Not checked

Tensor values, hashes and checksums, whether a loader accepts the folder, `config.json`, `pytorch_model.bin.index.json`, single-file models, and the hole, overlap and number-format rules inside one header. The tool reports differences and never changes a folder.

## Test

```
bash check
```

The tests build tiny made-up folders in memory; nothing from any model is included. `python3 -B samples/make_samples.py DIR` writes the same made-up folders to `DIR/clean-model` and `DIR/broken-model` (three zero-filled tensors, 18 bytes, in two shards); `bash check` runs the tool on them in a temporary directory.

## Contributing

Bug reports, new made-up folder cases and findings measured on public model folders are welcome.
Open an issue at https://github.com/bde-labs/shard-index-check/issues or start a thread at https://github.com/bde-labs/shard-index-check/discussions.
Run `bash check` before you send a pull request; it must exit 0.
