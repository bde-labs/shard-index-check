"""Command line: arguments, output and exit code."""
import json
from typing import Any, List, Optional, TextIO, Tuple

from .checks import FolderChecker, show
from .model import COUNT_KEYS, Report
from .reader import DiskFS

USAGE = "usage: python3 -B -m shard_index_check [--json] DIR..."
FOOTER = ("not checked: tensor values, hashes, whether a loader accepts the folder, config.json, "
          "pytorch_model.bin indexes, single-file models")


def parse_args(argv: List[str]) -> Tuple[Optional[str], bool, List[str]]:
    """Returns (problem, json_output, dirs)."""
    as_json = False
    dirs: List[str] = []
    for arg in argv:
        if arg == "--json":
            if as_json:
                return "--json given twice", False, []
            as_json = True
        elif arg.startswith("-"):
            return 'unexpected option "%s"' % show(arg), False, []
        else:
            dirs.append(arg)
    if not dirs:
        return "at least one DIR is required", False, []
    return None, as_json, dirs


def run(dirs: List[str], fs: Any) -> Report:
    report = Report()
    for path in dirs:
        display = show(path)
        if not fs.is_dir(path):
            report.counts["folders"] += 1
            report.counts["unreadable"] += 1
            report.add(display, "-", "input", "error", "not a folder")
            continue
        FolderChecker(report, fs, display, path).run()
    return report


def write_text(report: Report, out: TextIO) -> None:
    for f in report.findings:
        out.write("%s %s %s %s: %s\n" % (f.folder, f.item, f.check, f.severity, f.message))
    out.write(" ".join("%s=%d" % (key.replace("_", "-"), report.counts[key]) for key in COUNT_KEYS) + "\n")
    out.write("result errors=%d warnings=%d\n" % (report.total("error"), report.total("warning")))
    out.write(FOOTER + "\n")


def write_json(report: Report, out: TextIO) -> None:
    body = dict(report.counts)
    body["findings"] = [
        {"folder": f.folder, "item": f.item, "check": f.check, "severity": f.severity, "message": f.message}
        for f in report.findings
    ]
    body["errors"] = report.total("error")
    body["warnings"] = report.total("warning")
    body["not_checked"] = FOOTER
    json.dump(body, out, indent=2, sort_keys=True)
    out.write("\n")


def main(argv: List[str], stdout: TextIO, stderr: TextIO, fs: Any = None) -> int:
    problem, as_json, dirs = parse_args(argv)
    if problem is not None:
        stderr.write("error: %s\n%s\n" % (problem, USAGE))
        return 2
    report = run(dirs, fs if fs is not None else DiskFS())
    if as_json:
        write_json(report, stdout)
    else:
        write_text(report, stdout)
    if report.counts["unreadable"] > 0:
        return 2
    return 1 if report.total("error") > 0 else 0
