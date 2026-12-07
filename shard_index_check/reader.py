"""Reading files and JSON. Anything unexpected raises an error; nothing is guessed."""
import json
import os
import stat
from typing import Any, Dict, List, Tuple


class StopError(Exception):
    """The bytes are not the JSON this tool reads."""


def _parse_int(text: str) -> Any:
    # 2**64 - 1 has 20 digits. A longer integer becomes a float, so no Python
    # version's integer digit limit is ever reached and every version agrees.
    if len(text.lstrip("-")) <= 20:
        return int(text)
    return float(text)


def _pairs(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
    result: Dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise StopError("repeats a key")
        result[key] = value
    return result


def parse(data: bytes) -> Any:
    """Parse UTF-8 JSON bytes. Raises StopError with a short reason."""
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        raise StopError("is not UTF-8") from None
    try:
        return json.loads(text, object_pairs_hook=_pairs, parse_int=_parse_int)
    except StopError:
        raise
    except (ValueError, RecursionError):
        raise StopError("is not valid JSON") from None


class DiskFS:
    """The real file system, read only. Every method raises OSError on failure."""

    def is_dir(self, path: str) -> bool:
        return os.path.isdir(path)

    def listdir(self, path: str) -> List[str]:
        return sorted(os.listdir(path))

    def size(self, path: str) -> int:
        info = os.stat(path)
        if not stat.S_ISREG(info.st_mode):
            raise OSError("not a regular file")
        return info.st_size

    def read_head(self, path: str, count: int) -> bytes:
        """Read at most count bytes from the start of a regular file."""
        # O_NONBLOCK so that opening a FIFO cannot wait for a writer.
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0))
        try:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                raise OSError("not a regular file")
            parts: List[bytes] = []
            left = count
            while left > 0:
                chunk = os.read(fd, min(left, 1 << 20))
                if not chunk:
                    break
                parts.append(chunk)
                left -= len(chunk)
            return b"".join(parts)
        finally:
            os.close(fd)
