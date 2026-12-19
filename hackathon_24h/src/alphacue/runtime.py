"""Edition-local storage, immutable run identifiers and guarded hardware access."""

import hashlib
import json
import ntpath
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).absolute().parents[2]
BOUND = Path(r"C:\AI_Trading_Agent\hackathon_24h")


def require(ok: object, reason: str) -> None:
    if not ok:
        raise ValueError(reason)


def day(value: str) -> str:
    require(isinstance(value, str) and re.fullmatch("[0-9]{8}", value), "Expected YYYYMMDD")
    datetime.strptime(value, "%Y%m%d")
    return value


def name(value: str) -> str:
    require(
        re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", value) and not ntpath.isreserved(value),
        "Invalid identifier",
    )
    return value


def owned(path: Path, base: Path = ROOT) -> Path:
    """Reject traversal, links, junctions and linked files before touching any asset."""
    path = path.absolute()
    require(
        base.is_relative_to(ROOT) and path.is_relative_to(base) and ".." not in path.parts,
        "Outside edition",
    )
    for p in (path, *path.parents):
        require(
            not (p.is_symlink() or p.is_junction() or (p.is_file() and p.stat().st_nlink > 1)),
            "Linked path",
        )
        if p == ROOT:
            break
    require(path.resolve().is_relative_to(base), "Unowned location")
    return path


def new_run(run: str) -> Path:
    path = owned(ROOT / "artifacts" / "runs" / name(run))
    path.mkdir(parents=True, exist_ok=False)
    return path


def digest(p: Path) -> str:
    with owned(p).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def encode(data: Any) -> str:
    return json.dumps(
        data, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":")
    )


def save(p: Path, data: Any) -> None:
    payload = encode(data)
    with owned(p).open("x", encoding="utf-8", newline="\n") as f:
        f.write(payload + "\n")


def verify_host(executable: Path | None = None) -> None:
    """Only the designated Windows installation may start a GPU process."""
    require(ROOT == BOUND == Path.cwd() and ROOT.resolve() == BOUND, "Unbound GPU host")
    exe = owned(executable or Path(sys.executable))
    require(
        exe == ROOT / ".venv/Scripts/python.exe" and Path(sys.prefix) == ROOT / ".venv",
        "Unowned Python",
    )
    for d in ("src", "data", "config", "artifacts", "local", "tests"):
        owned(ROOT / d)
