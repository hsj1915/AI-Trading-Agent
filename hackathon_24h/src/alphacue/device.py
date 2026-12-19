"""Pin the model, project Python, GPU, lock and every mutable runtime path."""

import os
import shutil
import subprocess
import sys
import tomllib
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from .runtime import ROOT, digest, gpu_profile, owned, require, verify_host

SMI = Path(r"C:\Windows\System32\nvidia-smi.exe")

# Keep the same machine lock as existing installations.
LOCK = ROOT / "local/D03/gpu.lock"
MODELS = ROOT / "artifacts/models"
FALLBACK_LIB = ROOT / "local/D03/packages"


def manifest(key: str) -> dict:
    require(key == "D04", "Unknown model")
    with owned(Path(__file__).with_name("assets.toml")).open("rb") as f:
        return tomllib.load(f)[key]


def validate(key: str, base: Path, lock: Path, probe: Path) -> dict:
    """Validate the exact paths consumed by the subsequent process and loader."""
    verify_host()
    cfg = manifest(key)
    require(
        owned(base, MODELS) == MODELS / (key + "_base") and owned(lock) == LOCK, "Unexpected asset"
    )
    require(probe == SMI and probe.resolve() == SMI, "Unexpected GPU probe")
    for location in (FALLBACK_LIB, ROOT / "local" / key, base):
        owned(location)
        if location.exists():
            for p in location.iterdir():
                owned(p, location)
    return cfg


def fetch_model(key: str) -> None:
    """Download into a new directory. Refuse to replace historical weights."""
    base = MODELS / (key + "_base")
    cfg = validate(key, base, LOCK, SMI)
    if base.exists():
        verify_files(key, base)
        return
    temp = owned(MODELS / (key + "_download"), MODELS)
    temp.mkdir(parents=True, exist_ok=True)
    for filename, checksum in cfg["assets"].items():
        p = owned(temp / filename, temp)
        if not p.exists():
            part = owned(p.with_suffix(p.suffix + ".part"), temp)
            with (
                urllib.request.urlopen(
                    "https://huggingface.co/" + cfg["source"] + "/" + filename, timeout=120
                ) as r,
                part.open("wb") as f,
            ):
                shutil.copyfileobj(r, f, 1024 * 1024)
            require(digest(part) == checksum, "Invalid downloaded asset")
            part.rename(p)
        require(digest(p) == checksum, "Invalid cached asset")
    verify_files(key, temp)
    temp.rename(base)


def verify_files(key: str, base: Path) -> None:
    cfg = manifest(key)
    require(
        {f.name for f in owned(base, MODELS).iterdir()} == set(cfg["assets"]),
        "Unexpected model assets",
    )
    for filename, h in cfg["assets"].items():
        require(digest(owned(base / filename, base)) == h, "Model checksum mismatch")


def check_gpu(report: str, expected: str = "NVIDIA TITAN RTX") -> None:
    model, free, busy = report.strip().split(", ")
    require(
        model == expected and int(free) >= 15500 and 0 <= int(busy) <= 70,
        "GPU occupied or unsupported",
    )


@contextmanager
def exclusive(key: str) -> Iterator[Path]:
    base = MODELS / (key + "_base")
    validate(key, base, LOCK, SMI)
    verify_files(key, base)
    import msvcrt

    work = owned(ROOT / "local" / key)
    owned(LOCK.parent).mkdir(parents=True, exist_ok=True)
    paths = [work]
    if FALLBACK_LIB.is_dir():
        paths.append(FALLBACK_LIB)
    require(all(p.is_dir() for p in paths), "Install project-local GPU libraries first")
    require(
        not {"transformers", "torch", "bitsandbytes"}.intersection(sys.modules),
        "Start a fresh model process",
    )
    temp = owned(work / "tmp")
    temp.mkdir(exist_ok=True)
    with owned(LOCK).open("a+b") as f:
        f.seek(0)
        msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        saved = sys.path[:]
        env = {
            k: str(temp)
            for k in (
                "TEMP",
                "TMP",
                "TMPDIR",
                "TORCH_HOME",
                "TRITON_CACHE_DIR",
                "TORCHINDUCTOR_CACHE_DIR",
                "CUDA_CACHE_PATH",
            )
        }
        env.update(
            HF_HOME=str(owned(work / "hf")),
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
            HF_HUB_DISABLE_TELEMETRY="1",
            TOKENIZERS_PARALLELISM="false",
        )
        before = {k: os.environ.get(k) for k in env}
        try:
            check_gpu(
                subprocess.check_output(
                    [
                        str(SMI),
                        "--query-gpu=name,memory.free,utilization.gpu",
                        "--format=csv,noheader,nounits",
                    ],
                    text=True,
                    timeout=10,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                ),
                expected=gpu_profile(),
            )
            os.environ.update(env)
            sys.path[:0] = [str(p) for p in paths]
            yield base
        finally:
            sys.path[:] = saved
            for k, v in before.items():
                if v is not None:
                    os.environ[k] = v
                else:
                    os.environ.pop(k, None)
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
