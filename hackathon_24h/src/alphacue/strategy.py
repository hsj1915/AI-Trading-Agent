"""One offline pipeline. Run with python -m alphacue.strategy --help."""

import argparse
import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from .device import LOCK, MODELS, SMI, validate
from .entry import evaluate, record, walk_forward
from .market import Panel
from .risk import Limits
from .runtime import ROOT, day, digest, name, new_run, owned, require, save
from .training import predictor


def example() -> dict:
    """Synthetic prices and a scripted vote. This does not call an LLM."""
    rng = np.random.default_rng(1915)
    days = tuple(
        (date(2025, 1, 6) + timedelta(days=i + 2 * (i // 5))).strftime("%Y%m%d") for i in range(43)
    )
    codes = tuple(f"S{i:02}" for i in range(12))
    prices = 10000 * np.exp(rng.normal(0, 0.002, (len(days), len(codes), 73)).cumsum(2))
    o, c = prices[..., :-1], prices[..., 1:]
    bars = np.stack(
        [o, np.maximum(o, c), np.minimum(o, c), c, rng.integers(8000, 20000, c.shape)], axis=-1
    )
    panel = Panel(bars, days, codes, ("demo",) * len(codes))
    limits = Limits.load()
    frames = walk_forward(panel, days[31], days[-1], limits)

    def scripted(q: str, menu: str) -> str:
        lines = q.splitlines()[1:]
        best = max(lines, key=lambda s: float(s.split()[-1]))
        return best[0] if float(best.split()[-1]) > 50 else "W"

    result = evaluate(panel, frames, record(frames, scripted), limits)
    return dict(mode="synthetic prices, scripted votes, no LLM", stats=result["stats"])


def sources() -> dict:
    root = Path(__file__).parent
    paths = [*root.glob("*.py"), *root.glob("*.toml")]
    return {f.name: digest(f) for f in paths}


def prices(data: str, snapshot: bool) -> Path:
    if snapshot:
        folder = owned(ROOT / "data" / name(data))
        path = owned(folder / "bars.npz")
        require(
            digest(path) == read(folder / "manifest.json")["files"]["bars.npz"], "Snapshot changed"
        )
        return path
    return owned(ROOT / "data" / (name(data) + ".npz"))


def train(run: str, data: str, start: str, end: str, *, snapshot: bool = False) -> dict:
    path = prices(data, snapshot)
    stamp = digest(path)
    panel = Panel.load(path)
    require(stamp == digest(path), "Input changed during load")
    frames = walk_forward(panel, start, end, Limits.load())
    folder = new_run(run)
    save(folder / "frames.json", frames)
    manifest = dict(
        data=data,
        snapshot=snapshot,
        prices=stamp,
        sources=sources(),
        frames=digest(folder / "frames.json"),
        start=start,
        end=end,
    )
    save(folder / "manifest.json", manifest)
    return dict(run=run, sessions=len(frames), last_training_size=frames[end]["model"]["n"])


def read(path: Path) -> dict:
    value = json.loads(owned(path).read_bytes())
    require(isinstance(value, dict), "Expected JSON object")
    return value


def load_run(run: str) -> tuple[Path, dict, dict]:
    folder = owned(ROOT / "artifacts/runs" / name(run))
    manifest = read(folder / "manifest.json")
    require(manifest["sources"] == sources(), "Sources or settings changed")
    require(digest(folder / "frames.json") == manifest["frames"], "Frames changed")
    path = prices(manifest["data"], manifest["snapshot"])
    require(digest(path) == manifest["prices"], "Price data changed")
    return folder, manifest, read(folder / "frames.json")


def preflight(run: str) -> tuple[Path, dict, dict]:
    """Check the same paths used by the locked 9B predictor, without loading it."""
    folder, manifest, frames = load_run(run)
    for filename in ("answers.json", "receipt.json"):
        require(not owned(folder / filename).exists(), "Inference already recorded")
    validate("D04", MODELS / "D04_base", LOCK, SMI)
    return folder, manifest, frames


def infer(run: str) -> dict:
    folder, manifest, frames = preflight(run)
    with predictor("D04") as model:
        answers = record(frames, model)
    save(folder / "answers.json", answers)
    save(
        folder / "receipt.json",
        dict(model="D04", frames=manifest["frames"], answers=digest(folder / "answers.json")),
    )
    return dict(run=run, model="D04", prompts=len(answers))


def backtest(run: str) -> dict:
    folder, manifest, frames = load_run(run)
    receipt = read(folder / "receipt.json")
    require(
        receipt["frames"] == manifest["frames"] and receipt["model"] == "D04",
        "Mismatched predictions",
    )
    require(receipt["answers"] == digest(folder / "answers.json"), "Responses changed")
    path = prices(manifest["data"], manifest["snapshot"])
    panel = Panel.load(path)
    require(digest(path) == manifest["prices"], "Prices changed")
    result = evaluate(panel, frames, read(folder / "answers.json"), Limits.load())
    dest = owned(folder / "backtest.json")
    if dest.exists():
        require(read(dest) == result, "Replay differs from existing result")
    else:
        save(dest, result)
    return dict(run=run, source="recorded 9B votes", stats=result["stats"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="cmd", required=True)
    commands.add_parser("demo", help="Synthetic prices, scripted votes, CPU only")
    fit = commands.add_parser("train", help="Train on data/DATA.npz, dates inclusive")
    fit.add_argument("run", type=name)
    fit.add_argument("data", type=name)
    fit.add_argument("start", type=day)
    fit.add_argument("end", type=day)
    fit.add_argument("--snapshot", action="store_true", help="Read a collected or imported dataset")
    for cmd in ("check", "infer", "backtest"):
        commands.add_parser(cmd).add_argument("run", type=name)
    args = parser.parse_args()
    try:
        if args.cmd == "demo":
            result = example()
        elif args.cmd == "train":
            result = train(args.run, args.data, args.start, args.end, snapshot=args.snapshot)
        elif args.cmd == "check":
            preflight(args.run)
            result = dict(run=args.run, ownership="verified", gpu_loaded=False)
        elif args.cmd == "infer":
            result = infer(args.run)
        else:
            result = backtest(args.run)
        print(json.dumps(result, indent=2, allow_nan=False))
    except (ValueError, RuntimeError, ImportError, OSError, KeyError, IndexError) as exc:
        parser.error(f"{type(exc).__name__}: {exc}")


if __name__ == "__main__":
    main()
