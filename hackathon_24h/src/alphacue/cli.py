"""Explicit CLI. Demo, tests and audit never send orders or load GPU models."""

import argparse
import json
from pathlib import Path

from .market import Panel, synthetic
from .runtime import ROOT, day, name, owned
from .timeseries import experiment
from .workflow import demo


def datafile(stem: str, ext: str) -> Path:
    return owned(ROOT / "data" / (name(stem) + ext))


def execute(args: argparse.Namespace) -> dict:
    match args.command:
        case "demo":
            return demo()
        case "audit":
            from .audit import audit

            return audit()
        case "train-market":
            panel = Panel.load(datafile(args.data, ".npz")) if args.data else synthetic()
            return experiment(panel, screen=bool(args.data))
        case "import-snapshot":
            from .workflow import import_snapshot

            return import_snapshot(
                args.run, datafile(args.bars, ".npz"), datafile(args.documents, ".csv")
            )
        case "validate":
            from .workflow import dataset

            p, docs, h = dataset(args.source)
            return dict(stocks=len(p.codes), sessions=len(p.days), documents=len(docs), manifest=h)
        case "collect":
            from .collect import collect

            return collect(
                args.run,
                datafile(args.universe, ".csv"),
                datafile(args.documents, ".csv") if args.documents else None,
            )
        case "prepare":
            from .datasets import prepare

            return prepare(datafile(args.data, ".csv"), args.cutoff, args.run)
        case "fetch-model":
            from .device import fetch_model

            fetch_model(args.model)
            return dict(verified=args.model)
        case "train-reader":
            from .training import fit_reader

            return fit_reader(args.model, args.run)
        case "classify":
            from .training import predictor
            from .workflow import classify

            with predictor("D03", args.adapter) as reader:
                return classify(args.run, args.source, args.adapter, reader)
        case "backtest":
            from .training import predictor
            from .workflow import compare

            with predictor("D04") as judge:
                return compare(args.run, args.start, judge)
        case _:
            raise ValueError("Unknown operation")


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="alphacue", description="Offline research. No order dispatch."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("demo", help="Run a CPU-only example with scripted predictions")
    commands.add_parser("audit", help="Compare against archived D06 on the original host")
    commands.add_parser("train-market").add_argument("--data", type=name)
    commands.add_parser("validate").add_argument("source", type=name)
    archive = commands.add_parser("import-snapshot")
    for key in ("run", "bars", "documents"):
        archive.add_argument(key, type=name)
    collect = commands.add_parser("collect")
    collect.add_argument("run", type=name)
    collect.add_argument("universe", type=name)
    collect.add_argument("--documents", type=name)
    prep = commands.add_parser("prepare")
    prep.add_argument("run", type=name)
    prep.add_argument("data", type=name)
    prep.add_argument("cutoff", type=day)
    commands.add_parser("fetch-model").add_argument("model", choices=("D03", "D04"))
    training = commands.add_parser("train-reader")
    training.add_argument("run", type=name)
    training.add_argument("--model", choices=("D03", "D04"), default="D03")
    reader = commands.add_parser("classify")
    for k in ("run", "source", "adapter"):
        reader.add_argument(k, type=name)
    replay = commands.add_parser("backtest")
    replay.add_argument("run", type=name)
    replay.add_argument("start", type=day)
    args = parser.parse_args()
    try:
        print(json.dumps(execute(args), indent=2, allow_nan=False, ensure_ascii=False))
    except (OSError, RuntimeError, ValueError, KeyError, IndexError, ImportError) as exc:
        parser.error(f"{type(exc).__name__}: {exc}")
