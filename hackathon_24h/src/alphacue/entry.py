"""Cost-aware entry selection. No account, document or ticker enters the 9B prompt."""

import hashlib
from collections import Counter
from dataclasses import replace

from .agent import Intent, Predict
from .market import Panel, candidates
from .metrics import paired, summary
from .net_return import Sample, fit, observations, predict, snapshot
from .replay import Account
from .risk import Limits, settings
from .runtime import encode, require

SLOTS = (24, 30)
FIELDS = ("net", "loss", "score", "change", "relative")


def slate(panel: Panel, i: int, model: dict) -> dict[str, list[dict]]:
    """Freeze names at 11:00 and refresh only their observations at 11:30."""
    first = snapshot(panel, i, SLOTS[0])
    codes = candidates(first, [])
    result = {}
    for t in SLOTS:
        rows = first if t == SLOTS[0] else snapshot(panel, i, t)
        result[str(t)] = [
            dict(
                code=c,
                **predict(model, x, i),
                change=x["x"][3] * 10000,
                relative=x["x"][0] * 10000,
            )
            for c in codes
            if (x := rows.get(c))
        ]
    return result


def walk_forward(panel: Panel, start: str, end: str, limits: Limits) -> dict:
    """At decision i, materialize labels through i-2 only, even in memory."""
    begin, last = panel.days.index(start), panel.days.index(end)
    require(begin <= last, "End before start")
    cursor = settings("universe")["history"]
    samples: list[Sample] = []
    frames = {}
    for i in range(begin, last + 1):
        while cursor <= i - 2:
            samples.extend(observations(panel, cursor, limits))
            cursor += 1
        model = fit(samples, i)
        frames[panel.days[i]] = dict(model=model, slate=slate(panel, i, model))
    return frames


def ballot(rows: list[dict]) -> tuple[str, str]:
    """Keep the exact units, precision and Korean template of the measured run."""
    require(1 <= len(rows) <= 5, "Invalid slate size")
    keys = "ABCDE"[: len(rows)]
    lines = [
        key + " " + " ".join(f"{row[field]:.1f}" for field in FIELDS)
        for key, row in zip(keys, rows, strict=True)
    ]
    prompt = (
        "30분 후 비용 차감 수익과 하락 위험을 고려해 한 종목 또는 W(현금)를 고르세요. "
        "단위 bp. 순서: 예상 순수익, 예상 손실규모, 순수익-손실×0.25, 최근 30분 등락, 상대강도, 기업 발표(있을 때).\n"
        + "\n".join(lines)
    )
    return prompt, keys + "W"


def prompt_key(prompt: str, menu: str) -> str:
    return hashlib.sha256(encode([prompt, menu]).encode()).hexdigest()


def vote(rows: list[dict], judge: Predict) -> dict:
    """Map rotated aliases back to securities before taking a strict majority."""
    require(len({x["code"] for x in rows}) == len(rows), "Duplicate candidates")
    votes: list[str | None] = []
    for j in range(min(3, len(rows))):
        order = rows[j:] + rows[:j]
        prompt, menu = ballot(order)
        answer = judge(prompt, menu)
        require(answer in tuple(menu), "Invalid vote. Abort offline run")
        votes.append(None if answer == "W" else order[menu.index(answer)]["code"])
    winner = next((c for c, n in Counter(votes).items() if 2 * n > len(votes)), None)
    return dict(code=winner, votes=votes)


def choose(frames: dict, judge: Predict) -> dict:
    decisions = {}
    for day, frame in frames.items():
        events = {}
        for slot in SLOTS:
            result = vote(frame["slate"][str(slot)], judge)
            events[str(slot)] = result
            if result["code"]:
                break
        decisions[day] = events
    return decisions


def record(frames: dict, judge: Predict) -> dict[str, str]:
    """Record only allowed single-token answers, keyed by the exact prompt and menu."""
    answers: dict[str, str] = {}

    def call(q: str, menu: str) -> str:
        key = prompt_key(q, menu)
        if key not in answers:
            answers[key] = judge(q, menu)
        return answers[key]

    choose(frames, call)
    return answers


def replay_votes(frames: dict, answers: dict[str, str]) -> dict:
    used = set()

    def cached(q: str, menu: str) -> str:
        key = prompt_key(q, menu)
        require(key in answers, "Missing or changed prompt")
        used.add(key)
        return answers[key]

    decisions = choose(frames, cached)
    require(used == set(answers), "Unused answers")
    return decisions


def account(panel: Panel, frames: dict, limits: Limits, decisions: dict | None) -> dict:
    """The no-LLM control differs only in the entry decision."""
    book = Account(limits)

    def policy(t: int, held: str | None = None, entry: float | None = None) -> Intent:
        require(held is None and t in SLOTS, "Unexpected decision")
        rows = frames[day]["slate"][str(t)]
        if decisions is None:
            best = max(rows, key=lambda r: r["score"], default=None)
            code = best["code"] if best and best["score"] > 0 else None
        else:
            code = decisions[day][str(t)]["code"]
        require(code is None or code in {r["code"] for r in rows}, "Outside slate")
        return Intent("BUY", code) if code else Intent("WAIT")

    for day in sorted(frames):
        book.session(panel, panel.days.index(day), policy, exit_mode="30")
    return book.result()


def evaluate(panel: Panel, frames: dict, answers: dict[str, str], limits: Limits) -> dict:
    decisions = replay_votes(frames, answers)
    high = replace(limits, buy_fee=limits.buy_fee + 0.001, sell_fee=limits.sell_fee + 0.001)
    accounts = {}
    stats: dict = {}
    for key, choices in (("agent", decisions), ("control", None)):
        base = account(panel, frames, limits, choices)
        stress = account(panel, frames, high, choices)
        accounts[key] = base
        stats[key] = dict(
            **summary(base),
            stress_net=100 * stress["net"],
            stress_mdd=100 * stress["mdd"],
            stress_open=stress["open"] is not None,
        )
    stats["net_difference_pp"] = stats["agent"]["net"] - stats["control"]["net"]
    stats["median9_difference_pp"] = paired(accounts["agent"], accounts["control"])
    return dict(stats=stats, decisions=decisions, accounts=accounts)
