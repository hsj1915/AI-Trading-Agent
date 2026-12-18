"""A03 offline replay, paired diagnostics and audit. No external requests."""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import datetime
import json
import re
import sys
from collections import Counter

from ownership import ROOT, check, owned
from research import dump, project_digest, digest, save, KST


def paths(name):
    check()
    if not re.fullmatch("[a-zA-Z0-9_-]+", name):
        raise ValueError("Invalid experiment name")
    p = owned(ROOT/"artifacts/experiments"/name)
    model = owned(ROOT/"artifacts/models"/(name+".json"))
    check(model=model)
    return p, model


def load(path):
    return json.loads(owned(path).read_text(encoding="utf8"))


def confirm(files):
    for file, expected in files.items():
        if digest(owned(ROOT/file)) != expected:
            raise ValueError("Changed input: "+file)


def source_records():
    files = project_digest()
    for edition in ("A01", "A02"):
        p, _ = paths(edition)
        confirm(load(p/"before.json")["files"])
        confirm(load(p/"checksums.json"))
        for f in ("decisions.json", "summary.json", "checksums.json"):
            files[str((p/f).relative_to(ROOT))] = digest(p/f)
    spec = ROOT/"config/A03.md"
    if digest(spec) != spec.with_suffix(".sha256").read_text().strip().lower():
        raise ValueError("Protocol drift")
    files["config/A03.md"] = digest(spec)
    return files


def add_controls(m, replay):
    # Only A02 archived decisions enter the comparator books, never the training sets.
    previous = load(paths("A02")[0]/"decisions.json")
    plans = replay[0]
    assert [m.days[i] for i in plans["Q"]] == [row["day"] for row in previous]
    for i, row in zip(plans["Q"], previous):
        assert plans["Q"][i] == row["Q"] and plans["D"][i] == row["D"]
        for policy in ("FT", "PRE", "SCR"):
            plans[policy][i] = row[policy]


def diagnostic(m, replay, trace, windows):
    from src.action_policy import POLICIES, payoff
    from src.evaluation import paired
    import numpy as np

    plans, books = replay[:2]
    names = [*POLICIES, "Q", "D", "FT", "F", "T"]
    values = {a: [r["net"] for r in windows if r["horizon"] == "9" and r["model"] == a]
              for a in names}
    comparisons = {a+"-"+b:paired(values[a], values[b]) for a in POLICIES
                   for b in names if a != b}
    effects, decisions = {}, []
    for a in POLICIES:
        for d in trace:
            if not "20260401" <= d["day"] < m.days[-1]:
                continue
            i = m.days.index(d["day"])
            def ret(c):
                return payoff(m, i, c, books[i][c]["p"]) if c else 0.
            code = d[a]["code"]
            q = d["Q"]
            net, base = ret(code), ret(q)
            gap = net-base if net is not None and base is not None else None
            decisions.append(dict(day=d["day"], model=a, action=d[a]["action"],
                                  picked=code, Q=q, upstream=d["arm"], FT=plans["FT"][i],
                                  D=d["D"], net_pp=net, Q_pp=base, gap_pp=gap))
        rows = [r for r in decisions if r["model"] == a]
        def summarize(sub):
            gaps = [r["gap_pp"] for r in sub if r["gap_pp"] is not None]
            return dict(n=len(sub), known=len(gaps), better=sum(x>0 for x in gaps),
                        worse=sum(x<0 for x in gaps),
                        mean_gap_pp=np.mean(gaps) if gaps else None)
        gated = [r for r in rows if r["upstream"]=="cash" and r["picked"]]
        outcomes = [r["net_pp"] for r in gated if r["net_pp"] is not None]
        effects[a] = dict(actions=dict(Counter(r["action"] for r in rows)),
            vs_Q={act:summarize([r for r in rows if r["action"]==act and r["picked"]!=r["Q"]])
                  for act in ("HOLD", "SWITCH")},
            previously_blocked=dict(n=len(gated), known=len(outcomes), wins=sum(x>0 for x in outcomes),
                losses=sum(x<0 for x in outcomes), mean_pp=np.mean(outcomes) if outcomes else None))
    return dict(comparisons=comparisons, effects=effects), decisions


def score(m, replay, trace):
    from src.evaluation import evaluate
    add_controls(m, replay)
    data, windows, ledger, equity, _ = evaluate(m, replay)
    for name in ("A01","A02"):
        old = load(paths(name)[0]/"summary.json")["results"]
        assert all(data["results"][a] == z for a,z in old.items()), name
    extra, changes = diagnostic(m, replay, trace, windows)
    summary = dict(days=data["days"], sessions=data["sessions"], results=data["results"], **extra)
    return summary, dict(windows=windows, ledger=ledger, equity=equity, signals=changes)


def run(name):
    path, model = paths(name)
    if path.exists() or model.exists():
        raise FileExistsError(name)
    inputs = source_records()
    from src.agent import walk
    from src.market_data import Market
    from src.action_policy import COLUMNS, run_policies
    path.mkdir()
    dump(path/"before.json", dict(time=datetime.datetime.now(KST).isoformat(), files=inputs))
    m = Market()
    replay = walk(m)
    folds, trace = run_policies(m, replay)
    dump(model, dict(columns=COLUMNS+["intercept"], folds=folds))
    dump(path/"decisions.json", trace)
    dump(path/"freeze.json", dict(decisions=digest(path/"decisions.json"), model=digest(model)))
    summary, tables = score(m, replay, trace)
    for table, rows in tables.items():
        save(path/(table+".csv"), rows)
    dump(path/"summary.json", summary)
    dump(path/"checksums.json", {str(p.relative_to(ROOT)):digest(p) for p in [*path.iterdir(),model]})
    print(name, len(folds), "fits per policy,",len(trace),"decision dates. A01 and A02 matched.")


def verify(name):
    path, model = paths(name)
    confirm(load(path/"before.json")["files"])
    confirm(load(path/"checksums.json"))
    from src.agent import walk
    from src.market_data import Market
    from src.action_policy import run_policies
    from collect import read
    folds = load(model)["folds"]
    trace = load(path/"decisions.json")
    m = Market()
    replay = walk(m)
    assert run_policies(m, replay) == (folds, trace)
    summary, tables = score(m, replay, trace)
    assert summary == load(path/"summary.json")
    for table, rows in tables.items():
        stored = read(path/(table+".csv"))
        assert len(stored)==len(rows)
        for r, original in zip(stored, rows):
            assert r == {k:("" if v is None else str(v)) for k,v in original.items()}
    # Independent cash and quantity check against the original proposals.
    for a in ("LTR","EV"):
        cash, stock = 10_000_000., 0
        for row in tables["ledger"]:
            if row["model"] != a:
                continue
            q, price = row["qty"], row["px"]
            if row["side"] in ("buy", "unfilled"):
                assert stock == 0 and q*price <= cash*.45 and row["hour"]==12
                assert row["code"] == replay[0][a][m.days.index(row["day"])]
                cash -= q*price*1.0005
                stock += q
            else:
                assert row["hour"] in (11,14)
                cash += q*price*.9975
                stock -= q
            assert stock == row["remaining"] and stock>=0 and abs(row["cash"]-cash)<.001
    print("PASS regenerated weights, signals, account, all tables and baselines", flush=True)
    for date in ("20261126", "20260409"):
        for daily in m.daily.values():
            for k in list(daily):
                if k >= date:
                    del daily[k]
        for hourly in m.hourly.values():
            for k in list(hourly):
                if k > (date,10):
                    del hourly[k]
        partial = walk(m,until=m.days.index(date))
        ck, prior = run_policies(m, partial)
        assert ck == {d:w for d,w in folds.items() if d <= date}
        assert prior == [u for u in trace if u["day"] <= date]
        print("PASS future deletion", date, len(prior), "dates",len(ck),"fits", flush=True)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Run without -O to enforce audit checks")
    {"run":run, "verify":verify}[sys.argv[1]](sys.argv[2])
