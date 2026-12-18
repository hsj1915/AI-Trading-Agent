"""A02. A small CPU neural net and a controlled transfer-learning experiment."""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
from ownership import ROOT, owned, check
import datetime, sys, re, json
from research import dump, project_digest, digest, save, KST
import numpy as np
from src.training import FEATURES
from src.simulation import example
from src.agent import walk
from src.evaluation import evaluate, paired
from src.market_data import Market

COLUMNS = FEATURES + ["hour", "log_rvol", "trend5", "vol10", "peer_breadth", "peer_median"]
MODES = ("PRE", "FT", "SCR")


def row(t, state):
    return state + [t["r"], np.log(t["rv"]), t["r5"], t["vol"], t["breadth"], t["peer"]]


def initialize():
    rng = np.random.default_rng(1915)
    return [rng.normal(size=(12,12))/np.sqrt(12), np.zeros(12),
            rng.normal(size=12)*np.sqrt(2/13), np.zeros(1)]


def forward(w, x):
    h = np.tanh(x @ w[0] + w[1])
    return h, h @ w[2] + w[3]


def gradients(w, x, y):
    h, pred = forward(w, x)
    d = 2 * (pred - y) / len(y)
    dz = (d[:, None] * w[2]) * (1 - h**2)
    return [x.T @ dz, dz.sum(0), h.T @ d, np.array([d.sum()])]


def train(initial, x, y, epochs, lr):
    w = [p.copy() for p in initial]
    m = [np.zeros_like(p) for p in w]
    v = [np.zeros_like(p) for p in w]
    rng = np.random.default_rng(1915)
    step = 0
    for _ in range(epochs):
        perm = rng.permutation(len(y))
        for start in range(0, len(y), 256):
            ix = perm[start:start+256]
            step += 1
            for j, g in enumerate(gradients(w, x[ix], y[ix])):
                m[j] = .9*m[j] + .1*g
                v[j] = .999*v[j] + .001*g*g
                w[j] -= lr * (m[j]/(1-.9**step)) / (np.sqrt(v[j]/(1-.999**step)) + 1e-8)
    assert all(np.isfinite(p).all() for p in w)
    return w


def fit_fold(history, i):
    def mature(rows):
        a = np.array([r for r in rows if r[0] <= i-3])
        assert len(a) > 100 and a[:,0].max() <= i-3
        return a[:,1:-1], a[:,-1], int(a[:,0].max())
    x, y, last1 = mature(history[0])
    z, target, last2 = mature(history[1])
    mean, sd = x.mean(0), np.maximum(x.std(0), 1e-8)
    def scale(a):
        return np.clip((a-mean)/sd, -5, 5)
    initial = initialize()
    pre = train(initial, scale(x), y, 6, .003)
    ft = train(pre, scale(z), target, 8, .001)
    scr = train(initial, scale(z), target, 8, .001)
    weights = dict(PRE=pre, FT=ft, SCR=scr)
    record = dict(background=len(y), candidates=len(target), last_label=max(last1,last2),
                  mean=mean.tolist(), sd=sd.tolist(),
                  weights={k:[a.tolist() for a in w] for k,w in weights.items()})
    return record


def forecast(record, x, mode):
    z = np.clip((np.asarray(x)-record["mean"])/record["sd"], -5, 5)
    return float(forward([np.asarray(v) for v in record["weights"][mode]], z)[1].item())


def choose(base, alt, estimates):
    if base not in estimates:
        return ""
    codes = [base] + ([alt] if alt in estimates else [])
    best = max(codes, key=estimates.get)
    return best if estimates[best] > 0 else ""


def transfer(m, r):
    plans, books, logs, ck, _, decisions, _ = r
    history = ([], [])
    folds, trace = {}, []
    lookup = {d["day"]:d for d in decisions}
    # At refit i, the newest trade seen was proposed i-4 and closed by i-3.
    for i in range(24, max(logs)+1):
        j = i-4
        cross, state = m.snapshot(j)
        menu = books[j]
        assert set(menu).issubset(cross)
        for c, t in cross.items():
            in_pool = c in menu
            if in_pool and len(menu[c]["simids"]) != 24:
                continue
            y, _ = example(m, j, c, t["p"])
            if y is not None:
                history[int(in_pool)].append([j+1, *row(t,state), 100*y])
        day = m.days[i]
        if day not in lookup:
            continue
        if day in ck:
            rec = folds[day] = fit_fold(history, i)
            assert rec["candidates"] == ck[day]["stock"]["n"]
        d = lookup[day]
        rec = folds[d["model"]]
        assert rec["last_label"] <= i-3
        item = dict(day=day, model=d["model"], arm=d["arm"], base=d["base"],
                    alternative=d["alternative"], Q=d["Q"], D=d["D"], forecasts={})
        for mode in MODES:
            pred = {c:forecast(rec, row(t, logs[i]["state"]), mode)
                    for c,t in books[i].items() if len(t["simids"])==24}
            item["forecasts"][mode] = pred
            item[mode] = plans[mode][i] = choose(d["base"], d["alternative"], pred)
        trace.append(item)
    return folds, trace


def diagnostics(m, r, trace, windows):
    _, books, _, _, _, _, _ = r
    names = (*MODES,"Q","D")
    series = {k:[w["net"] for w in windows if w["model"]==k and w["horizon"]=="9"] for k in names}
    comp = {"FT-"+b:paired(series["FT"], series[b]) for b in names if b!="FT"}
    pred_errors = {a:[] for a in MODES}
    changes = []
    for d in trace:
        i = m.days.index(d["day"])
        if d["day"] < "20260401" or i+1 >= len(m.days):
            continue
        for c in d["forecasts"]["PRE"]:
            y, _ = example(m,i,c,books[i][c]["p"])
            if y is not None:
                for a in MODES:
                    pred_errors[a].append(d["forecasts"][a][c]-100*y)
        if d["FT"] != d["PRE"]:
            a,b = d["FT"],d["PRE"]
            def pnl(c):
                return example(m,i,c,books[i][c]["p"])[0] if c else 0.
            changes.append(dict(day=d["day"],pre=b,ft=a,pre_net=pnl(b),ft_net=pnl(a)))
    return dict(contrasts=comp, candidate_n=len(pred_errors["FT"]),
                rmse_pp={a:np.sqrt(np.mean(np.square(v))) for a,v in pred_errors.items()},
                changed=len(changes)), changes


def run(name):
    check()
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", name):
        raise ValueError(name)
    path = owned(ROOT/"artifacts/experiments"/name)
    model = owned(ROOT/"artifacts/models"/(name+".json"))
    check(model=model)
    if path.exists() or model.exists():
        raise FileExistsError(name)
    protocol = ROOT/"config/A02.md"
    assert digest(protocol) == protocol.with_suffix(".sha256").read_text().strip().lower()
    for f,h in json.loads((ROOT/"artifacts/experiments/A01/before.json").read_text())["files"].items():
        assert digest(owned(ROOT/f))==h
    path.mkdir()
    dump(path/"before.json", dict(time=datetime.datetime.now(KST).isoformat(),
         files={**project_digest(),"config/A02.md":digest(protocol)}))
    m = Market()
    r = walk(m)
    folds,trace = transfer(m, r)
    dump(model, dict(columns=COLUMNS, folds=folds))
    dump(path/"decisions.json", trace)
    dump(path/"freeze.json", dict(decisions=digest(path/"decisions.json"), model=digest(model)))
    data, windows, ledger, curve, _ = evaluate(m,r)
    further, changes = diagnostics(m,r,trace,windows)
    for key, rows in [("windows",windows),("ledger",ledger),("equity",curve),("changes",changes)]:
        if rows:
            save(path/(key+".csv"), rows)
    dump(path/"summary.json",dict(results=data["results"], **further))
    dump(path/"checksums.json",{str(p.relative_to(ROOT)):digest(p) for p in [*path.iterdir(),model]})
    print("Completed", name, len(folds), "folds",len(trace),"predictions")


if __name__=="__main__":
    run(sys.argv[1])
