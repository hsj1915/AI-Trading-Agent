"""Rebuild folds and verify invariance to deleting all later prices."""
from ownership import ROOT, check, owned
import re, sys, json
from transfer import transfer, Market, walk, digest, evaluate, diagnostics


def verify(name):
    check()
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", name):
        raise ValueError(name)
    path = owned(ROOT/"artifacts/experiments"/name)
    model = owned(ROOT/"artifacts/models"/(name+".json"))
    check(model=model)
    for manifest in [json.loads((path/"before.json").read_text())["files"],
                     json.loads((path/"checksums.json").read_text())]:
        for file, expected in manifest.items():
            assert digest(owned(ROOT/file)) == expected, file
    results = json.loads((path/"summary.json").read_text())
    reference = json.loads((ROOT/"artifacts/experiments/A01/summary.json").read_text())["results"]
    for key, stats in reference.items():
        assert results["results"][key] == stats, key
    m = Market()
    r = walk(m)
    folds, trace = transfer(m,r)
    assert json.loads(model.read_text())["folds"] == folds
    assert json.loads((path/"decisions.json").read_text()) == trace
    data, windows, *_ = evaluate(m,r)
    further, _ = diagnostics(m,r,trace,windows)
    assert results == dict(results=data["results"],**further)
    day = "20260409"
    for ds in m.daily.values():
        for k in list(ds):
            if k >= day:
                del ds[k]
    for ds in m.hourly.values():
        for k in list(ds):
            if k > (day,10):
                del ds[k]
    earlier, prior = transfer(m,walk(m,until=m.days.index(day)))
    assert earlier == {k:v for k,v in folds.items() if k<=day}
    assert prior == [v for v in trace if v["day"]<=day]
    print("PASS A01 controls, hashes, refits",len(folds),"all decisions",len(trace),
          "summary, future deletion decisions",len(prior))


if __name__=="__main__":
    verify(sys.argv[1])
