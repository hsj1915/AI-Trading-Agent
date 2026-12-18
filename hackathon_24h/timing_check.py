"""Post-hoc timing diagnostic. Rotations use future weights and are NOT tradable paths."""
from actions import paths, load, confirm
import sys


def check_timing(name):
    path,_ = paths(name)
    confirm(load(path/"before.json")["files"])
    confirm(load(path/"checksums.json"))
    from src.regime import roll
    from src.regime.replay import simulate
    from src.market_data import Market
    from src.evaluation import paired
    from collect import read
    import numpy as np

    m = Market()
    _,trace,books,plans,weights = roll(m)
    assert trace == load(path/"decisions.json")
    start = m.days.index("20260401")
    end = m.days.index("20261217")
    windows = read(path/"windows.csv")
    def recorded(k):
        return [float(r["net"]) for r in windows if r["model"]==k and r["horizon"]=="9"]
    for k in ("D","FT","LTR","EV"):
        print("R vs",k,paired(recorded("R"),recorded(k)))
    for k in ("R","SR"):
        # Preserve the arm, its assigned ticker, and every requested weight in the distribution.
        days = [i for i in range(start,end) if plans[k][i]]
        def replay(schedule):
            vals = [simulate(m,plans[k],books,schedule,j,j+8)["net"] for j in range(start,end-7)]
            return np.array([np.median(vals),np.mean(vals),np.quantile(vals,.1)])
        original = replay(weights[k])
        assert np.isclose(original[0],np.median(recorded(k)))
        shifted = []
        for lag in range(1,len(days)):
            permuted = {j:weights[k][days[pos-lag]] for pos,j in enumerate(days)}
            shifted.append(replay(permuted))
        results = np.array(shifted)
        print(k,"9d median, mean, p10")
        print("actual",original,"rotations",len(shifted),"rotation medians",np.median(results,axis=0))
        print("rotations >= actual",(results>=original).sum(axis=0))


if __name__=="__main__":
    check_timing(sys.argv[1])
