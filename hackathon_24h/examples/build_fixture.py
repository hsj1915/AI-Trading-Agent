"""Build an offline, non-investable snapshot with no external dependencies beyond NumPy."""

import csv
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from alphacue.market import synthetic
from alphacue.runtime import ROOT, owned


def main() -> None:
    p = synthetic()
    folder = owned(ROOT / "data")
    folder.mkdir(exist_ok=True)
    days = [
        (date(2027, 1, 4) + timedelta(days=n + 2 * (n // 5))).strftime("%Y%m%d") for n in range(43)
    ]
    with owned(folder / "fixture.npz").open("xb") as f:
        b = np.concatenate([p.bars, p.bars[:21]])
        b[..., 4] *= 4
        np.savez(f, bars=b, codes=p.codes, days=days, sectors=p.sectors)
    with owned(folder / "fixture.csv").open("x", encoding="utf8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["code", "doc_id", "published", "received", "kind", "text", "family"])
        w.writerow(
            [
                "S01",
                "fixture1",
                days[31],
                days[31],
                "sales",
                "매출액 | 당해실적 | 1,200 | 900 |",
                "group1",
            ]
        )
    with owned(folder / "labels.csv").open("xb") as f:
        f.write(owned(Path(__file__).absolute().with_name("labels.csv")).read_bytes())
    print("Synthetic evaluation start", days[32])


if __name__ == "__main__":
    main()
