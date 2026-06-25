"""Inter-annotator agreement on McCarthy's 3 raw judges = the noise ceiling.

If human judges only weakly agree with each other on compositionality, then a crisp
discrete label is the wrong target and a graded score is the honest representation.
Compares the human-human ceiling to the model-vs-consensus numbers from calibrate.py.
No API calls. Run: python pilot/anno_ceiling.py
"""
from __future__ import annotations
import csv
from itertools import combinations
import common as C
from calibrate import spearman, quadratic_weighted_kappa, _tercile, ORD

MCCARTHY = C.PROJECT_DIR / "data" / "external" / "mccarthy2003" / "mccarthy_gs.csv"


def load_judges():
    rows = []
    with open(MCCARTHY) as f:
        for r in csv.DictReader(f):
            js = []
            for k in ("j1", "j2", "j3"):
                v = r[k].strip()
                js.append(float(v) if v else None)
            rows.append(js)
    return rows


def main():
    rows = load_judges()
    print(f"items: {len(rows)}")
    for a, b in combinations(range(3), 2):
        xy = [(r[a], r[b]) for r in rows if r[a] is not None and r[b] is not None]
        xs = [x for x, _ in xy]
        ys = [y for _, y in xy]
        sp = spearman(xs, ys)
        tg = [ORD[_tercile(x)] for x in xs]
        tp = [ORD[_tercile(y)] for y in ys]
        exact = sum(p == q for p, q in zip(tg, tp)) / len(tg)
        kap = quadratic_weighted_kappa(tg, tp)
        print(f"  j{a+1}-j{b+1}  n={len(xy):3d}  spearman={sp:.3f}  "
              f"tercile-exact={exact:.0%}  qwκ={kap:.3f}")

    # one judge vs the mean of the other two (closest analogue to model-vs-consensus)
    print("\n  each judge vs mean(other two):")
    sps, exs, kps = [], [], []
    for a in range(3):
        others = [j for j in range(3) if j != a]
        xy = [(r[a], (r[others[0]] + r[others[1]]) / 2)
              for r in rows if all(r[j] is not None for j in range(3))]
        xs = [x for x, _ in xy]
        ys = [y for _, y in xy]
        sp = spearman(xs, ys)
        tg = [ORD[_tercile(x)] for x in xs]
        tp = [ORD[_tercile(y)] for y in ys]
        exact = sum(p == q for p, q in zip(tg, tp)) / len(tg)
        kap = quadratic_weighted_kappa(tg, tp)
        sps.append(sp); exs.append(exact); kps.append(kap)
        print(f"  j{a+1} vs mean(others) n={len(xy)}  spearman={sp:.3f}  "
              f"tercile-exact={exact:.0%}  qwκ={kap:.3f}")
    print(f"\n  AVG human-vs-consensus: spearman={sum(sps)/3:.3f}  "
          f"tercile-exact={sum(exs)/3:.0%}  qwκ={sum(kps)/3:.3f}")
    print("  (compare model decomposed vs McCarthy mean: spearman≈0.66, "
          "3-way acc 60%, qwκ 0.63)")


if __name__ == "__main__":
    main()
