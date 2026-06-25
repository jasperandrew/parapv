"""Is particle_function (spatial/aspectual/idiomatic) an independent carve of the particle's
usage space, or just a relabel of overall compositionality (comp/partial/non)?

Two tests on the cached typology ratings (no API):
  1. Same particle lexeme -> multiple functions? If a relabel of comp, the particle would not
     itself split; if a real usage carve, one particle ("out","up") takes different functions.
  2. Per-function spread of McCarthy's graded OVERALL compositionality. If each function is a
     tight band on the comp scale -> derivation-like. If aspectual overlaps spatial AND
     idiomatic with wide spread -> it's carrying info orthogonal to the comp degree.
"""
from __future__ import annotations
import csv, json, statistics as st
from collections import defaultdict
import common as C
from calibrate import spearman

RATINGS = C.RESULTS_TYPOLOGY / "typology_ratings_type.jsonl"
MCC = C.PROJECT_DIR / "data" / "external" / "mccarthy2003" / "mccarthy_gs.csv"
PF_ORD = {"idiomatic": 0, "aspectual-completive": 1, "spatial-directional": 2}

rats = [json.loads(l) for l in RATINGS.read_text().splitlines() if l.strip()]
rats = [r for r in rats if r.get("particle_function") in PF_ORD]

mcc = {}
with open(MCC) as f:
    for row in csv.DictReader(f):
        mcc[f'{row["verb"]} {row["particle"]}'] = float(row["mean_comp"])

# Test 1: particle lexeme -> set of functions
by_part = defaultdict(set)
examples = defaultdict(lambda: defaultdict(list))
for r in rats:
    by_part[r["particle"]].add(r["particle_function"])
    examples[r["particle"]][r["particle_function"]].append(r["pv"])
multi = {p: fs for p, fs in by_part.items() if len(fs) >= 2}
print(f"Test 1 — same particle, multiple functions:")
print(f"  {len(multi)}/{len(by_part)} particle lexemes take >=2 functions.")
for p in sorted(multi, key=lambda p: -len(by_part[p]))[:6]:
    bits = []
    for fn in ("spatial-directional", "aspectual-completive", "idiomatic"):
        ex = examples[p][fn]
        if ex:
            bits.append(f"{fn.split('-')[0]}={ex[0]}" + (f"(+{len(ex)-1})" if len(ex) > 1 else ""))
    print(f"    '{p}': " + "  ".join(bits))

# Test 2: per-function distribution of OVERALL (McCarthy) compositionality
print(f"\nTest 2 — McCarthy overall comp (0-10) by particle_function:")
joined = [(r, mcc[r["pv"]]) for r in rats if r["pv"] in mcc]
for fn in ("spatial-directional", "aspectual-completive", "idiomatic"):
    vals = [m for r, m in joined if r["particle_function"] == fn]
    if vals:
        print(f"  {fn:20s} n={len(vals):3d}  mean={st.mean(vals):.2f}  "
              f"sd={(st.pstdev(vals)):.2f}  range=[{min(vals):.1f},{max(vals):.1f}]")
sp = spearman([float(PF_ORD[r["particle_function"]]) for r, _ in joined],
              [m for _, m in joined])
print(f"  spearman(particle_function, overall comp) = {sp:.3f}  "
      f"(verb_contribution↔overall would be the comparison)")
