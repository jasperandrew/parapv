"""Phase 2 — calibration: does the model's compositionality judgment match human gold?

One script, two subcommands:

  python pilot/calibration.py calibrate                      # holistic (LLM calls)
  python pilot/calibration.py calibrate --mode decomposed    # decomposed (LLM calls)
  python pilot/calibration.py calibrate --mode decomposed --score   # re-score cache, no API
  python pilot/calibration.py ceiling                        # human inter-annotator ceiling (no API)

`calibrate` rates the classic-gold PVs on a 3-way compositionality scale and scores them
against independent human gold (Bannard majority + McCarthy graded mean) — the circularity
check before trusting model-generated compositionality at scale. Two elicitation MODES:
holistic (one overall judgment) vs decomposed (per-part verb/particle literal -> derived 3-way,
mirroring how Bannard's gold was built). `ceiling` computes McCarthy's human-human agreement
(the noise ceiling the model is benchmarked against).

This module also exports the shared metric helpers (spearman, quadratic_weighted_kappa,
_tercile, ORD, SCALE) + gold loaders used by typology.py / corpus.py / bannard_replicate.py.

No lexical examples appear in any prompt, so no gold labels leak. Ratings are cached/resumable.
"""
from __future__ import annotations

import argparse
import csv
import json
from itertools import combinations

import common as C
import llm

GOLD_DIR = C.PROJECT_DIR / "data" / "external"
MCCARTHY = GOLD_DIR / "mccarthy2003" / "mccarthy_gs.csv"
BANNARD = GOLD_DIR / "bannard2003" / "bannard_table1.csv"

# 3-way scale, ordered low->high compositionality. Ordinal codes for correlation/kappa.
SCALE = ["non-compositional", "partially-compositional", "compositional"]
ORD = {label: i for i, label in enumerate(SCALE)}


# --------------------------------------------------------------------------- #
# elicitation modes
# --------------------------------------------------------------------------- #
HOLISTIC_SYSTEM = (
    "You are a linguist rating English phrasal verbs for SEMANTIC COMPOSITIONALITY: "
    "how predictable the phrasal verb's overall meaning is from the literal meanings of "
    "its verb and its particle, judged for the verb's most typical/dominant sense. "
    "Use this 3-point scale:\n"
    "- compositional: both the verb and the particle keep their literal meanings; the whole "
    "is transparently their sum.\n"
    "- partially-compositional: one element stays literal but the other contributes a "
    "non-literal, aspectual, or merely conventional shade, so the meaning is only partly "
    "predictable from the parts.\n"
    "- non-compositional: idiomatic; the meaning cannot be derived from the verb or the "
    "particle.\n"
    "Reply only with JSON."
)
HOLISTIC_SCHEMA = {
    "type": "object",
    "properties": {"rating": {"enum": SCALE}, "reason": {"type": "string"}},
    "required": ["rating", "reason"],
    "additionalProperties": False,
}

DECOMP_SYSTEM = (
    "You are a linguist analyzing English phrasal verbs, for the verb's most typical/dominant "
    "sense. Make two INDEPENDENT yes/no judgments — do not hedge to a middle:\n"
    "- verb_literal: does the VERB keep its own ordinary literal meaning in this phrasal "
    "verb? (true) or is the verb's contribution idiomatic/figurative? (false)\n"
    "- particle_literal: does the PARTICLE keep a literal spatial/directional meaning? "
    "(true) or is it purely aspectual, conventional, or idiomatic? (false)\n"
    "Reply only with JSON."
)
DECOMP_SCHEMA = {
    "type": "object",
    "properties": {
        "verb_literal": {"type": "boolean"},
        "particle_literal": {"type": "boolean"},
        "reason": {"type": "string"},
    },
    "required": ["verb_literal", "particle_literal", "reason"],
    "additionalProperties": False,
}


def holistic_prompt(verb, particle):
    return (f'Rate the phrasal verb "{verb} {particle}" (verb = "{verb}", particle = '
            f'"{particle}") on the 3-point compositionality scale. Give a one-clause reason.')


def holistic_derive(out):
    return out["rating"], {"reason": out.get("reason", "")}


def decomp_prompt(verb, particle):
    return (f'Phrasal verb: "{verb} {particle}" (verb = "{verb}", particle = "{particle}"). '
            "Judge verb_literal and particle_literal independently, with a one-clause reason.")


def decomp_derive(out):
    n = int(bool(out["verb_literal"])) + int(bool(out["particle_literal"]))
    rating = {2: "compositional", 1: "partially-compositional", 0: "non-compositional"}[n]
    return rating, {"verb_literal": out["verb_literal"],
                    "particle_literal": out["particle_literal"],
                    "reason": out.get("reason", "")}


MODES = {
    "holistic": (HOLISTIC_SYSTEM, HOLISTIC_SCHEMA, holistic_prompt, holistic_derive),
    "decomposed": (DECOMP_SYSTEM, DECOMP_SCHEMA, decomp_prompt, decomp_derive),
}


# --------------------------------------------------------------------------- #
# gold loaders -> {pv: {"verb","particle","gold3": <SCALE label>, "cont": float|None}}
# --------------------------------------------------------------------------- #
def _tercile(mean_0_10: float) -> str:
    if mean_0_10 < 10 / 3:
        return "non-compositional"
    if mean_0_10 <= 20 / 3:
        return "partially-compositional"
    return "compositional"


def load_mccarthy() -> dict:
    out = {}
    with open(MCCARTHY) as f:
        for row in csv.DictReader(f):
            v, p, mean = row["verb"], row["particle"], float(row["mean_comp"])
            out[f"{v} {p}"] = {"verb": v, "particle": p,
                               "gold3": _tercile(mean), "cont": mean}
    return out


def _bannard_3way(majority: str) -> str:
    if majority == "fully-compositional":
        return "compositional"
    if majority == "non-compositional":
        return "non-compositional"
    return "partially-compositional"  # particle-only / verb-only


def load_bannard() -> dict:
    out = {}
    with open(BANNARD) as f:
        for row in csv.DictReader(f):
            v, p = row["verb"], row["particle"]
            out[f"{v} {p}"] = {"verb": v, "particle": p,
                               "gold3": _bannard_3way(row["majority"]), "cont": None}
    return out


# --------------------------------------------------------------------------- #
# metrics (no scipy: rank corr + quadratic-weighted kappa implemented inline)
# --------------------------------------------------------------------------- #
def _ranks(xs):
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    ranks = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        avg = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def _pearson(xs, ys):
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = sum((x - mx) ** 2 for x in xs) ** 0.5
    dy = sum((y - my) ** 2 for y in ys) ** 0.5
    return num / (dx * dy) if dx and dy else float("nan")


def spearman(xs, ys):
    return _pearson(_ranks(xs), _ranks(ys))


def quadratic_weighted_kappa(gold, pred, k=3):
    O = [[0] * k for _ in range(k)]
    for g, p in zip(gold, pred):
        O[g][p] += 1
    n = len(gold)
    gh = [sum(O[i]) for i in range(k)]
    ph = [sum(O[i][j] for i in range(k)) for j in range(k)]
    W = [[((i - j) ** 2) / ((k - 1) ** 2) for j in range(k)] for i in range(k)]
    num = sum(W[i][j] * O[i][j] for i in range(k) for j in range(k))
    den = sum(W[i][j] * gh[i] * ph[j] / n for i in range(k) for j in range(k))
    return 1 - num / den if den else float("nan")


def score_set(gold: dict, ratings: dict) -> dict:
    rows = [(pv, g, ratings[pv]) for pv, g in gold.items() if pv in ratings]
    g3 = [ORD[g["gold3"]] for _, g, _ in rows]
    p3 = [ORD[r["rating"]] for _, _, r in rows]
    n = len(rows)
    acc = sum(a == b for a, b in zip(g3, p3)) / n if n else float("nan")
    adj = sum(abs(a - b) <= 1 for a, b in zip(g3, p3)) / n if n else float("nan")
    conf = [[0] * 3 for _ in range(3)]
    for a, b in zip(g3, p3):
        conf[a][b] += 1
    pred_marg = {SCALE[j]: sum(conf[i][j] for i in range(3)) for j in range(3)}
    gold_marg = {SCALE[i]: sum(conf[i]) for i in range(3)}
    res = {
        "n": n,
        "exact_acc_3way": round(acc, 3),
        "within_one_acc": round(adj, 3),
        "quadratic_weighted_kappa": round(quadratic_weighted_kappa(g3, p3), 3),
        "spearman_ordinal": round(spearman([float(x) for x in g3],
                                           [float(x) for x in p3]), 3),
        "gold_marginals": gold_marg,
        "pred_marginals": pred_marg,
        "confusion_gold_rows_pred_cols": {"labels": SCALE, "matrix": conf},
    }
    cont = [(g["cont"], ORD[r["rating"]]) for _, g, r in rows if g["cont"] is not None]
    if cont:
        res["spearman_vs_continuous"] = round(
            spearman([c for c, _ in cont], [float(p) for _, p in cont]), 3)
    res["disagreements"] = [
        {"pv": pv, "gold": g["gold3"], "pred": r["rating"], "cont": g["cont"],
         **{kk: r[kk] for kk in ("verb_literal", "particle_literal") if kk in r},
         "reason": r.get("reason", "")}
        for pv, g, r in rows if g["gold3"] != r["rating"]
    ]
    return res


def load_cache(path):
    cache = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                cache[r["pv"]] = r
    return cache


# --------------------------------------------------------------------------- #
# subcommand: calibrate
# --------------------------------------------------------------------------- #
def run_calibrate(mode: str = "holistic", score_only: bool = False):
    if mode not in MODES:
        raise SystemExit(f"--mode must be one of {list(MODES)}")
    system, schema, build_prompt, derive = MODES[mode]
    ratings_path = C.RESULTS_CALIB / f"calibration_ratings_{mode}.jsonl"
    metrics_path = C.RESULTS_CALIB / f"calibration_metrics_{mode}.json"

    C.RESULTS_CALIB.mkdir(parents=True, exist_ok=True)
    model = C.load_config()["probe"]["model"]
    mcc, ban = load_mccarthy(), load_bannard()
    universe = {**mcc, **ban}
    cache = load_cache(ratings_path)

    if not score_only:
        todo = [pv for pv in universe if pv not in cache]
        print(f"[{mode}] rating {len(todo)} new PVs (cached {len(cache)}); model={model}")
        with open(ratings_path, "a") as fh:
            for i, pv in enumerate(todo, 1):
                v, p = universe[pv]["verb"], universe[pv]["particle"]
                try:
                    out = llm.query_json(system, build_prompt(v, p), schema, model=model)
                    rating, extra = derive(out)
                except Exception as e:
                    rating, extra = "ERROR", {"reason": str(e)[:200]}
                rec = {"pv": pv, "verb": v, "particle": p, "rating": rating, **extra}
                fh.write(json.dumps(rec) + "\n")
                fh.flush()
                cache[pv] = rec
                print(f"  [{i}/{len(todo)}] {pv:18s} -> {rating}")

    rated = {pv: r for pv, r in cache.items() if r["rating"] in ORD}
    metrics = {"mode": mode, "model": model, "scale": SCALE,
               "bannard": score_set(ban, rated), "mccarthy": score_set(mcc, rated)}
    metrics_path.write_text(json.dumps(metrics, indent=2))

    print(f"\n=== mode={mode} ===")
    for name in ("bannard", "mccarthy"):
        m = metrics[name]
        print(f"\n== {name} (n={m['n']}) ==")
        print(f"  exact 3-way acc        : {m['exact_acc_3way']:.0%}")
        print(f"  quadratic weighted κ   : {m['quadratic_weighted_kappa']}")
        print(f"  spearman (ordinal)     : {m['spearman_ordinal']}")
        if "spearman_vs_continuous" in m:
            print(f"  spearman vs 0-10 gold  : {m['spearman_vs_continuous']}")
        print(f"  gold marginals         : {m['gold_marginals']}")
        print(f"  pred marginals         : {m['pred_marginals']}")
    print(f"\nwrote {metrics_path}")


# --------------------------------------------------------------------------- #
# subcommand: ceiling  (McCarthy's 3 raw judges -> human noise ceiling, no API)
# --------------------------------------------------------------------------- #
def _load_judges():
    rows = []
    with open(MCCARTHY) as f:
        for r in csv.DictReader(f):
            js = []
            for k in ("j1", "j2", "j3"):
                v = r[k].strip()
                js.append(float(v) if v else None)
            rows.append(js)
    return rows


def run_ceiling():
    rows = _load_judges()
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


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description="Phase-2 calibration vs human gold.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    pc = sub.add_parser("calibrate", help="rate classic-gold PVs 3-way + score vs gold")
    pc.add_argument("--mode", choices=list(MODES), default="holistic")
    pc.add_argument("--score", action="store_true", help="re-score cache, no API calls")
    sub.add_parser("ceiling", help="McCarthy human inter-annotator ceiling (no API)")
    args = ap.parse_args()

    if args.cmd == "calibrate":
        run_calibrate(mode=args.mode, score_only=args.score)
    elif args.cmd == "ceiling":
        run_ceiling()


if __name__ == "__main__":
    main()
