"""Calibrate the model's 3-way compositionality judgment against independent human gold.

Rationale (avoids the circularity trap): before trusting model-generated compositionality
ratings at scale, check that they agree with human gold that does NOT come from any LLM.

Two gold sets (data/external/, type/form-level):
  - Bannard, Baldwin & Lascarides (2003): `majority` is already a 3-way label
    (fully-compositional / particle-only / non-compositional).
  - McCarthy, Keller & Carroll (2003): graded mean 0-10 (10=compositional, 0=idiomatic);
    binned into terciles for a 3-way accuracy + used continuously for rank correlation.

Two elicitation MODES (the experiment):
  - holistic   : model gives the overall 3-way rating directly (one judgment).
  - decomposed : model decides per-part whether the VERB and the PARTICLE each keep a
                 literal meaning; the 3-way is DERIVED (#literal parts: 2->comp, 1->partial,
                 0->non-comp). This mirrors how Bannard's gold was actually constructed and
                 forces commitment instead of a central-tendency hedge.

No lexical examples appear in any prompt, so no gold labels leak. Ratings are cached/resumable.

Run:  python pilot/calibrate.py                       # holistic
      python pilot/calibrate.py --mode decomposed     # decomposed
      python pilot/calibrate.py --mode decomposed --score   # re-score cache, no API calls
"""
from __future__ import annotations

import csv
import json
import sys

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


# --------------------------------------------------------------------------- #
def load_cache(path):
    cache = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                cache[r["pv"]] = r
    return cache


def main(mode: str = "holistic", score_only: bool = False):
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


if __name__ == "__main__":
    args = sys.argv[1:]
    mode = "holistic"
    if "--mode" in args:
        mode = args[args.index("--mode") + 1]
    main(mode=mode, score_only="--score" in args)
