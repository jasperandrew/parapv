"""Decomposed + particle-function typology — the chosen compositionality representation.

Per phrasal-verb occurrence the model emits a STRUCTURED rep (not a single bucket):
  - verb_contribution  : 0.0-1.0  graded — how much the verb keeps its own literal meaning
  - particle_function  : spatial-directional | aspectual-completive | idiomatic
  - overall            : DERIVED 3-way (kept only as a coarse view; the structure is primary)

One script, four subcommands:

  python pilot/typology.py validate      # type-level rate + per-axis validation vs gold (LLM calls)
  python pilot/typology.py validate --score   # re-score type cache, no API calls
  python pilot/typology.py token-demo    # token-level minimal-pair demo (LLM calls)
  python pilot/typology.py axis-check     # is particle_function independent of comp? (no API)

Why this scheme (see pilot/CALIBRATION.md):
  - decomposition (verb vs particle) put model↔human agreement *above* the human ceiling;
  - the particle TYPOLOGY says *why* a PV is (non)compositional and covers all PVs
    (every particle has a function), incl. the aspectual cases the literal/figurative
    binary mislabeled (`pay off`, `eat up`);
  - it validates per-axis against independent gold:
      verb_contribution  vs Bannard verb_entails_frac
      particle_function  vs Bannard part_entails_frac   (spatial>aspectual>idiomatic)
      derived overall    vs McCarthy mean (graded) + Bannard majority (3-way).

Elicitation is DECOUPLED: the particle is judged first, in its own field, holding the verb
constant, then the verb separately. This blocks the "axis-bleed" that capped a single-shared-
reason prompt at 57% particle agreement; the decoupled token prompt validated at 88% on a fresh
GUM slice (REPORT.md). The cached type-level ratings (typology_ratings_type.jsonl) predate this
change but are unaffected — validate() reads only verb_contribution / particle_function / overall.

Modes:
  type  : rate a PV FORM (dominant sense) — used for gold validation.
  token : rate a PV IN A SENTENCE — the dataset format; pins the sense (kills the
          dominant-sense confound). A small built-in demo set illustrates it.
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics as st
from collections import defaultdict

import common as C
import llm
from calibration import spearman, quadratic_weighted_kappa, _tercile, SCALE, ORD

MCCARTHY = C.PROJECT_DIR / "data" / "external" / "mccarthy2003" / "mccarthy_gs.csv"
BANNARD = C.PROJECT_DIR / "data" / "external" / "bannard2003" / "bannard_table1.csv"
RATINGS_PATH = C.RESULTS_TYPOLOGY / "typology_ratings_type.jsonl"
METRICS_PATH = C.RESULTS_TYPOLOGY / "typology_metrics.json"

PARTICLE_FUNCS = ["idiomatic", "aspectual-completive", "spatial-directional"]  # low->high literal
PF_ORD = {f: i for i, f in enumerate(PARTICLE_FUNCS)}

# DECOUPLED schema: the particle is reasoned + labelled FIRST in its own field, then the verb.
# Separate justifications (no single shared `reason`) stop the verb's idiomaticity from bleeding
# onto the particle label — the failure mode that capped the coupled prompt at 57% (REPORT.md).
SCHEMA = {
    "type": "object",
    "properties": {
        "particle_analysis": {"type": "string"},
        "particle_function": {"enum": PARTICLE_FUNCS},
        "verb_analysis": {"type": "string"},
        "verb_contribution": {"type": "number", "minimum": 0, "maximum": 1},
    },
    "required": ["particle_analysis", "particle_function", "verb_analysis", "verb_contribution"],
    "additionalProperties": False,
}


def _decoupled_system(target_phrase: str, verb_scope: str) -> str:
    """Build the decoupled system prompt: judge the particle ALONE first, then the verb."""
    return (
        f"You are a linguist decomposing {target_phrase} into two INDEPENDENT judgments. "
        "Judge the particle FIRST, then the verb.\n\n"
        "STEP 1 — particle_function (judge the PARTICLE ALONE, holding the verb constant):\n"
        "Ask only: what does THIS PARTICLE contribute? Do NOT let the verb's meaning decide "
        "this. A verb can be fully idiomatic while its particle still has a clear, ordinary "
        "function — that is the normal case, not the exception.\n"
        "- spatial-directional: marks a literal direction / path / position "
        "(up=upward, out=outward/away, off=away, down=downward, in=inward).\n"
        "- aspectual-completive: marks aspect/Aktionsart — completion, result, "
        "intensification, or continuation — while contributing no literal direction (the 'up' "
        "of 'eat up'/'stand up for', the 'out' of 'turn out'/'try out', the 'on' of 'talk "
        "on').\n"
        "- idiomatic: ONLY when the PARTICLE'S OWN contribution is genuinely unrecoverable as "
        "either a direction OR an aspectual role. This is a last resort. Do NOT choose it "
        "merely because the whole phrasal verb, or the verb, is idiomatic.\n"
        "Tie-break: if the particle plausibly marks any completion/result/intensification, "
        "choose aspectual-completive over idiomatic.\n\n"
        f"STEP 2 — verb_contribution: a number 0.0-1.0, how fully the VERB keeps its own "
        f"ordinary literal meaning {verb_scope} (1.0 = fully literal, 0.0 = "
        "idiomatic/unrecoverable). This is separate; a low verb_contribution does NOT force "
        "the particle to be idiomatic.\n\n"
        "Reply only with JSON."
    )


SYSTEM_TYPE = _decoupled_system(
    "an English phrasal verb for its most typical/dominant sense", "in that dominant sense")
SYSTEM_TOKEN = _decoupled_system(
    "a phrasal verb AS USED IN THE GIVEN SENTENCE (judge the sense in this context, not the "
    "word in general)", "here")


def derive_overall(verb_contribution: float, particle_function: str) -> str:
    """Coarse 3-way view derived from the structure (verb-literal + particle-literal count)."""
    vlit = verb_contribution >= 0.5
    plit = particle_function == "spatial-directional"  # aspectual/idiomatic = non-literal
    return {2: "compositional", 1: "partially-compositional", 0: "non-compositional"}[
        int(vlit) + int(plit)]


# --------------------------------------------------------------------------- #
# gold
# --------------------------------------------------------------------------- #
def _bannard_3way(m):
    return {"fully-compositional": "compositional",
            "non-compositional": "non-compositional"}.get(m, "partially-compositional")


def load_bannard():
    out = {}
    with open(BANNARD) as f:
        for r in csv.DictReader(f):
            pv = f'{r["verb"]} {r["particle"]}'
            out[pv] = {"verb": r["verb"], "particle": r["particle"],
                       "gold3": _bannard_3way(r["majority"]),
                       "verb_frac": float(r["verb_entails_frac"]),
                       "part_frac": float(r["part_entails_frac"])}
    return out


def load_mccarthy():
    out = {}
    with open(MCCARTHY) as f:
        for r in csv.DictReader(f):
            pv = f'{r["verb"]} {r["particle"]}'
            mean = float(r["mean_comp"])
            out[pv] = {"verb": r["verb"], "particle": r["particle"],
                       "gold3": _tercile(mean), "cont": mean}
    return out


# --------------------------------------------------------------------------- #
def load_cache(path):
    cache = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                cache[r["pv"]] = r
    return cache


def elicit(system, user, model):
    out = llm.query_json(system, user, SCHEMA, model=model)
    vc = max(0.0, min(1.0, float(out["verb_contribution"])))
    pf = out["particle_function"]
    return {"verb_contribution": vc, "particle_function": pf,
            "overall": derive_overall(vc, pf),
            "particle_analysis": out.get("particle_analysis", ""),
            "verb_analysis": out.get("verb_analysis", "")}


def rate_types(model):
    mcc, ban = load_mccarthy(), load_bannard()
    universe = {**mcc, **ban}
    cache = load_cache(RATINGS_PATH)
    todo = [pv for pv in universe if pv not in cache]
    if todo:
        print(f"[type] rating {len(todo)} PVs (cached {len(cache)}); model={model}")
        with open(RATINGS_PATH, "a") as fh:
            for i, pv in enumerate(todo, 1):
                v, p = universe[pv]["verb"], universe[pv]["particle"]
                user = (f'Phrasal verb: "{v} {p}" (verb="{v}", particle="{p}"). '
                        "Decompose it.")
                try:
                    rec = {"pv": pv, "verb": v, "particle": p, **elicit(SYSTEM_TYPE, user, model)}
                except Exception as e:
                    rec = {"pv": pv, "verb": v, "particle": p, "overall": "ERROR",
                           "particle_function": "ERROR", "particle_analysis": str(e)[:200]}
                fh.write(json.dumps(rec) + "\n"); fh.flush()
                cache[pv] = rec
                print(f"  [{i}/{len(todo)}] {pv:16s} vc={rec.get('verb_contribution','?'):<4} "
                      f"pf={rec['particle_function']:<20} -> {rec['overall']}")
    return mcc, ban, {pv: r for pv, r in cache.items() if r["overall"] in ORD}


def validate(mcc, ban, rated):
    out = {"scale": SCALE, "particle_funcs": PARTICLE_FUNCS}

    # --- McCarthy: derived overall vs graded mean ---
    rows = [(r, mcc[pv]) for pv, r in rated.items() if pv in mcc]
    g3 = [ORD[m["gold3"]] for _, m in rows]
    p3 = [ORD[r["overall"]] for r, _ in rows]
    out["mccarthy"] = {
        "n": len(rows),
        "derived_overall_vs_mean_spearman": round(
            spearman([m["cont"] for _, m in rows], [float(x) for x in p3]), 3),
        "derived_overall_exact_3way": round(sum(a == b for a, b in zip(g3, p3)) / len(rows), 3),
        "derived_overall_qwk": round(quadratic_weighted_kappa(g3, p3), 3),
    }

    # --- Bannard: PER-AXIS validation (the point of the typology) ---
    rows = [(r, ban[pv]) for pv, r in rated.items() if pv in ban]
    vc = [r["verb_contribution"] for r, _ in rows]
    vf = [b["verb_frac"] for _, b in rows]
    pf_ord = [PF_ORD[r["particle_function"]] for r, _ in rows]
    pfrac = [b["part_frac"] for _, b in rows]
    g3 = [ORD[b["gold3"]] for _, b in rows]
    p3 = [ORD[r["overall"]] for r, _ in rows]
    out["bannard"] = {
        "n": len(rows),
        "verb_contribution_vs_verb_entails_spearman": round(spearman(vc, vf), 3),
        "particle_function_vs_part_entails_spearman": round(
            spearman([float(x) for x in pf_ord], pfrac), 3),
        "derived_overall_exact_3way": round(sum(a == b for a, b in zip(g3, p3)) / len(rows), 3),
        "derived_overall_qwk": round(quadratic_weighted_kappa(g3, p3), 3),
        "particle_function_distribution": {
            f: sum(1 for r, _ in rows if r["particle_function"] == f) for f in PARTICLE_FUNCS},
    }
    return out


def run_validate(score_only=False):
    C.RESULTS_TYPOLOGY.mkdir(parents=True, exist_ok=True)
    model = C.load_config()["probe"]["model"]
    if score_only:
        cache = load_cache(RATINGS_PATH)
        rated = {pv: r for pv, r in cache.items() if r["overall"] in ORD}
        mcc, ban = load_mccarthy(), load_bannard()
    else:
        mcc, ban, rated = rate_types(model)
    metrics = validate(mcc, ban, rated)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))

    m, b = metrics["mccarthy"], metrics["bannard"]
    print("\n=== typology: per-axis validation vs human gold ===")
    print(f"\nBannard per-axis (n={b['n']}):")
    print(f"  verb_contribution  ↔ verb_entails_frac   spearman = "
          f"{b['verb_contribution_vs_verb_entails_spearman']}")
    print(f"  particle_function  ↔ part_entails_frac   spearman = "
          f"{b['particle_function_vs_part_entails_spearman']}")
    print(f"  particle_function distribution: {b['particle_function_distribution']}")
    print(f"  derived overall: exact-3way={b['derived_overall_exact_3way']:.0%}  "
          f"qwκ={b['derived_overall_qwk']}")
    print(f"\nMcCarthy derived overall (n={m['n']}):")
    print(f"  vs graded mean  spearman = {m['derived_overall_vs_mean_spearman']}")
    print(f"  exact-3way = {m['derived_overall_exact_3way']:.0%}  "
          f"qwκ = {m['derived_overall_qwk']}")
    print(f"\nwrote {METRICS_PATH}")
    print("(ceiling: human↔consensus spearman≈0.47, qwκ≈0.39)")


# --------------------------------------------------------------------------- #
# subcommand: token-demo
# --------------------------------------------------------------------------- #
TOKEN_DEMO = [
    ("pay off",   "After ten years of steady payments, she finally paid off the mortgage."),
    ("pay off",   "Nobody was sure about the gamble, but in the end it really paid off."),
    ("carry out", "He carried the empty crates out to the loading dock."),
    ("carry out", "The lab carried out the safety inspection last week."),
    ("break down","Please break down the cardboard boxes before recycling them."),
    ("break down","Talks between the two sides broke down after an hour."),
    ("wipe out",  "She wiped out the inside of the fridge with a damp cloth."),
    ("wipe out",  "One bad quarter wiped out the firm's entire cash reserve."),
]


def token_demo(model):
    print(f"[token-demo] model={model}\n")
    results = []
    for pv, sent in TOKEN_DEMO:
        v, p = C.split_pv(pv)
        user = (f'Sentence: "{sent}"\nTarget phrasal verb: "{pv}" '
                f'(verb="{v}", particle="{p}"). Decompose its use in this sentence.')
        try:
            r = elicit(SYSTEM_TOKEN, user, model)
        except Exception as e:
            r = {"verb_contribution": "?", "particle_function": "ERROR", "overall": "ERROR",
                 "particle_analysis": str(e)[:120], "verb_analysis": ""}
        results.append({"pv": pv, "sentence": sent, **r})
        print(f"  {pv:11s} | {sent}")
        print(f"    -> verb_contribution={r['verb_contribution']}  "
              f"particle_function={r['particle_function']}  overall={r['overall']}")
        print(f"       particle: {r.get('particle_analysis','')}")
        print(f"       verb:     {r.get('verb_analysis','')}\n")
    (C.RESULTS_TYPOLOGY / "typology_token_demo.json").write_text(json.dumps(results, indent=2))
    print(f"wrote {C.RESULTS_TYPOLOGY / 'typology_token_demo.json'}")


# --------------------------------------------------------------------------- #
# subcommand: axis-check  (is particle_function independent of compositionality? no API)
# --------------------------------------------------------------------------- #
def run_axis_check():
    rats = [json.loads(l) for l in RATINGS_PATH.read_text().splitlines() if l.strip()]
    rats = [r for r in rats if r.get("particle_function") in PF_ORD]

    mcc = {}
    with open(MCCARTHY) as f:
        for row in csv.DictReader(f):
            mcc[f'{row["verb"]} {row["particle"]}'] = float(row["mean_comp"])

    # Test 1: particle lexeme -> set of functions
    by_part = defaultdict(set)
    examples = defaultdict(lambda: defaultdict(list))
    for r in rats:
        by_part[r["particle"]].add(r["particle_function"])
        examples[r["particle"]][r["particle_function"]].append(r["pv"])
    multi = {p: fs for p, fs in by_part.items() if len(fs) >= 2}
    print("Test 1 — same particle, multiple functions:")
    print(f"  {len(multi)}/{len(by_part)} particle lexemes take >=2 functions.")
    for p in sorted(multi, key=lambda p: -len(by_part[p]))[:6]:
        bits = []
        for fn in ("spatial-directional", "aspectual-completive", "idiomatic"):
            ex = examples[p][fn]
            if ex:
                bits.append(f"{fn.split('-')[0]}={ex[0]}" + (f"(+{len(ex)-1})" if len(ex) > 1 else ""))
        print(f"    '{p}': " + "  ".join(bits))

    # Test 2: per-function distribution of OVERALL (McCarthy) compositionality
    print("\nTest 2 — McCarthy overall comp (0-10) by particle_function:")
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


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description="Decomposed + particle-function typology.")
    sub = ap.add_subparsers(dest="cmd")
    pv = sub.add_parser("validate", help="type-level rate + per-axis validation vs gold")
    pv.add_argument("--score", action="store_true", help="re-score type cache, no API calls")
    sub.add_parser("token-demo", help="token-level minimal-pair demo (LLM calls)")
    sub.add_parser("axis-check", help="is particle_function independent of comp? (no API)")
    args = ap.parse_args()

    model = C.load_config()["probe"]["model"]
    if args.cmd in (None, "validate"):
        run_validate(score_only=getattr(args, "score", False))
    elif args.cmd == "token-demo":
        C.RESULTS_TYPOLOGY.mkdir(parents=True, exist_ok=True)
        token_demo(model)
    elif args.cmd == "axis-check":
        run_axis_check()


if __name__ == "__main__":
    main()
