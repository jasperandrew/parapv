"""Blind independent validation of the token-level typology (anchoring-free).

Unlike score_corpus.py (which shows the model's answer and asks ok/fix — a verification
protocol biased toward agreement), this generates a sheet WITHOUT the model output, you
annotate independently, then we merge and compute human-vs-model agreement per axis.

  python pilot/blind_validate.py --make    # -> results/corpus/corpus_blind.csv (+ instructions)
  python pilot/blind_validate.py --score   # merge filled sheet vs model -> agreement numbers

Both axes are 3-point (parallel granularity); the verb axis is ordinal so we can also
rank-correlate it against the model's continuous verb_contribution:
  your_particle_function : spatial-directional | aspectual-completive | idiomatic   (s/a/i ok)
  your_verb_sense        : literal | partly-bleached | idiomatic                    (l/p/i ok)
Leave a row blank if genuinely ambiguous — it is excluded from the score (and counted).
"""
from __future__ import annotations
import csv, json, sys
from collections import defaultdict
import common as C
from typology import derive_overall, PARTICLE_FUNCS
from calibrate import quadratic_weighted_kappa, spearman, ORD, SCALE

NOISE = {"like", "to", "thru"}
BLIND_CSV = C.RESULTS_CORPUS / "corpus_blind.csv"
INSTRUCTIONS = C.RESULTS_CORPUS / "corpus_blind_INSTRUCTIONS.md"
MODEL_JSONL = C.RESULTS_CORPUS / "corpus_typology.jsonl"
METRICS = C.RESULTS_CORPUS / "corpus_blind_metrics.json"

PF_ALIASES = {
    "spatial-directional": "spatial-directional", "spatial": "spatial-directional",
    "directional": "spatial-directional", "s": "spatial-directional", "1": "spatial-directional",
    "aspectual-completive": "aspectual-completive", "aspectual": "aspectual-completive",
    "completive": "aspectual-completive", "a": "aspectual-completive", "2": "aspectual-completive",
    "idiomatic": "idiomatic", "idiom": "idiomatic", "i": "idiomatic", "3": "idiomatic",
}
# verb axis: 3-point ordinal (low -> high literal). Mapped to a verb_contribution value so the
# derived overall is computed by the SAME rule as the model; bucketed the same way for a 3-way
# comparison against the model's continuous score.
VERB_SCALE = ["idiomatic", "partly-bleached", "literal"]
VERB_ORD = {v: i for i, v in enumerate(VERB_SCALE)}
VERB_VC = {"idiomatic": 0.0, "partly-bleached": 0.5, "literal": 1.0}
VERB_ALIASES = {
    "literal": "literal", "l": "literal", "1": "literal",
    "partly-bleached": "partly-bleached", "partly": "partly-bleached",
    "bleached": "partly-bleached", "partial": "partly-bleached", "p": "partly-bleached",
    "2": "partly-bleached",
    "idiomatic": "idiomatic", "idiom": "idiomatic", "i": "idiomatic", "3": "idiomatic",
}


def _model_verb_label(vc):
    return "literal" if vc >= 0.67 else ("idiomatic" if vc < 0.34 else "partly-bleached")


RUBRIC = """\
# Blind validation — instructions

Fill `corpus_blind.csv` WITHOUT looking at the model's output. Judge each phrasal verb **as
used in its sentence** (the sense in context, not the word in general).

## your_particle_function  (apply in order)
1. Is the particle a literal direction/path/position? (paraphrase with `out of…`, add `right`)
   -> **spatial-directional**
2. Else, does it mark completion / result / intensification / continuation while the verb keeps
   its normal meaning (the `up` of *eat up*, the `on` of *read on*)? -> **aspectual-completive**
3. Else (verb sense shifted, meaning conventionalized, e.g. *carry out* = perform)
   -> **idiomatic**
   (enter 1 / 2 / 3 in that order, or s / a / i)

## your_verb_sense  (how literal is the VERB here?)
- **literal** — the verb keeps its ordinary meaning (the *carry* of *carry the box out*).
- **partly-bleached** — the verb is recognizable but weakened/extended (the *pull* of *pull off
  a deal*, the *pick* of *pick up speed*).
- **idiomatic** — the verb's meaning is gone / unrecoverable (the *carry* of *carry out a plan*).
  (enter 1 / 2 / 3 in that order, or l / p / i)

Leave both cells blank if a case is genuinely 50/50 (it is excluded from the score; we count it).
When done: `python pilot/blind_validate.py --score`
"""


def make():
    rows = [r for r in C.load_items(C.DATA_DIR / "corpus_items.jsonl")
            if r["particle"] not in NOISE]
    if BLIND_CSV.exists():
        print(f"REFUSING to overwrite existing {BLIND_CSV.name} (delete it to regenerate).")
        return
    C.RESULTS_CORPUS.mkdir(parents=True, exist_ok=True)
    with open(BLIND_CSV, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "pv", "verb", "particle", "sentence",
                    "your_particle_function", "your_verb_sense"])
        for r in rows:
            w.writerow([r["id"], r["pv"], r["verb"], r["particle"], r["sentence"], "", ""])
    INSTRUCTIONS.write_text(RUBRIC)
    print(f"wrote {BLIND_CSV}  ({len(rows)} rows, {len(NOISE)}-particle noise excluded)")
    print(f"wrote {INSTRUCTIONS}\nFill the two columns, then: python pilot/blind_validate.py --score")


def _norm_pf(s): return PF_ALIASES.get(s.strip().lower())
def _norm_verb(s): return VERB_ALIASES.get(s.strip().lower())


def score():
    model = {r["id"]: r for r in (json.loads(l) for l in MODEL_JSONL.read_text().splitlines())}
    human = list(csv.DictReader(open(BLIND_CSV)))
    reviewed, skipped = [], 0
    for h in human:
        pf, vb = _norm_pf(h["your_particle_function"]), _norm_verb(h["your_verb_sense"])
        if pf and vb and h["id"] in model:
            reviewed.append((h["id"], pf, vb, model[h["id"]]))
        elif h["your_particle_function"].strip() or h["your_verb_sense"].strip():
            skipped += 1  # partially filled / unparseable / ambiguous
    if not reviewed:
        print(f"No fully-annotated rows yet in {BLIND_CSV}. Fill both columns, then rerun.")
        return

    n = len(reviewed)
    # particle axis (3-way categorical)
    pf_match = sum(pf == m["particle_function"] for _, pf, _, m in reviewed)
    pf_conf = defaultdict(lambda: defaultdict(int))
    for _, pf, _, m in reviewed:
        pf_conf[pf][m["particle_function"]] += 1
    # verb axis (3-way ordinal): exact match vs bucketed model, + rank corr vs continuous vc
    vb_match = sum(vb == _model_verb_label(m["verb_contribution"]) for _, _, vb, m in reviewed)
    vb_conf = defaultdict(lambda: defaultdict(int))
    for _, _, vb, m in reviewed:
        vb_conf[vb][_model_verb_label(m["verb_contribution"])] += 1
    vb_spear = spearman([float(VERB_ORD[vb]) for _, _, vb, _ in reviewed],
                        [m["verb_contribution"] for _, _, _, m in reviewed])
    # derived overall, both sides via the same rule
    h_ov = [ORD[derive_overall(VERB_VC[vb], pf)] for _, pf, vb, _ in reviewed]
    m_ov = [ORD[m["overall"]] for _, _, _, m in reviewed]
    ov_match = sum(a == b for a, b in zip(h_ov, m_ov))

    out = {
        "n_reviewed": n, "n_skipped_ambiguous": skipped,
        "particle_function_agreement": round(pf_match / n, 3),
        "verb_sense_agreement_3way": round(vb_match / n, 3),
        "verb_spearman_vs_continuous": round(vb_spear, 3),
        "overall_agreement": round(ov_match / n, 3),
        "overall_qwk": round(quadratic_weighted_kappa(h_ov, m_ov), 3),
        "particle_confusion_human_rows": {f: dict(pf_conf[f]) for f in PARTICLE_FUNCS},
        "verb_confusion_human_rows": {v: dict(vb_conf[v]) for v in VERB_SCALE},
        "disagreements": [
            {"id": i, "pv": m["pv"],
             "particle": f"{pf} vs {m['particle_function']}" if pf != m["particle_function"] else "ok",
             "verb": f"{vb} vs {_model_verb_label(m['verb_contribution'])} (vc={m['verb_contribution']})"
             if vb != _model_verb_label(m["verb_contribution"]) else "ok",
             "model_reason": m.get("reason", ""), "sentence": m["sentence"]}
            for i, pf, vb, m in reviewed
            if pf != m["particle_function"] or vb != _model_verb_label(m["verb_contribution"])],
    }
    METRICS.write_text(json.dumps(out, indent=2))

    print(f"reviewed {n}  (skipped/ambiguous {skipped})")
    print(f"  particle_function agreement (3-way) : {out['particle_function_agreement']:.0%}")
    print(f"  verb_sense agreement (3-way)        : {out['verb_sense_agreement_3way']:.0%}")
    print(f"  verb_sense ↔ model vc (Spearman)    : {out['verb_spearman_vs_continuous']}")
    print(f"  derived overall agreement           : {out['overall_agreement']:.0%}  (qwκ {out['overall_qwk']})")
    print("  particle confusion (human rows -> model cols):")
    for f in PARTICLE_FUNCS:
        print(f"    {f:22s} {dict(pf_conf[f])}")
    print("  verb confusion (human rows -> model-bucketed cols):")
    for v in VERB_SCALE:
        print(f"    {v:22s} {dict(vb_conf[v])}")
    print(f"  {len(out['disagreements'])} disagreements -> {METRICS.name}")


def main():
    args = sys.argv[1:]
    if "--make" in args:
        make()
    elif "--score" in args:
        score()
    else:
        print("usage: python pilot/blind_validate.py [--make | --score]")


if __name__ == "__main__":
    main()
