"""Out-of-sample re-validation of the v2 (decoupled) particle prompt.

The v2 prompt lifted particle-function agreement 57%->70%, but it was measured on the SAME 74
items its design was reasoned from. This pulls a FRESH, non-overlapping slice from the already-
extracted GUM pool (corpus_pvs.jsonl minus the 80 in corpus_items.jsonl), runs v2 on it, and
emits a blind sheet so the single annotator can confirm 70% holds out of sample.

  python pilot/fresh_slice.py --make    # sample fresh + run v2 + write blind sheet
  python pilot/fresh_slice.py --score    # score filled sheet vs v2 -> agreement numbers

The slice is genuinely out-of-sample for the PROMPT (v2 was never tuned against these items);
it is the leftover of the same dev+test extraction, so it is held out at the item level, not the
document level. A second annotator on the aspectual<->idiomatic boundary remains the ideal.
"""
from __future__ import annotations
import csv, json, random, sys
from collections import defaultdict
import common as C
from typology import derive_overall, PARTICLE_FUNCS, SYSTEM_TOKEN, elicit
from calibrate import quadratic_weighted_kappa, spearman, ORD
from blind_validate import (NOISE, RUBRIC, _norm_pf, _norm_verb, _model_verb_label,
                            VERB_ORD, VERB_VC, VERB_SCALE)

FRESH_ITEMS = C.DATA_DIR / "corpus_items_fresh.jsonl"
FRESH_V2 = C.RESULTS_CORPUS / "corpus_typology_fresh.jsonl"
FRESH_CSV = C.RESULTS_CORPUS / "corpus_blind_fresh.csv"
FRESH_INSTR = C.RESULTS_CORPUS / "corpus_blind_fresh_INSTRUCTIONS.md"
FRESH_METRICS = C.RESULTS_CORPUS / "corpus_blind_fresh_metrics.json"
N_FRESH = 50


def _key(r):
    return (r["sent_id"], r["verb"], r["particle"], r["sentence"])


def sample_fresh(n):
    """Round-robin by particle (cap 3/PV) over occurrences NOT in corpus_items.jsonl."""
    used = {_key(r) for r in C.load_items(C.DATA_DIR / "corpus_items.jsonl")}
    pool = [r for r in C.load_items(C.DATA_DIR / "corpus_pvs.jsonl")
            if r["particle"] not in NOISE and _key(r) not in used]
    rng = random.Random(1)
    rng.shuffle(pool)
    by_part, per_pv = defaultdict(list), defaultdict(int)
    for r in pool:
        if per_pv[r["pv"]] < 3:
            by_part[r["particle"]].append(r)
            per_pv[r["pv"]] += 1
    parts = sorted(by_part)
    picked, i = [], 0
    while len(picked) < min(n, sum(len(v) for v in by_part.values())) and i < 10000:
        p = parts[i % len(parts)]
        if by_part[p]:
            picked.append(by_part[p].pop(0))
        i += 1
    for j, r in enumerate(picked):
        r["id"] = f"gum_f{j:03d}"
    return picked


def make():
    if FRESH_CSV.exists():
        print(f"REFUSING to overwrite {FRESH_CSV.name} (delete it to regenerate).")
        return
    items = sample_fresh(N_FRESH)
    FRESH_ITEMS.write_text("\n".join(json.dumps(r) for r in items) + "\n")
    print(f"sampled {len(items)} fresh items -> {FRESH_ITEMS.name}")
    sp = defaultdict(int)
    for r in items:
        sp[r["particle"]] += 1
    print("particle spread:", dict(sorted(sp.items(), key=lambda x: -x[1])))

    # run v2 (resumable)
    model = C.load_config()["probe"]["model"]
    done = {json.loads(l)["id"] for l in FRESH_V2.read_text().splitlines()} \
        if FRESH_V2.exists() else set()
    todo = [r for r in items if r["id"] not in done]
    print(f"\nrunning v2 on {len(todo)} items (cached {len(done)}); model={model}")
    with open(FRESH_V2, "a") as fh:
        for i, r in enumerate(todo, 1):
            try:
                user = (f'Sentence: "{r["sentence"]}"\nTarget phrasal verb: "{r["pv"]}" '
                        f'(verb="{r["verb"]}" appearing as "{r.get("verb_surface", r["verb"])}", '
                        f'particle="{r["particle"]}"). Decompose its use in this sentence.')
                rec = {"id": r["id"], "pv": r["pv"], "sentence": r["sentence"],
                       **elicit(SYSTEM_TOKEN, user, model)}
            except Exception as e:
                rec = {"id": r["id"], "pv": r["pv"], "sentence": r["sentence"],
                       "particle_function": "ERROR", "verb_contribution": "?",
                       "overall": "ERROR", "particle_analysis": str(e)[:160]}
            fh.write(json.dumps(rec) + "\n"); fh.flush()
            print(f"  [{i}/{len(todo)}] {rec['pv']:16s} pf={rec['particle_function']}")

    # blind sheet (model output withheld) + instructions
    with open(FRESH_CSV, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "pv", "verb", "verb_surface", "particle", "sentence",
                    "your_particle_function", "your_verb_sense"])
        for r in items:
            w.writerow([r["id"], r["pv"], r["verb"], r.get("verb_surface", r["verb"]),
                        r["particle"], r["sentence"], "", ""])
    FRESH_INSTR.write_text(RUBRIC.replace("corpus_blind.csv", "corpus_blind_fresh.csv")
                                 .replace("blind_validate.py --score",
                                          "fresh_slice.py --score"))
    print(f"\nwrote blind sheet -> {FRESH_CSV.name}  (fill 2 cols, then --score)")
    print(f"wrote instructions -> {FRESH_INSTR.name}")


def score():
    model = {r["id"]: r for r in (json.loads(l) for l in FRESH_V2.read_text().splitlines())}
    human = list(csv.DictReader(open(FRESH_CSV)))
    reviewed, skipped = [], 0
    for h in human:
        pf, vb = _norm_pf(h["your_particle_function"]), _norm_verb(h["your_verb_sense"])
        if pf and vb and h["id"] in model and model[h["id"]]["particle_function"] in PARTICLE_FUNCS:
            reviewed.append((h["id"], pf, vb, model[h["id"]]))
        elif h["your_particle_function"].strip() or h["your_verb_sense"].strip():
            skipped += 1
    if not reviewed:
        print(f"No fully-annotated rows yet in {FRESH_CSV.name}. Fill both columns, then rerun.")
        return

    n = len(reviewed)
    pf_match = sum(pf == m["particle_function"] for _, pf, _, m in reviewed)
    pf_conf = defaultdict(lambda: defaultdict(int))
    for _, pf, _, m in reviewed:
        pf_conf[pf][m["particle_function"]] += 1
    vb_match = sum(vb == _model_verb_label(m["verb_contribution"]) for _, _, vb, m in reviewed)
    vb_conf = defaultdict(lambda: defaultdict(int))
    for _, _, vb, m in reviewed:
        vb_conf[vb][_model_verb_label(m["verb_contribution"])] += 1
    vb_spear = spearman([float(VERB_ORD[vb]) for _, _, vb, _ in reviewed],
                        [m["verb_contribution"] for _, _, _, m in reviewed])
    h_ov = [ORD[derive_overall(VERB_VC[vb], pf)] for _, pf, vb, _ in reviewed]
    m_ov = [ORD[m["overall"]] for _, _, _, m in reviewed]
    ov_match = sum(a == b for a, b in zip(h_ov, m_ov))

    out = {
        "n_reviewed": n, "n_skipped_ambiguous": skipped, "prompt": "v2-decoupled",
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
             "particle_analysis": m.get("particle_analysis", ""), "sentence": m["sentence"]}
            for i, pf, vb, m in reviewed
            if pf != m["particle_function"] or vb != _model_verb_label(m["verb_contribution"])],
    }
    FRESH_METRICS.write_text(json.dumps(out, indent=2))

    print(f"reviewed {n}  (skipped/ambiguous {skipped})   prompt = v2-decoupled, FRESH slice")
    print(f"  particle_function agreement (3-way) : {out['particle_function_agreement']:.0%}"
          f"   (in-sample v2 was 70%)")
    print(f"  verb_sense agreement (3-way)        : {out['verb_sense_agreement_3way']:.0%}")
    print(f"  verb_sense <-> model vc (Spearman)   : {out['verb_spearman_vs_continuous']}"
          f"   (in-sample 0.56; human ceiling 0.47)")
    print(f"  derived overall agreement           : {out['overall_agreement']:.0%}  (qwk {out['overall_qwk']})")
    print("  particle confusion (human rows -> model cols):")
    for f in PARTICLE_FUNCS:
        print(f"    {f:22s} {dict(pf_conf[f])}")
    print(f"  {len(out['disagreements'])} disagreements -> {FRESH_METRICS.name}")


def main():
    args = sys.argv[1:]
    if "--make" in args:
        make()
    elif "--score" in args:
        score()
    else:
        print("usage: python pilot/fresh_slice.py [--make | --score]")


if __name__ == "__main__":
    main()
