"""Replicate Bannard, Baldwin & Lascarides (2003) §3.3 with the model as annotator.

Faithful to the ORIGINAL entailment experiment, NOT our typology: for each of the 40
VPC types we show the model the SAME 5 BNC sentences Bannard's participants saw
(data/external/bannard2003/VPCs.sentences) and ask the two entailment questions —

    (1) Does the VPC imply the verb?       (e.g. does "pay off" imply "pay"?)
    (2) Does the VPC imply the particle?   (e.g. does "pay off" imply "off"?)

— with Yes / No / Don't-Know responses and Bannard's dominant-sense instruction
("if more than one meaning is present across the five sentences, judge the most
frequent one"). The prompt is deliberately NEUTRAL (the two judgments are not
decoupled): the point is to see whether the model reproduces the humans' behaviour,
including the verb-bleed asymmetry Bannard reports (0/40 verb-only items).

We then compare the model's judgement to the human MAJORITY (bannard_table1.csv):
  - verb axis  : model yes/no vs human verb majority
  - particle   : model yes/no vs human particle majority
  - 4-way class: fully-compositional / particle-only / verb-only / non-compositional
  - and whether the model shows the same verb-bleed (verb-only count).

Run:  python pilot/bannard_replicate.py          # elicit (LLM calls) + score
      python pilot/bannard_replicate.py --score  # re-score from cache, no API
"""
from __future__ import annotations

import csv
import json
import re
import sys
from collections import Counter, defaultdict

import common as C
import llm

BANNARD_DIR = C.PROJECT_DIR / "data" / "external" / "bannard2003"
SENTENCES = BANNARD_DIR / "VPCs.sentences"
TABLE = BANNARD_DIR / "bannard_table1.csv"
RESULTS = C.RESULTS_DIR / "bannard"
RATINGS = RESULTS / "bannard_replication.jsonl"
METRICS = RESULTS / "bannard_replication_metrics.json"

YND = ["yes", "no", "dont-know"]

SCHEMA = {
    "type": "object",
    "properties": {
        "verb_reason": {"type": "string"},
        "verb_implies": {"enum": YND},
        "particle_reason": {"type": "string"},
        "particle_implies": {"enum": YND},
    },
    "required": ["verb_reason", "verb_implies", "particle_reason", "particle_implies"],
    "additionalProperties": False,
}

SYSTEM = (
    "You are a native English speaker taking part in a linguistics experiment about "
    "verb-particle constructions (phrasal verbs). You will see a phrasal verb and five "
    "sentences that use it, drawn from real text.\n\n"
    "Answer two questions about ENTAILMENT — whether one expression logically implies the "
    "other:\n"
    "  (1) Does the phrasal verb imply the VERB on its own? I.e. if the phrasal-verb event "
    "happened, did the simple verb's own action happen too?  (e.g. 'put up' implies 'put' — "
    "putting something up is a way of putting it; but 'carry out [a plan]' does NOT imply "
    "'carry' — nothing is physically carried.)\n"
    "  (2) Does the phrasal verb imply the PARTICLE on its own? I.e. as a result, is the "
    "object/subject in the direction/state the particle names?  (e.g. 'put up' implies 'up' — "
    "the thing ends up up; but 'carry out' does NOT imply 'out' — nothing ends up out.)\n\n"
    "Answer 'yes', 'no', or 'dont-know' for each.\n"
    "IMPORTANT: if more than one meaning of the phrasal verb is present across the five "
    "sentences, base your decision on the sense that occurs most often in the set.\n"
    "Reply only with JSON."
)


def parse_sentences(path=SENTENCES) -> dict[str, list[str]]:
    text = path.read_text(encoding="utf-8", errors="replace")
    out = {}
    for block in re.split(r"\*{5,}", text):
        lines = [l.strip() for l in block.splitlines() if l.strip()]
        if lines:
            out[lines[0]] = lines[1:]
    return out


def load_gold(path=TABLE) -> dict[str, dict]:
    gold = {}
    for r in csv.DictReader(open(path)):
        gold[r["vpc"]] = {
            "verb": r["verb"], "particle": r["particle"],
            "verb_maj": "yes" if int(r["verb_yes"]) > int(r["verb_no"]) else "no",
            "part_maj": "yes" if int(r["part_yes"]) > int(r["part_no"]) else "no",
            "verb_frac": float(r["verb_entails_frac"]),
            "part_frac": float(r["part_entails_frac"]),
            "majority": r["majority"],
        }
    return gold


def class_4way(verb_yes: bool, part_yes: bool) -> str:
    return {(True, True): "fully-compositional", (False, True): "particle-only",
            (True, False): "verb-only", (False, False): "non-compositional"}[
        (verb_yes, part_yes)]


def load_cache(path) -> dict:
    cache = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                cache[r["pv"]] = r
    return cache


def elicit(model):
    sents = parse_sentences()
    gold = load_gold()
    cache = load_cache(RATINGS)
    todo = [pv for pv in gold if pv not in cache]
    if todo:
        RESULTS.mkdir(parents=True, exist_ok=True)
        print(f"[bannard] eliciting {len(todo)} VPCs (cached {len(cache)}); model={model}")
        with open(RATINGS, "a") as fh:
            for i, pv in enumerate(todo, 1):
                v, p = gold[pv]["verb"], gold[pv]["particle"]
                numbered = "\n".join(f"  {j}. {s}" for j, s in enumerate(sents[pv], 1))
                user = (f'Phrasal verb: "{pv}"  (verb = "{v}", particle = "{p}")\n\n'
                        f"The five sentences:\n{numbered}\n\n"
                        f'Question 1: Does "{pv}" imply "{v}"?\n'
                        f'Question 2: Does "{pv}" imply "{p}"?')
                try:
                    out = llm.query_json(SYSTEM, user, SCHEMA, model=model)
                    rec = {"pv": pv, "verb": v, "particle": p,
                           "verb_implies": out["verb_implies"],
                           "particle_implies": out["particle_implies"],
                           "verb_reason": out.get("verb_reason", ""),
                           "particle_reason": out.get("particle_reason", "")}
                except Exception as e:
                    rec = {"pv": pv, "verb": v, "particle": p,
                           "verb_implies": "ERROR", "particle_implies": "ERROR",
                           "verb_reason": str(e)[:200], "particle_reason": ""}
                fh.write(json.dumps(rec) + "\n"); fh.flush()
                cache[pv] = rec
                print(f"  [{i}/{len(todo)}] {pv:14s} verb={rec['verb_implies']:9s} "
                      f"particle={rec['particle_implies']}")
    return sents, gold, cache


def score(gold, cache):
    rows = [(pv, cache[pv], gold[pv]) for pv in gold
            if pv in cache and cache[pv]["verb_implies"] in YND
            and cache[pv]["particle_implies"] in YND]
    n = len(rows)

    # treat dont-know as "no" for the binary entailment comparison (Bannard's majority is yes/no)
    def yes(x): return x == "yes"
    verb_agree = sum((cache_v := yes(m["verb_implies"])) == (g["verb_maj"] == "yes")
                     for _, m, g in rows)
    part_agree = sum(yes(m["particle_implies"]) == (g["part_maj"] == "yes")
                     for _, m, g in rows)

    # 4-way class agreement
    cls_agree, m_cls_dist, h_cls_dist = 0, Counter(), Counter()
    cls_conf = defaultdict(Counter)
    for _, m, g in rows:
        mc = class_4way(yes(m["verb_implies"]), yes(m["particle_implies"]))
        hc = class_4way(g["verb_maj"] == "yes", g["part_maj"] == "yes")
        m_cls_dist[mc] += 1; h_cls_dist[hc] += 1; cls_conf[hc][mc] += 1
        cls_agree += (mc == hc)

    # correlation of the model's yes(1)/no(0) against the human ENTAILMENT FRACTION
    from calibration import spearman
    vb_spear = spearman([1.0 if yes(m["verb_implies"]) else 0.0 for _, m, _ in rows],
                        [g["verb_frac"] for _, _, g in rows])
    pf_spear = spearman([1.0 if yes(m["particle_implies"]) else 0.0 for _, m, _ in rows],
                        [g["part_frac"] for _, _, g in rows])

    out = {
        "n": n,
        "verb_axis_agreement_vs_majority": round(verb_agree / n, 3),
        "particle_axis_agreement_vs_majority": round(part_agree / n, 3),
        "fourway_class_agreement": round(cls_agree / n, 3),
        "verb_yes_vs_frac_spearman": round(vb_spear, 3),
        "particle_yes_vs_frac_spearman": round(pf_spear, 3),
        "model_class_distribution": dict(m_cls_dist),
        "human_class_distribution": dict(h_cls_dist),
        "class_confusion_human_to_model": {h: dict(c) for h, c in cls_conf.items()},
        "disagreements": [
            {"pv": pv,
             "verb": f"model={m['verb_implies']} / human_maj={g['verb_maj']} (frac={g['verb_frac']})"
                     if yes(m["verb_implies"]) != (g["verb_maj"] == "yes") else "ok",
             "particle": f"model={m['particle_implies']} / human_maj={g['part_maj']} (frac={g['part_frac']})"
                     if yes(m["particle_implies"]) != (g["part_maj"] == "yes") else "ok",
             "model_verb_reason": m["verb_reason"], "model_particle_reason": m["particle_reason"]}
            for pv, m, g in rows
            if yes(m["verb_implies"]) != (g["verb_maj"] == "yes")
            or yes(m["particle_implies"]) != (g["part_maj"] == "yes")],
    }
    METRICS.write_text(json.dumps(out, indent=2))

    print(f"\n=== Bannard replication (model as annotator, n={n}/40) ===")
    print(f"  verb-axis agreement vs human majority     : {out['verb_axis_agreement_vs_majority']:.0%}")
    print(f"  particle-axis agreement vs human majority : {out['particle_axis_agreement_vs_majority']:.0%}")
    print(f"  4-way class agreement                     : {out['fourway_class_agreement']:.0%}")
    print(f"  verb yes ↔ human verb_entails_frac  (Spearman): {out['verb_yes_vs_frac_spearman']}")
    print(f"  part yes ↔ human part_entails_frac  (Spearman): {out['particle_yes_vs_frac_spearman']}")
    print(f"\n  class distribution      model: {dict(m_cls_dist)}")
    print(f"                          human: {dict(h_cls_dist)}")
    print(f"  --> human had 0 verb-only items (the verb-bleed asymmetry); "
          f"model verb-only = {m_cls_dist.get('verb-only', 0)}")
    print(f"\n  {len(out['disagreements'])} VPCs disagree on >=1 axis -> {METRICS.name}")


def main():
    model = C.load_config()["probe"]["model"]
    args = sys.argv[1:]
    if "--score" in args:
        gold, cache = load_gold(), load_cache(RATINGS)
        if not cache:
            print("no cache yet; run without --score first (makes API calls).")
            return
    else:
        _, gold, cache = elicit(model)
    score(gold, cache)


if __name__ == "__main__":
    main()
