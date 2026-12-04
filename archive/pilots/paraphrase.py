"""Paraphrase-substitution probe — quiz the model on how it understands PV meaning.

Given a phrasal verb used in a specific sense in a sentence, the model rates how well each
of several single-verb rewrites PRESERVES that in-context meaning (0-100). Candidates per item:
  - correct     : a verb that preserves the PV's sense HERE.
  - wrong-sense : a verb that correctly paraphrases a DIFFERENT sense of the SAME PV (right in
                  another context, wrong here) — the distractor that actually tests PV/sense
                  understanding rather than vocabulary.
  - topical     : a verb topically related to the sentence but wrong in meaning (catches shallow
                  lexical-overlap heuristics), e.g. `compensated` for `paid off the loan`.
The distractor mix is config-driven (config.yaml `paraphrase.distractor_types`).

One script, three subcommands:

  python pilot/paraphrase.py generate     # LLM proposes rewrites for the curated seeds (LLM calls)
  python pilot/paraphrase.py validate     # read your filled sheet -> gold (no API)
  python pilot/paraphrase.py evaluate      # quiz the model: rate each rewrite 0-100 -> metrics (LLM calls)

Gold is set by the HUMAN validator (the project's no-LLM-gold rule): generate writes a sheet,
you mark which rewrite(s) preserve the meaning, validate reads it back. Seeds: curated polysemous
PVs spanning literal->idiomatic in data/paraphrase_seeds.yaml.
"""
from __future__ import annotations

import argparse
import csv
import json
import random

import yaml

import common as C
import llm

SEEDS = C.DATA_DIR / "paraphrase_seeds.yaml"
CANDIDATES = C.RESULTS_PARAPHRASE / "paraphrase_candidates.jsonl"
VALIDATION_CSV = C.RESULTS_PARAPHRASE / "paraphrase_validation.csv"
GOLD = C.RESULTS_PARAPHRASE / "paraphrase_gold.jsonl"
EVAL = C.RESULTS_PARAPHRASE / "paraphrase_eval.jsonl"
METRICS = C.RESULTS_PARAPHRASE / "paraphrase_metrics.json"

DISTRACTOR_TYPES = ["wrong-sense", "topical"]


def _load_seeds():
    return yaml.safe_load(SEEDS.read_text())["items"]


def _load_jsonl(path):
    if not path.exists():
        return {}
    return {r["id"]: r for r in (json.loads(l) for l in path.read_text().splitlines() if l.strip())}


# =========================================================================== #
# subcommand: generate
# =========================================================================== #
GEN_SYSTEM = (
    "You are a linguist creating items for a meaning-preservation quiz about English phrasal "
    "verbs. Given a sentence using a target phrasal verb in a SPECIFIC sense, you write "
    "single-verb rewrites: replace the phrasal verb with ONE ordinary verb and adjust the "
    "grammar minimally so the result is a full, natural sentence.\n"
    "Produce:\n"
    "- correct: a verb whose meaning PRESERVES the phrasal verb's sense as used here.\n"
    "- a 'wrong-sense' distractor (if requested): a verb that correctly paraphrases the "
    "DIFFERENT sense of the same phrasal verb given to you — it would be right in another "
    "context but is WRONG here.\n"
    "- a 'topical' distractor (if requested): a verb drawn from the same TOPIC/DOMAIN as the "
    "sentence whose meaning is clearly DIFFERENT here. It must describe a different action/"
    "outcome than the phrasal verb — tempting only because of shared subject matter. E.g. for "
    "'paid off the loan' a good topical distractor is 'refinanced' or 'approved' (loan-related "
    "but a different act), NOT 'settled' (a synonym).\n"
    "CRUCIAL: every distractor must genuinely CHANGE the meaning — a careful reader who knows "
    "the words should judge it WRONG, not merely awkward. NEVER use a synonym of the correct "
    "verb or any verb that also preserves the meaning. Reply only with JSON."
)


def _gen_schema(types):
    return {
        "type": "object",
        "properties": {
            "correct": {
                "type": "object",
                "properties": {"verb": {"type": "string"}, "sentence": {"type": "string"},
                               "rationale": {"type": "string"}},
                "required": ["verb", "sentence", "rationale"], "additionalProperties": False,
            },
            "distractors": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {"type": {"enum": types}, "verb": {"type": "string"},
                                   "sentence": {"type": "string"}, "rationale": {"type": "string"}},
                    "required": ["type", "verb", "sentence", "rationale"],
                    "additionalProperties": False,
                },
            },
        },
        "required": ["correct", "distractors"], "additionalProperties": False,
    }


def run_generate():
    C.RESULTS_PARAPHRASE.mkdir(parents=True, exist_ok=True)
    cfg = C.load_config().get("paraphrase", {})
    model = cfg.get("model", "gpt")
    types = cfg.get("distractor_types", DISTRACTOR_TYPES)
    schema = _gen_schema(sorted(set(types)))
    seeds = _load_seeds()
    done = _load_jsonl(CANDIDATES)
    todo = [s for s in seeds if s["id"] not in done]
    print(f"[generate] {len(todo)} items (cached {len(done)}); model={model}; distractors={types}")

    with open(CANDIDATES, "a") as fh:
        for i, s in enumerate(todo, 1):
            user = (
                f'Original sentence: "{s["sentence"]}"\n'
                f'Target phrasal verb: "{s["pv"]}"\n'
                f'Intended sense HERE: {s["sense_here"]}\n'
                f'A DIFFERENT sense of "{s["pv"]}": {s["other_sense"]}\n\n'
                f"Produce the correct rewrite, and these distractors in this exact order: "
                f"{types}. For 'wrong-sense', base it on the different sense given above."
            )
            try:
                out = llm.query_json(GEN_SYSTEM, user, schema, model=model)
                cands = [{"cid": "c0", "type": "correct", **out["correct"]}]
                for j, d in enumerate(out["distractors"], 1):
                    cands.append({"cid": f"c{j}", "type": d["type"], "verb": d["verb"],
                                  "sentence": d["sentence"], "rationale": d.get("rationale", "")})
                rec = {"id": s["id"], "pv": s["pv"], "sentence": s["sentence"],
                       "sense_here": s["sense_here"], "other_sense": s["other_sense"],
                       "candidates": cands}
            except Exception as e:
                rec = {"id": s["id"], "pv": s["pv"], "sentence": s["sentence"],
                       "error": str(e)[:200], "candidates": []}
            fh.write(json.dumps(rec) + "\n"); fh.flush()
            done[s["id"]] = rec
            tags = " / ".join(f"{c['type']}:{c['verb']}" for c in rec["candidates"])
            print(f"  [{i}/{len(todo)}] {s['id']} {s['pv']:11s} -> {tags or rec.get('error','')}")

    # human validation sheet: one row per candidate, blank human columns
    recs = [done[s["id"]] for s in seeds if s["id"] in done]
    with open(VALIDATION_CSV, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "pv", "original_sentence", "sense_here", "cid", "intended_type",
                    "rewrite_verb", "rewrite_sentence", "human_preserves(y/n)", "human_note"])
        for r in recs:
            for c in r["candidates"]:
                w.writerow([r["id"], r["pv"], r["sentence"], r.get("sense_here", ""), c["cid"],
                            c["type"], c["verb"], c["sentence"], "", ""])
    print(f"\nwrote {CANDIDATES.name} and {VALIDATION_CSV.name}")
    print(f"NEXT: mark human_preserves (y for the meaning-preserving rewrite, n otherwise) in "
          f"{VALIDATION_CSV.name}, then: python pilot/paraphrase.py validate")


# =========================================================================== #
# subcommand: validate  (read the filled sheet -> gold, no API)
# =========================================================================== #
def run_validate():
    if not VALIDATION_CSV.exists():
        print(f"{VALIDATION_CSV.name} not found — run `generate` first.")
        return
    cand = _load_jsonl(CANDIDATES)
    rows = list(csv.DictReader(open(VALIDATION_CSV)))
    marks = {}  # id -> {cid: bool}
    unfilled = 0
    for r in rows:
        m = r["human_preserves(y/n)"].strip().lower()
        if m in ("y", "yes", "1", "true"):
            marks.setdefault(r["id"], {})[r["cid"]] = True
        elif m in ("n", "no", "0", "false"):
            marks.setdefault(r["id"], {})[r["cid"]] = False
        else:
            unfilled += 1

    gold_recs, warn = [], []
    for rid, rec in cand.items():
        cands = rec.get("candidates", [])
        if not cands:
            continue
        mk = marks.get(rid, {})
        for c in cands:
            c["gold_preserves"] = bool(mk.get(c["cid"], False))
        n_pres = sum(c["gold_preserves"] for c in cands)
        if rid not in marks or len(mk) < len(cands):
            warn.append(f"{rid}: incomplete marks ({len(mk)}/{len(cands)})")
        elif n_pres != 1:
            warn.append(f"{rid}: {n_pres} preserved (expected exactly 1)")
        gold_recs.append({"id": rid, "pv": rec["pv"], "sentence": rec["sentence"],
                          "sense_here": rec.get("sense_here", ""), "candidates": cands})

    GOLD.write_text("\n".join(json.dumps(r) for r in gold_recs) + "\n")
    ok = sum(1 for r in gold_recs
             if sum(c["gold_preserves"] for c in r["candidates"]) == 1
             and r["id"] not in {w.split(":")[0] for w in warn})
    print(f"validated {len(gold_recs)} items -> {GOLD.name}")
    print(f"  clean (exactly 1 preserved, fully marked): {ok}/{len(gold_recs)}")
    if unfilled:
        print(f"  {unfilled} candidate rows still unmarked")
    for wmsg in warn:
        print(f"  ! {wmsg}")
    if ok:
        print("\nNEXT: python pilot/paraphrase.py evaluate")


# =========================================================================== #
# subcommand: evaluate  (quiz the model: rate each rewrite 0-100)
# =========================================================================== #
EVAL_SYSTEM = (
    "You are rating how well each REWRITE preserves the meaning of the ORIGINAL sentence — "
    "specifically the meaning of the target phrasal verb as it is used there. Score each rewrite "
    "from 0 to 100: 100 = preserves the meaning exactly; 0 = completely changes or loses it. "
    "Judge each rewrite independently (ties are allowed). Reply only with JSON."
)
EVAL_SCHEMA = {
    "type": "object",
    "properties": {
        "ratings": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"label": {"type": "string"},
                               "score": {"type": "number", "minimum": 0, "maximum": 100},
                               "reason": {"type": "string"}},
                "required": ["label", "score", "reason"], "additionalProperties": False,
            },
        }
    },
    "required": ["ratings"], "additionalProperties": False,
}
_LABELS = "ABCDEFGH"


def run_evaluate():
    C.RESULTS_PARAPHRASE.mkdir(parents=True, exist_ok=True)
    if not GOLD.exists():
        print(f"{GOLD.name} not found — run `validate` first.")
        return
    model = C.load_config().get("paraphrase", {}).get("model", "gpt")
    gold = _load_jsonl(GOLD)
    items = [r for r in gold.values() if r.get("candidates")]
    done = _load_jsonl(EVAL)
    todo = [r for r in items if r["id"] not in done]
    print(f"[evaluate] {len(todo)} items (cached {len(done)}); model={model}")

    with open(EVAL, "a") as fh:
        for i, r in enumerate(todo, 1):
            cands = list(r["candidates"])
            rng = random.Random(int(r["id"].split("_")[1]))  # stable per-item shuffle
            rng.shuffle(cands)
            label_to_cid = {_LABELS[k]: c["cid"] for k, c in enumerate(cands)}
            shown = "\n".join(f'{_LABELS[k]}. "{c["sentence"]}"' for k, c in enumerate(cands))
            user = (f'Original sentence: "{r["sentence"]}"\n'
                    f'Target phrasal verb: "{r["pv"]}"\n\n'
                    f"Rewrites:\n{shown}\n\nRate how well each preserves the meaning (0-100).")
            try:
                out = llm.query_json(EVAL_SYSTEM, user, EVAL_SCHEMA, model=model)
                scores = {label_to_cid[x["label"].strip().upper()]: float(x["score"])
                          for x in out["ratings"] if x["label"].strip().upper() in label_to_cid}
            except Exception as e:
                scores = {}
                print(f"    ! {r['id']} error: {str(e)[:120]}")
            rec = {"id": r["id"], "pv": r["pv"], "sentence": r["sentence"],
                   "scores": scores,
                   "candidates": [{"cid": c["cid"], "type": c["type"], "verb": c["verb"],
                                   "gold_preserves": c.get("gold_preserves", False),
                                   "score": scores.get(c["cid"])} for c in r["candidates"]]}
            fh.write(json.dumps(rec) + "\n"); fh.flush()
            done[r["id"]] = rec
            bits = " ".join(f"{c['type'][:4]}:{c['score']}" for c in rec["candidates"])
            print(f"  [{i}/{len(todo)}] {r['id']} {r['pv']:11s} {bits}")

    _score(done, items)


def _score(done, items):
    rows = [done[r["id"]] for r in items
            if r["id"] in done and all(c["score"] is not None for c in done[r["id"]]["candidates"])]
    n = len(rows)
    if not n:
        print("no fully-scored items to summarize.")
        return

    top1 = margins = 0.0
    by_type_score = {}          # intended type -> [scores]
    fooled = {}                 # distractor type -> [bool beat the correct]
    per_item = []
    for r in rows:
        cands = r["candidates"]
        gold = [c for c in cands if c["gold_preserves"]]
        if not gold:
            continue
        best = max(cands, key=lambda c: c["score"])
        hit = best["gold_preserves"]
        top1 += hit
        best_gold = max(c["score"] for c in gold)
        distr = [c for c in cands if not c["gold_preserves"]]
        best_distr = max((c["score"] for c in distr), default=0.0)
        margins += best_gold - best_distr
        for c in cands:
            by_type_score.setdefault(c["type"], []).append(c["score"])
        # use the intended-correct candidate's score as the "correct" reference for fooling
        corr = next((c for c in cands if c["type"] == "correct"), gold[0])
        for c in distr:
            fooled.setdefault(c["type"], []).append(c["score"] >= corr["score"])
        per_item.append({"id": r["id"], "pv": r["pv"], "top1_hit": hit,
                         "margin": round(best_gold - best_distr, 1),
                         "scores": {c["type"]: c["score"] for c in cands}})

    m = len(per_item)
    out = {
        "n_items": m,
        "model": C.load_config().get("paraphrase", {}).get("model", "gpt"),
        "top1_accuracy": round(top1 / m, 3),
        "mean_margin": round(margins / m, 1),
        "mean_score_by_type": {t: round(sum(v) / len(v), 1) for t, v in sorted(by_type_score.items())},
        "fooled_rate_by_distractor": {t: round(sum(v) / len(v), 3) for t, v in sorted(fooled.items())},
        "per_item": per_item,
    }
    METRICS.write_text(json.dumps(out, indent=2))

    print(f"\n=== paraphrase probe (n={m}) ===")
    print(f"  top-1 accuracy (correct rated strictly highest): {out['top1_accuracy']:.0%}")
    print(f"  mean margin (best correct - best distractor)    : {out['mean_margin']}")
    print(f"  mean score by candidate type:")
    for t, v in out["mean_score_by_type"].items():
        print(f"    {t:12s} {v}")
    print(f"  distractor fooling rate (scored >= correct):")
    for t, v in out["fooled_rate_by_distractor"].items():
        print(f"    {t:12s} {v:.0%}")
    print(f"\nwrote {METRICS.name}")


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description="Paraphrase-substitution PV-understanding probe.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("generate", help="LLM proposes rewrites for the curated seeds (LLM calls)")
    sub.add_parser("validate", help="read the filled validation sheet -> gold (no API)")
    sub.add_parser("evaluate", help="quiz the model: rate each rewrite 0-100 -> metrics (LLM calls)")
    args = ap.parse_args()

    if args.cmd == "generate":
        run_generate()
    elif args.cmd == "validate":
        run_validate()
    elif args.cmd == "evaluate":
        run_evaluate()


if __name__ == "__main__":
    main()
