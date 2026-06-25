"""Token-level typology dry-run on naturalistic GUM occurrences (the feasibility-closing step).

Runs the decomposed + particle-function typology over each real PV occurrence from
corpus_items.jsonl, then writes:
  - results/corpus_typology.jsonl   full structured output
  - results/corpus_validation.csv   model output + BLANK columns for the human validator
  - results/corpus_summary.md       readable preview + particle-function distribution

The human fills `human_verdict` (ok / fix) and, if fixing, `human_particle_function` +
`human_verb_ok`; `score_corpus.py` then reads it back for the first token-level agreement number.

Run: python pilot/run_corpus.py        # ~80 API calls, resumable
"""
from __future__ import annotations
import csv, json
from collections import defaultdict
import common as C
import typology as T

ITEMS = C.DATA_DIR / "corpus_items.jsonl"
OUT_JSONL = C.RESULTS_CORPUS / "corpus_typology.jsonl"
OUT_CSV = C.RESULTS_CORPUS / "corpus_validation.csv"
OUT_MD = C.RESULTS_CORPUS / "corpus_summary.md"


def load_done():
    done = {}
    if OUT_JSONL.exists():
        for line in OUT_JSONL.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                done[r["id"]] = r
    return done


def main():
    C.RESULTS_CORPUS.mkdir(parents=True, exist_ok=True)
    model = C.load_config()["probe"]["model"]
    items = C.load_items(ITEMS)
    done = load_done()
    todo = [it for it in items if it["id"] not in done]
    print(f"[corpus] {len(todo)} to run (done {len(done)}); model={model}")

    with open(OUT_JSONL, "a") as fh:
        for i, it in enumerate(todo, 1):
            v, p = it["verb"], it["particle"]
            user = (f'Sentence: "{it["sentence"]}"\nTarget phrasal verb: "{it["pv"]}" '
                    f'(verb="{v}" appearing as "{it.get("verb_surface", v)}", particle="{p}"). '
                    "Decompose its use in this sentence.")
            try:
                r = T.elicit(T.SYSTEM_TOKEN, user, model)
            except Exception as e:
                r = {"verb_contribution": None, "particle_function": "ERROR",
                     "overall": "ERROR", "particle_analysis": str(e)[:150], "verb_analysis": ""}
            rec = {"id": it["id"], "pv": it["pv"], "sentence": it["sentence"], **r}
            fh.write(json.dumps(rec) + "\n"); fh.flush()
            done[it["id"]] = rec
            print(f"  [{i}/{len(todo)}] {it['pv']:16s} vc={r['verb_contribution']}  "
                  f"{r['particle_function']:<20} -> {r['overall']}")

    recs = [done[it["id"]] for it in items if it["id"] in done]

    # validation CSV (blank human columns)
    with open(OUT_CSV, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "pv", "sentence", "verb_contribution", "particle_function",
                    "overall", "particle_analysis", "verb_analysis",
                    "human_verdict(ok/fix)", "human_verb_ok(y/n)", "human_particle_function"])
        for r in recs:
            w.writerow([r["id"], r["pv"], r["sentence"], r["verb_contribution"],
                        r["particle_function"], r["overall"],
                        r.get("particle_analysis", ""), r.get("verb_analysis", ""), "", "", ""])

    # readable summary
    dist = defaultdict(int)
    for r in recs:
        dist[r["particle_function"]] += 1
    lines = ["# Corpus token-level typology — dry-run preview\n",
             f"n = {len(recs)} naturalistic GUM occurrences · model = {model}\n",
             f"particle_function distribution: {dict(dist)}\n",
             "| id | pv | verb_contribution | particle_function | overall | sentence |",
             "|---|---|---|---|---|---|"]
    for r in recs:
        s = r["sentence"].replace("|", "\\|")
        s = (s[:80] + "…") if len(s) > 80 else s
        lines.append(f"| {r['id']} | {r['pv']} | {r['verb_contribution']} | "
                     f"{r['particle_function']} | {r['overall']} | {s} |")
    OUT_MD.write_text("\n".join(lines) + "\n")

    print(f"\nparticle_function distribution: {dict(dist)}")
    print(f"wrote {OUT_JSONL.name}, {OUT_CSV.name}, {OUT_MD.name}")
    print(f"\nNEXT: open {OUT_CSV} and fill human_verdict for a slice, then run score_corpus.py")


if __name__ == "__main__":
    main()
