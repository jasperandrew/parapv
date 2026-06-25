"""Read back the human-validated corpus sheet -> first TOKEN-LEVEL agreement numbers.

Reads results/corpus_validation.csv after the validator fills, per reviewed row:
  human_verdict           : 'ok'  (model right on both axes)  or  'fix'
  human_verb_ok(y/n)      : (only if fixing) was verb_contribution direction acceptable?
  human_particle_function : (only if fixing) the correct particle_function

Reports, over reviewed rows only: overall-ok rate, verb-axis accuracy, and
particle_function exact-match accuracy (the noisy axis we most want a token number for).

Run: python pilot/score_corpus.py
"""
from __future__ import annotations
import csv
import common as C

CSV = C.RESULTS_CORPUS / "corpus_validation.csv"
FUNCS = {"idiomatic", "aspectual-completive", "spatial-directional"}


def main():
    rows = list(csv.DictReader(open(CSV)))
    reviewed = [r for r in rows if r["human_verdict(ok/fix)"].strip().lower() in ("ok", "fix")]
    if not reviewed:
        print(f"No reviewed rows yet. Fill human_verdict in {CSV} for a slice, then rerun.")
        return

    n = len(reviewed)
    ok = sum(1 for r in reviewed if r["human_verdict(ok/fix)"].strip().lower() == "ok")

    # particle_function exact match: ok -> model right; fix -> compare to human label if given
    pf_match = pf_total = 0
    verb_ok = verb_total = 0
    for r in reviewed:
        verdict = r["human_verdict(ok/fix)"].strip().lower()
        model_pf = r["particle_function"].strip()
        if verdict == "ok":
            pf_match += 1; pf_total += 1
            verb_ok += 1; verb_total += 1
        else:
            hpf = r["human_particle_function"].strip()
            if hpf in FUNCS:
                pf_total += 1
                pf_match += (hpf == model_pf)
            hv = r["human_verb_ok(y/n)"].strip().lower()
            if hv in ("y", "n"):
                verb_total += 1
                verb_ok += (hv == "y")

    print(f"reviewed: {n} / {len(rows)} rows")
    print(f"overall-ok rate              : {ok/n:.0%}  ({ok}/{n})")
    if verb_total:
        print(f"verb-axis acceptable         : {verb_ok/verb_total:.0%}  ({verb_ok}/{verb_total})")
    if pf_total:
        print(f"particle_function exact-match: {pf_match/pf_total:.0%}  ({pf_match}/{pf_total})")
    fixes = [r for r in reviewed if r["human_verdict(ok/fix)"].strip().lower() == "fix"]
    if fixes:
        print("\nfixes (model -> human):")
        for r in fixes:
            print(f"  [{r['id']}] {r['pv']:14s} pf {r['particle_function']} -> "
                  f"{r['human_particle_function'] or '?'}   | {r['sentence'][:60]}")


if __name__ == "__main__":
    main()
