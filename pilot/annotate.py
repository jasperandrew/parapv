"""Interactive one-at-a-time annotator for the blind validation (no spreadsheet needed).

Presents each PV-in-sentence, takes your particle_function + verb_literal judgment, and writes
into results/corpus/corpus_blind.csv (so `blind_validate.py --score` reads it). Model output is
never shown (blind protocol). Resumable: already-annotated rows are skipped on the next run.

  python pilot/annotate.py            # original blind slice (corpus_blind.csv)
  python pilot/annotate.py --fresh    # out-of-sample re-validation slice (corpus_blind_fresh.csv)

Per item:  particle function -> [s]patial  [a]spectual  [i]diomatic  ( x = ambiguous/skip )
           verb sense       -> [l]iteral  [p]artly-bleached  [i]diomatic
Commands:  b = back   ? = rubric   q = save & quit
"""
from __future__ import annotations
import csv, sys
import common as C
import blind_validate as B
import fresh_slice as F

AMBIG = "ambiguous"  # sentinel written to particle column; --score counts it as skipped
TTY = sys.stdout.isatty()

# which slice to drive — rebound by main() when --fresh is passed
CSV_PATH = B.BLIND_CSV
SCORE = B.score


def c(s, code):  # ansi color, no-op when not a tty
    return f"\033[{code}m{s}\033[0m" if TTY else s


def highlight(sentence, verb_surface, verb_lemma, particle):
    """Color the verb (cyan) and particle (yellow) by their EXACT surface words.

    Matches whole words only — no trailing \\w* — so `off` no longer eats `offense` and `in`
    no longer eats `information`. The verb is found by its inflected surface form
    (`took`/`built`/`woke`), since the lemma pattern misses irregular/e-drop forms.

    When a word repeats (`...coming with comics... coming up...`, two `out`s), we pick the
    verb+particle PAIR that sit closest together — the particle right after its own verb — so
    the highlight tracks the actual phrasal verb rather than the first stray match. Without token
    offsets in the data, adjacency is the reliable cue (the tagged PV is the verb that has the
    particle next to it).
    """
    import re
    toks = [(m.group(0), m.start(), m.end()) for m in re.finditer(r"\w+", sentence)]
    low = [t[0].lower() for t in toks]

    def idxs(word):
        return [i for i, w in enumerate(low) if word and w == word.lower()]

    vset = idxs(verb_surface) or idxs(verb_lemma)  # surface first; lemma fallback (old sheets)
    pset = [i for i in idxs(particle)]
    spans = []
    if vset and pset:
        # verb occurrence whose nearest FOLLOWING particle is closest; else first verb + particle
        pairs = [(min(p for p in pset if p > v) - v, v) for v in vset if any(p > v for p in pset)]
        if pairs:
            gap, vi = min(pairs)
            pj = min(p for p in pset if p > vi)
        else:
            vi, pj = vset[0], pset[0]
        spans = [(*toks[vi][1:], "1;36"), (*toks[pj][1:], "1;33")]
    elif vset:
        spans = [(*toks[vset[0]][1:], "1;36")]
    elif pset:
        spans = [(*toks[pset[0]][1:], "1;33")]
    for s, e, code in sorted(spans, reverse=True):  # right-to-left keeps offsets valid
        sentence = sentence[:s] + c(sentence[s:e], code) + sentence[e:]
    return sentence


def load():
    if not CSV_PATH.exists():
        print(f"{CSV_PATH.name} not found — generate it first "
              f"(blind_validate.py --make, or fresh_slice.py --make).")
        sys.exit(1)
    rows = list(csv.DictReader(open(CSV_PATH)))
    return rows


def save(rows):
    with open(CSV_PATH, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader(); w.writerows(rows)


def is_done(r):
    return bool(r["your_particle_function"].strip())


def ask(prompt):
    try:
        return input(prompt).strip().lower()
    except (EOFError, KeyboardInterrupt):
        return "q"


def annotate_one(r, pos, total, done, ambig):
    bar = c(f"[ {pos+1}/{total}  done {done}  ambiguous {ambig} ]", "1")
    print("\n" + "=" * 72)
    print(f" {bar}    " + c("(b=back  ?=rubric  q=save&quit)", "2"))
    print("-" * 72)
    print(" PV:  " + c(r["pv"], "1;32"))
    print('  "' + highlight(r["sentence"], r.get("verb_surface", ""),
                            r["verb"], r["particle"]) + '"')
    if is_done(r):
        cur = f'{r["your_particle_function"]} / {r["your_verb_sense"]}'
        print(c(f"  (already annotated: {cur} — re-enter to change)", "2"))
    print("-" * 72)

    while True:  # particle function
        a = ask(" particle function  [1/s]patial  [2/a]spectual  [3/i]diomatic  (x=ambiguous): ")
        if a in ("q", "b"):
            return a
        if a == "?":
            print(B.RUBRIC); continue
        if a in ("x", "skip", "-"):
            return "ambig"
        pf = B._norm_pf(a)
        if pf:
            break
        print(c("   ? not recognized — use 1 / 2 / 3 or s / a / i (or x).", "31"))
    while True:  # verb sense (3-point ordinal)
        v = ask(f" verb '{c(r['verb'],'1;36')}' sense?  [1/l]iteral  [2/p]artly-bleached  [3/i]diomatic: ")
        if v == "q":
            return "q"
        if v == "b":
            return annotate_one(r, pos, total, done, ambig)  # redo this item
        vb = B._norm_verb(v)
        if vb:
            r["your_particle_function"] = pf
            r["your_verb_sense"] = vb
            return "ok"
        print(c("   ? use 1 / 2 / 3 or l / p / i.", "31"))


def main():
    global CSV_PATH, SCORE
    resume = "python pilot/annotate.py"
    if "--fresh" in sys.argv[1:]:
        CSV_PATH, SCORE = F.FRESH_CSV, F.score
        resume = "python pilot/annotate.py --fresh"
    rows = load()
    total = len(rows)
    # start at first not-done
    pos = next((i for i, r in enumerate(rows) if not is_done(r)), total)
    if pos == total:
        print(c("All rows already annotated.", "1;32"))
    while pos < total:
        done = sum(is_done(r) and rows[i]["your_particle_function"] != AMBIG
                   for i, r in enumerate(rows))
        ambig = sum(r["your_particle_function"] == AMBIG for r in rows)
        res = annotate_one(rows[pos], pos, total, done, ambig)
        if res == "q":
            save(rows); print(c(f"\nsaved. resume anytime with: {resume}", "1;32"))
            break
        if res == "b":
            pos = max(0, pos - 1); continue
        if res == "ambig":
            rows[pos]["your_particle_function"] = AMBIG
            rows[pos]["your_verb_sense"] = ""
        save(rows)
        # advance to next not-done (forward); if none, finish
        nxt = next((i for i in range(pos + 1, total) if not is_done(rows[i])), total)
        pos = nxt
    else:
        save(rows)
        print(c("\nDone — all rows annotated.", "1;32"))

    print("\n" + "-" * 72)
    SCORE()  # show current agreement numbers (fresh slice scored vs v2)


if __name__ == "__main__":
    main()
