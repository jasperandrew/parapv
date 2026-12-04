"""Phase 2 — token-level validation on naturalistic GUM text (the feasibility-closing phase).

One script, the whole corpus pipeline as subcommands:

  python pilot/corpus.py extract                 # GUM compound:prt -> data/corpus_*.jsonl (no API)
  python pilot/corpus.py run                      # token-level typology over the sample (LLM calls)
  python pilot/corpus.py verdict                  # read back the ok/fix sheet -> agreement (no API)
  python pilot/corpus.py blind --make             # write the blind annotation sheet (no API)
  python pilot/corpus.py blind --score            # score the blind sheet vs model (no API)
  python pilot/corpus.py annotate [--fresh]       # interactive blind annotator (no API)
  python pilot/corpus.py fresh --make             # sample a fresh non-overlapping slice + run v2 (LLM)
  python pilot/corpus.py fresh --score            # score the fresh slice vs v2 (no API)
  python pilot/corpus.py pairs --make             # enumerate repeated PV lemmas in GUM (no API)
  python pilot/corpus.py pairs --run              # annotate every enumerated token (LLM calls)
  python pilot/corpus.py pairs --select           # retain strict high/low within-PV contrasts (no API)
  python pilot/corpus.py pairs --review           # make blinded human review sheet (no API)

`blind`/`annotate` give the anchoring-free agreement number (model output hidden); `verdict` is
the quicker ok/fix protocol vs the shown model; `fresh` is the out-of-sample re-validation of the
decoupled (v2) token prompt.

`pairs` is the corpus-first minimal-pair workflow. It never asks an LLM to invent a
pair: it groups naturally occurring GUM tokens by PV lemma, scores each token with
the fixed typology prompt, then selects only opposing compositionality ratings.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import re
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

import common as C
from typology import derive_overall, PARTICLE_FUNCS, SYSTEM_TOKEN, elicit
from calibration import quadratic_weighted_kappa, spearman, ORD

# shared artifact: the v1 token-level model cache (run produces it; blind scores against it)
CORPUS_TYPOLOGY_JSONL = C.RESULTS_CORPUS / "corpus_typology.jsonl"


# =========================================================================== #
# subcommand: extract  (GUM compound:prt -> corpus_pvs.jsonl + corpus_items.jsonl)
# =========================================================================== #
GUM = C.PROJECT_DIR / "data" / "external" / "gum"
GUM_FILES = [GUM / "en_gum-ud-dev.conllu", GUM / "en_gum-ud-test.conllu"]
# Kept separate from GUM_FILES so the validated dev/test pilot artifacts remain stable.
DISCOVERY_GUM_FILES = [GUM / "en_gum-ud-train.conllu", *GUM_FILES]
FULL_OUT = C.DATA_DIR / "corpus_pvs.jsonl"
SAMPLE_OUT = C.DATA_DIR / "corpus_items.jsonl"
DISCOVERY_OUT = C.DATA_DIR / "corpus_discovery_pvs.jsonl"
N_SAMPLE = 80


def parse_conllu(path):
    """Yield (sent_id, text, [token dicts]) per sentence."""
    sid, text, toks = None, None, {}
    for line in path.read_text().splitlines():
        if line.startswith("# sent_id"):
            sid = line.split("=", 1)[1].strip()
        elif line.startswith("# text"):
            text = line.split("=", 1)[1].strip()
        elif not line.strip():
            if toks:
                yield sid, text, toks
            sid, text, toks = None, None, {}
        elif not line.startswith("#"):
            c = line.split("\t")
            if "-" in c[0] or "." in c[0]:  # skip multiword-token ranges / empty nodes
                continue
            toks[c[0]] = {"id": c[0], "form": c[1], "lemma": c[2], "upos": c[3],
                          "head": c[6], "deprel": c[7]}
    if toks:
        yield sid, text, toks


def extract(files=GUM_FILES):
    out = []
    seen = set()
    for path in files:
        for sid, text, toks in parse_conllu(path):
            for t in toks.values():
                if t["deprel"] != "compound:prt":
                    continue
                head = toks.get(t["head"])
                if not head or head["upos"] not in ("VERB", "AUX"):
                    continue
                verb_lemma = head["lemma"].lower()
                particle = t["form"].lower()
                pv = f"{verb_lemma} {particle}"
                key = (sid, head["id"], t["id"])
                if key in seen or not text:
                    continue
                seen.add(key)
                out.append({"sent_id": sid, "pv": pv, "verb": verb_lemma,
                            "verb_surface": head["form"], "particle": particle,
                            "sentence": text})
    return out


def sample(rows, n):
    """Round-robin by particle for a diverse sample, capped at ~3 per distinct PV."""
    rng = random.Random(0)
    by_part = defaultdict(list)
    rng.shuffle(rows)
    per_pv = defaultdict(int)
    for r in rows:
        if per_pv[r["pv"]] < 3:
            by_part[r["particle"]].append(r)
            per_pv[r["pv"]] += 1
    parts = sorted(by_part)
    picked, i = [], 0
    while len(picked) < min(n, sum(len(v) for v in by_part.values())):
        p = parts[i % len(parts)]
        if by_part[p]:
            picked.append(by_part[p].pop(0))
        i += 1
        if i > 10000:
            break
    return picked


def run_extract():
    rows = extract()
    FULL_OUT.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    samp = sample(rows, N_SAMPLE)
    for i, r in enumerate(samp):
        r["id"] = f"gum_{i:03d}"
    SAMPLE_OUT.write_text("\n".join(json.dumps(r) for r in samp) + "\n")

    parts = defaultdict(int)
    pvs = set()
    for r in rows:
        parts[r["particle"]] += 1
        pvs.add(r["pv"])
    print(f"extracted {len(rows)} occurrences · {len(pvs)} distinct PVs · "
          f"{len(parts)} particles")
    print("particle counts:", dict(sorted(parts.items(), key=lambda x: -x[1])))
    print(f"\nsampled {len(samp)} -> {SAMPLE_OUT.name}")
    sp = defaultdict(int)
    for r in samp:
        sp[r["particle"]] += 1
    print("sample particle spread:", dict(sorted(sp.items(), key=lambda x: -x[1])))
    print("\nexamples:")
    for r in samp[:6]:
        print(f"  [{r['pv']}] {r['sentence'][:90]}")


# =========================================================================== #
# subcommand: run  (token-level typology over the GUM sample)
# =========================================================================== #
RUN_ITEMS = C.DATA_DIR / "corpus_items.jsonl"
RUN_CSV = C.RESULTS_CORPUS / "corpus_validation.csv"
RUN_MD = C.RESULTS_CORPUS / "corpus_summary.md"


def _run_load_done():
    done = {}
    if CORPUS_TYPOLOGY_JSONL.exists():
        for line in CORPUS_TYPOLOGY_JSONL.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                done[r["id"]] = r
    return done


def run_run():
    C.RESULTS_CORPUS.mkdir(parents=True, exist_ok=True)
    model = C.load_config()["probe"]["model"]
    items = C.load_items(RUN_ITEMS)
    done = _run_load_done()
    todo = [it for it in items if it["id"] not in done]
    print(f"[corpus] {len(todo)} to run (done {len(done)}); model={model}")

    with open(CORPUS_TYPOLOGY_JSONL, "a") as fh:
        for i, it in enumerate(todo, 1):
            v, p = it["verb"], it["particle"]
            user = (f'Sentence: "{it["sentence"]}"\nTarget phrasal verb: "{it["pv"]}" '
                    f'(verb="{v}" appearing as "{it.get("verb_surface", v)}", particle="{p}"). '
                    "Decompose its use in this sentence.")
            try:
                r = elicit(SYSTEM_TOKEN, user, model)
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
    with open(RUN_CSV, "w", newline="") as f:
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
    RUN_MD.write_text("\n".join(lines) + "\n")

    print(f"\nparticle_function distribution: {dict(dist)}")
    print(f"wrote {CORPUS_TYPOLOGY_JSONL.name}, {RUN_CSV.name}, {RUN_MD.name}")
    print(f"\nNEXT: open {RUN_CSV} and fill human_verdict for a slice, then: corpus.py verdict")


# =========================================================================== #
# subcommand: verdict  (read back the human ok/fix sheet -> agreement)
# =========================================================================== #
VERDICT_CSV = C.RESULTS_CORPUS / "corpus_validation.csv"
VERDICT_FUNCS = {"idiomatic", "aspectual-completive", "spatial-directional"}


def run_verdict():
    rows = list(csv.DictReader(open(VERDICT_CSV)))
    reviewed = [r for r in rows if r["human_verdict(ok/fix)"].strip().lower() in ("ok", "fix")]
    if not reviewed:
        print(f"No reviewed rows yet. Fill human_verdict in {VERDICT_CSV} for a slice, then rerun.")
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
            if hpf in VERDICT_FUNCS:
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


# =========================================================================== #
# blind validation shared bits  (used by `blind`, `annotate`, and `fresh`)
# =========================================================================== #
NOISE = {"like", "to", "thru"}
BLIND_CSV = C.RESULTS_CORPUS / "corpus_blind.csv"
BLIND_INSTRUCTIONS = C.RESULTS_CORPUS / "corpus_blind_INSTRUCTIONS.md"
BLIND_METRICS = C.RESULTS_CORPUS / "corpus_blind_metrics.json"

PF_ALIASES = {
    "spatial-directional": "spatial-directional", "spatial": "spatial-directional",
    "directional": "spatial-directional", "s": "spatial-directional", "1": "spatial-directional",
    "aspectual-completive": "aspectual-completive", "aspectual": "aspectual-completive",
    "completive": "aspectual-completive", "a": "aspectual-completive", "2": "aspectual-completive",
    "idiomatic": "idiomatic", "idiom": "idiomatic", "i": "idiomatic", "3": "idiomatic",
}
# verb axis: 3-point ordinal (low -> high literal), mapped to a verb_contribution value so the
# derived overall is computed by the SAME rule as the model.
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


def _norm_pf(s): return PF_ALIASES.get(s.strip().lower())
def _norm_verb(s): return VERB_ALIASES.get(s.strip().lower())


# =========================================================================== #
# subcommand: pairs  (corpus-first same-PV contrast discovery)
# =========================================================================== #
PAIR_ITEMS = C.DATA_DIR / "corpus_multisense_items.jsonl"
PAIR_RATINGS = C.RESULTS_CORPUS / "corpus_multisense_typology.jsonl"
PAIR_CANDIDATES = C.RESULTS_CORPUS / "corpus_multisense_pair_candidates.jsonl"
PAIR_REVIEW = C.RESULTS_CORPUS / "corpus_multisense_pair_review.csv"
PAIR_REVIEW_INSTRUCTIONS = C.RESULTS_CORPUS / "corpus_multisense_pair_review_INSTRUCTIONS.md"


def _pair_paths(full_corpus):
    """Keep full-corpus discovery separate from the validated dev/test pilot."""
    if not full_corpus:
        return PAIR_ITEMS, PAIR_RATINGS, PAIR_CANDIDATES, PAIR_REVIEW, PAIR_REVIEW_INSTRUCTIONS
    return (
        C.DATA_DIR / "corpus_discovery_multisense_items.jsonl",
        C.RESULTS_CORPUS / "corpus_discovery_multisense_typology.jsonl",
        C.RESULTS_CORPUS / "corpus_discovery_pair_candidates.jsonl",
        C.RESULTS_CORPUS / "corpus_discovery_pair_review.csv",
        C.RESULTS_CORPUS / "corpus_discovery_pair_review_INSTRUCTIONS.md",
    )


def _pair_load_ratings(ratings_path):
    if not ratings_path.exists():
        return {}
    return {r["id"]: r for r in
            (json.loads(line) for line in ratings_path.read_text().splitlines() if line.strip())}


def pairs_make(full_corpus=False):
    """Enumerate every non-noise GUM token whose PV lemma occurs at least twice."""
    items_path, _, _, _, _ = _pair_paths(full_corpus)
    if items_path.exists():
        print(f"REFUSING to overwrite {items_path.name}; remove it to regenerate.")
        return
    source = FULL_OUT
    if full_corpus:
        if not DISCOVERY_OUT.exists():
            missing = [p.name for p in DISCOVERY_GUM_FILES if not p.exists()]
            if missing:
                print(f"Missing GUM files: {', '.join(missing)}")
                return
            extracted = extract(DISCOVERY_GUM_FILES)
            DISCOVERY_OUT.write_text("\n".join(json.dumps(r) for r in extracted) + "\n")
            print(f"wrote {DISCOVERY_OUT.name}: {len(extracted)} all-split GUM PV occurrences")
        source = DISCOVERY_OUT
    rows = [r for r in C.load_items(source) if r["particle"] not in NOISE]
    counts = defaultdict(int)
    for r in rows:
        counts[r["pv"]] += 1
    selected = [r for r in rows if counts[r["pv"]] >= 2]
    for i, r in enumerate(selected):
        r["id"] = f"gum_ms_{i:03d}"
    items_path.write_text("\n".join(json.dumps(r) for r in selected) + "\n")
    print(f"wrote {items_path.name}: {len(selected)} occurrences from "
          f"{len({r['pv'] for r in selected})} repeated PV lemmas")
    print("These are corpus candidates, not yet sense-distinct or human-validated.")


def pairs_run(limit=None, full_corpus=False, workers=1):
    """Score the enumerated corpus candidates, appending only missing IDs."""
    items_path, ratings_path, _, _, _ = _pair_paths(full_corpus)
    if not items_path.exists():
        print(f"{items_path.name} not found; run: python pilot/corpus.py pairs --make" +
              (" --full" if full_corpus else ""))
        return
    C.RESULTS_CORPUS.mkdir(parents=True, exist_ok=True)
    model = C.load_config()["probe"]["model"]
    items = C.load_items(items_path)
    done = _pair_load_ratings(ratings_path)
    todo = [r for r in items if r["id"] not in done or done[r["id"]].get("particle_function") == "ERROR"]
    if limit is not None:
        todo = todo[:limit]
    n_ok = len(done) - sum(r.get("particle_function") == "ERROR" for r in done.values())
    print(f"[pairs] scoring {len(todo)} tokens (cached {n_ok}; retrying errors); model={model}")
    def score(it):
        try:
            user = (f'Sentence: "{it["sentence"]}"\nTarget phrasal verb: "{it["pv"]}" '
                    f'(verb="{it["verb"]}" appearing as "{it.get("verb_surface", it["verb"])}", '
                    f'particle="{it["particle"]}"). Decompose its use in this sentence.')
            return {**it, **elicit(SYSTEM_TOKEN, user, model), "model": model}
        except Exception as e:
            return {**it, "verb_contribution": None, "particle_function": "ERROR",
                    "overall": "ERROR", "particle_analysis": str(e)[:160],
                    "verb_analysis": "", "model": model}

    with open(ratings_path, "a") as fh, ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(score, it) for it in todo]
        for i, future in enumerate(as_completed(futures), 1):
            rec = future.result()
            fh.write(json.dumps(rec) + "\n"); fh.flush()
            print(f"  [{i}/{len(todo)}] {rec['pv']:16s} vc={rec['verb_contribution']}  "
                  f"{rec['particle_function']:<20} -> {rec['overall']}")


def _is_high_contrast(r):
    return (isinstance(r.get("verb_contribution"), (int, float)) and
            r["verb_contribution"] >= 0.67 and
            r.get("particle_function") == "spatial-directional" and
            r.get("overall") == "compositional")


def _is_low_contrast(r):
    return (isinstance(r.get("verb_contribution"), (int, float)) and
            r["verb_contribution"] <= 0.33 and
            r.get("particle_function") in {"aspectual-completive", "idiomatic"} and
            r.get("overall") == "non-compositional")


def pairs_select(same_surface=False, full_corpus=False):
    """Write all strict within-lemma high/low corpus contrasts, ranked by score gap."""
    items_path, ratings_path, candidates_path, _, _ = _pair_paths(full_corpus)
    if not items_path.exists() or not ratings_path.exists():
        print("Need corpus candidates and ratings first: pairs --make, then pairs --run.")
        return
    groups = defaultdict(list)
    for r in _pair_load_ratings(ratings_path).values():
        if _is_high_contrast(r) or _is_low_contrast(r):
            groups[r["pv"]].append(r)
    candidates = []
    for pv, rows in groups.items():
        for high in (r for r in rows if _is_high_contrast(r)):
            for low in (r for r in rows if _is_low_contrast(r)):
                if same_surface and high.get("verb_surface", "").lower() != low.get("verb_surface", "").lower():
                    continue
                candidates.append({
                    "pv": pv,
                    "same_verb_surface": high.get("verb_surface", "").lower() == low.get("verb_surface", "").lower(),
                    "verb_contribution_gap": round(high["verb_contribution"] - low["verb_contribution"], 3),
                    "high": high,
                    "low": low,
                })
    candidates.sort(key=lambda r: (-r["verb_contribution_gap"], r["pv"], r["high"]["id"], r["low"]["id"]))
    # One GUM sentence can contain the same PV more than once. Keep its strongest
    # token-level contrast once, rather than presenting duplicated sentence pairs.
    unique = {}
    for candidate in candidates:
        key = (candidate["pv"], candidate["high"]["sentence"], candidate["low"]["sentence"])
        unique.setdefault(key, candidate)
    # A high-frequency PV may yield many equivalent high×low combinations. The
    # study unit is one strongest contrast per lemma, not every cross-product.
    best_by_pv = {}
    for candidate in unique.values():
        pv = candidate["pv"]
        if (pv not in best_by_pv or
                candidate["verb_contribution_gap"] > best_by_pv[pv]["verb_contribution_gap"]):
            best_by_pv[pv] = candidate
    candidates = sorted(best_by_pv.values(),
                        key=lambda r: (-r["verb_contribution_gap"], r["pv"]))
    candidates_path.write_text("\n".join(json.dumps(r) for r in candidates) +
                               ("\n" if candidates else ""))
    mode = "same verb surface only" if same_surface else "all inflections"
    print(f"wrote {len(candidates)} strict high/low pairs -> {candidates_path.name} ({mode})")
    print("Next: blind human annotation of selected pairs before training or evaluation.")


def pairs_review(full_corpus=False):
    """Make a blinded human review sheet for the deterministic candidate set."""
    _, ratings_path, candidates_path, review_path, instructions_path = _pair_paths(full_corpus)
    if not candidates_path.exists():
        print("No selected candidates yet; run: python pilot/corpus.py pairs --select")
        return
    if review_path.exists():
        print(f"REFUSING to overwrite {review_path.name}; remove it to regenerate.")
        return
    candidates = [json.loads(line) for line in candidates_path.read_text().splitlines() if line.strip()]
    rng = random.Random(0)
    with open(review_path, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["id", "pv", "verb", "particle", "sentence_a", "sentence_b",
                         "a_particle_function", "a_verb_sense", "b_particle_function",
                         "b_verb_sense", "different_senses(y/n)",
                         "same_verb_particle_construction(y/n)", "notes"])
        for i, candidate in enumerate(candidates):
            left, right = candidate["high"], candidate["low"]
            if rng.choice((False, True)):
                left, right = right, left
            verb, particle = C.split_pv(candidate["pv"])
            writer.writerow([f"pair_{i:03d}", candidate["pv"], verb, particle,
                             left["sentence"], right["sentence"], "", "", "", "", "", "", ""])
    instructions_path.write_text(f"""# Blinded Candidate Review

Do not inspect `{ratings_path.name}` or `{candidates_path.name}`
while completing this sheet. For each sentence independently, apply the corpus blind rubric:

- `particle_function`: spatial-directional | aspectual-completive | idiomatic
- `verb_sense`: literal | partly-bleached | idiomatic

Then mark whether the two sentences select different senses and whether they use the same
verb-particle construction. Mark the latter `n` if one use requires an added preposition or
complement construction that changes the target (for example, `come up with`). Leave genuinely
ambiguous cases blank and explain why in `notes`.
""")
    print(f"wrote blinded review sheet -> {review_path.name}")
    print(f"wrote instructions -> {instructions_path.name}")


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
When done: `python pilot/corpus.py blind --score`
"""


# =========================================================================== #
# subcommand: blind  (--make / --score)
# =========================================================================== #
def blind_make():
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
    BLIND_INSTRUCTIONS.write_text(RUBRIC)
    print(f"wrote {BLIND_CSV}  ({len(rows)} rows, {len(NOISE)}-particle noise excluded)")
    print(f"wrote {BLIND_INSTRUCTIONS}\nFill the two columns, then: python pilot/corpus.py blind --score")


def blind_score():
    model = {r["id"]: r for r in
             (json.loads(l) for l in CORPUS_TYPOLOGY_JSONL.read_text().splitlines())}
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
    BLIND_METRICS.write_text(json.dumps(out, indent=2))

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
    print(f"  {len(out['disagreements'])} disagreements -> {BLIND_METRICS.name}")


# =========================================================================== #
# subcommand: fresh  (--make / --score)  out-of-sample re-validation of the v2 prompt
# =========================================================================== #
FRESH_ITEMS = C.DATA_DIR / "corpus_items_fresh.jsonl"
FRESH_V2 = C.RESULTS_CORPUS / "corpus_typology_fresh.jsonl"
FRESH_CSV = C.RESULTS_CORPUS / "corpus_blind_fresh.csv"
FRESH_INSTR = C.RESULTS_CORPUS / "corpus_blind_fresh_INSTRUCTIONS.md"
FRESH_METRICS = C.RESULTS_CORPUS / "corpus_blind_fresh_metrics.json"
N_FRESH = 50


def _fresh_key(r):
    return (r["sent_id"], r["verb"], r["particle"], r["sentence"])


def sample_fresh(n):
    """Round-robin by particle (cap 3/PV) over occurrences NOT in corpus_items.jsonl."""
    used = {_fresh_key(r) for r in C.load_items(C.DATA_DIR / "corpus_items.jsonl")}
    pool = [r for r in C.load_items(C.DATA_DIR / "corpus_pvs.jsonl")
            if r["particle"] not in NOISE and _fresh_key(r) not in used]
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


def fresh_make():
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
                                 .replace("corpus.py blind --score", "corpus.py fresh --score"))
    print(f"\nwrote blind sheet -> {FRESH_CSV.name}  (fill 2 cols, then: corpus.py fresh --score)")
    print(f"wrote instructions -> {FRESH_INSTR.name}")


def fresh_score():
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


# =========================================================================== #
# subcommand: annotate  (interactive blind annotator; --fresh drives the fresh sheet)
# =========================================================================== #
AMBIG = "ambiguous"  # sentinel written to particle column; score counts it as skipped
TTY = sys.stdout.isatty()


def _color(s, code):  # ansi color, no-op when not a tty
    return f"\033[{code}m{s}\033[0m" if TTY else s


def highlight(sentence, verb_surface, verb_lemma, particle):
    """Color the verb (cyan) and particle (yellow) by their EXACT surface words.

    Matches whole words only — no trailing \\w* — so `off` no longer eats `offense` and `in`
    no longer eats `information`. The verb is found by its inflected surface form
    (`took`/`built`/`woke`), since the lemma pattern misses irregular/e-drop forms.

    When a word repeats, we pick the verb+particle PAIR that sit closest together — the particle
    right after its own verb — so the highlight tracks the actual phrasal verb. Without token
    offsets in the data, adjacency is the reliable cue.
    """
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
        sentence = sentence[:s] + _color(sentence[s:e], code) + sentence[e:]
    return sentence


def _anno_load(csv_path):
    if not csv_path.exists():
        print(f"{csv_path.name} not found — generate it first "
              f"(corpus.py blind --make, or corpus.py fresh --make).")
        sys.exit(1)
    return list(csv.DictReader(open(csv_path)))


def _anno_save(csv_path, rows):
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader(); w.writerows(rows)


def _is_done(r):
    return bool(r["your_particle_function"].strip())


def _ask(prompt):
    try:
        return input(prompt).strip().lower()
    except (EOFError, KeyboardInterrupt):
        return "q"


def annotate_one(r, pos, total, done, ambig):
    bar = _color(f"[ {pos+1}/{total}  done {done}  ambiguous {ambig} ]", "1")
    print("\n" + "=" * 72)
    print(f" {bar}    " + _color("(b=back  ?=rubric  q=save&quit)", "2"))
    print("-" * 72)
    print(" PV:  " + _color(r["pv"], "1;32"))
    print('  "' + highlight(r["sentence"], r.get("verb_surface", ""),
                            r["verb"], r["particle"]) + '"')
    if _is_done(r):
        cur = f'{r["your_particle_function"]} / {r["your_verb_sense"]}'
        print(_color(f"  (already annotated: {cur} — re-enter to change)", "2"))
    print("-" * 72)

    while True:  # particle function
        a = _ask(" particle function  [1/s]patial  [2/a]spectual  [3/i]diomatic  (x=ambiguous): ")
        if a in ("q", "b"):
            return a
        if a == "?":
            print(RUBRIC); continue
        if a in ("x", "skip", "-"):
            return "ambig"
        pf = _norm_pf(a)
        if pf:
            break
        print(_color("   ? not recognized — use 1 / 2 / 3 or s / a / i (or x).", "31"))
    while True:  # verb sense (3-point ordinal)
        v = _ask(f" verb '{_color(r['verb'],'1;36')}' sense?  [1/l]iteral  [2/p]artly-bleached  [3/i]diomatic: ")
        if v == "q":
            return "q"
        if v == "b":
            return annotate_one(r, pos, total, done, ambig)  # redo this item
        vb = _norm_verb(v)
        if vb:
            r["your_particle_function"] = pf
            r["your_verb_sense"] = vb
            return "ok"
        print(_color("   ? use 1 / 2 / 3 or l / p / i.", "31"))


def run_annotate(fresh=False):
    csv_path = FRESH_CSV if fresh else BLIND_CSV
    score_fn = fresh_score if fresh else blind_score
    resume = "python pilot/corpus.py annotate" + (" --fresh" if fresh else "")
    rows = _anno_load(csv_path)
    total = len(rows)
    pos = next((i for i, r in enumerate(rows) if not _is_done(r)), total)
    if pos == total:
        print(_color("All rows already annotated.", "1;32"))
    while pos < total:
        done = sum(_is_done(r) and rows[i]["your_particle_function"] != AMBIG
                   for i, r in enumerate(rows))
        ambig = sum(r["your_particle_function"] == AMBIG for r in rows)
        res = annotate_one(rows[pos], pos, total, done, ambig)
        if res == "q":
            _anno_save(csv_path, rows)
            print(_color(f"\nsaved. resume anytime with: {resume}", "1;32"))
            break
        if res == "b":
            pos = max(0, pos - 1); continue
        if res == "ambig":
            rows[pos]["your_particle_function"] = AMBIG
            rows[pos]["your_verb_sense"] = ""
        _anno_save(csv_path, rows)
        nxt = next((i for i in range(pos + 1, total) if not _is_done(rows[i])), total)
        pos = nxt
    else:
        _anno_save(csv_path, rows)
        print(_color("\nDone — all rows annotated.", "1;32"))

    print("\n" + "-" * 72)
    score_fn()  # show current agreement numbers


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description="Phase-2 token-level corpus validation.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("extract", help="GUM compound:prt -> data/corpus_*.jsonl (no API)")
    sub.add_parser("run", help="token-level typology over the GUM sample (LLM calls)")
    sub.add_parser("verdict", help="read back the ok/fix sheet -> agreement (no API)")
    pb = sub.add_parser("blind", help="blind annotation sheet: --make / --score (no API)")
    pb.add_argument("--make", action="store_true")
    pb.add_argument("--score", action="store_true")
    pa = sub.add_parser("annotate", help="interactive blind annotator (no API)")
    pa.add_argument("--fresh", action="store_true", help="drive the fresh re-validation slice")
    pf = sub.add_parser("fresh", help="out-of-sample re-validation: --make / --score")
    pf.add_argument("--make", action="store_true")
    pf.add_argument("--score", action="store_true")
    pp = sub.add_parser("pairs", help="corpus-first same-PV contrast discovery")
    pp.add_argument("--make", action="store_true", help="enumerate repeated PV lemmas (no API)")
    pp.add_argument("--run", action="store_true", help="score enumerated tokens (LLM calls)")
    pp.add_argument("--limit", type=int, help="with --run, score at most this many uncached tokens")
    pp.add_argument("--workers", type=int, default=1,
                    help="with --run, concurrent API calls (default: 1)")
    pp.add_argument("--select", action="store_true", help="select strict high/low contrasts (no API)")
    pp.add_argument("--review", action="store_true", help="write blinded human review sheet (no API)")
    pp.add_argument("--full", action="store_true",
                    help="use all local GUM splits; writes separate discovery artifacts")
    pp.add_argument("--same-surface", action="store_true",
                    help="with --select, require the same inflected verb surface")
    args = ap.parse_args()

    if args.cmd == "extract":
        run_extract()
    elif args.cmd == "run":
        run_run()
    elif args.cmd == "verdict":
        run_verdict()
    elif args.cmd == "blind":
        if args.make:
            blind_make()
        elif args.score:
            blind_score()
        else:
            ap.error("blind needs --make or --score")
    elif args.cmd == "annotate":
        run_annotate(fresh=args.fresh)
    elif args.cmd == "fresh":
        if args.make:
            fresh_make()
        elif args.score:
            fresh_score()
        else:
            ap.error("fresh needs --make or --score")
    elif args.cmd == "pairs":
        actions = sum((args.make, args.run, args.select, args.review))
        if actions != 1:
            ap.error("pairs needs exactly one of --make, --run, --select, or --review")
        if args.same_surface and not args.select:
            ap.error("--same-surface requires pairs --select")
        if args.limit is not None and (not args.run or args.limit < 1):
            ap.error("--limit needs pairs --run and a positive value")
        if args.workers < 1:
            ap.error("--workers must be positive")
        if args.make:
            pairs_make(full_corpus=args.full)
        elif args.run:
            pairs_run(limit=args.limit, full_corpus=args.full, workers=args.workers)
        elif args.select:
            pairs_select(same_surface=args.same_surface, full_corpus=args.full)
        else:
            pairs_review(full_corpus=args.full)


if __name__ == "__main__":
    main()
