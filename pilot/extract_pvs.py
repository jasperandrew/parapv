"""Extract naturalistic phrasal-verb occurrences from UD English-GUM (CC BY).

A phrasal-verb particle is the UD `compound:prt` relation pointing at its head verb. For each
we emit the head verb (lemma + surface), the particle, and the FULL sentence — the token-level
input the typology probe needs. Output is sampled for particle diversity.

Run: python pilot/extract_pvs.py        # writes corpus_pvs.jsonl (full) + corpus_items.jsonl (sample)
"""
from __future__ import annotations
import json, random
from collections import defaultdict
import common as C

GUM = C.PROJECT_DIR / "data" / "external" / "gum"
FILES = [GUM / "en_gum-ud-dev.conllu", GUM / "en_gum-ud-test.conllu"]
FULL_OUT = C.DATA_DIR / "corpus_pvs.jsonl"
SAMPLE_OUT = C.DATA_DIR / "corpus_items.jsonl"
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


def extract():
    out = []
    seen = set()
    for path in FILES:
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


def main():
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


if __name__ == "__main__":
    main()
