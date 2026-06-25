"""A/B experiment: does a DECOUPLED prompt fix the particle-axis 'axis-bleed'?

Blind validation (n=74 GUM) found the particle-function axis at only 57%, with the failure
concentrated in ONE mode: the model labels the particle `idiomatic` whenever the VERB is
bleached (17/32 disagreements) — it reasons FROM verb-idiomaticity TO particle-idiomaticity,
collapsing two axes the representation is meant to keep independent (e.g. *stand up for*:
"stand is lost AND up is part of the idiom").

This re-runs the SAME 74 items with a v2 prompt that (a) analyses the PARTICLE first, in its
own field, before the verb is mentioned, and (b) explicitly forbids the bleed. Human gold is
fixed (the filled corpus_blind.csv); only the model output changes, so it is a clean A/B.

  python pilot/refine_particle.py            # run v2 over the 74 items (LLM calls) + score
  python pilot/refine_particle.py --score    # re-score cached v2 vs human, no API calls
"""
from __future__ import annotations
import csv, json, sys
from collections import defaultdict
import common as C
import llm
from typology import derive_overall, PARTICLE_FUNCS, PF_ORD
from blind_validate import BLIND_CSV, NOISE, _norm_pf

V1_JSONL = C.RESULTS_CORPUS / "corpus_typology.jsonl"
V2_JSONL = C.RESULTS_CORPUS / "corpus_typology_v2.jsonl"
V3_JSONL = C.RESULTS_CORPUS / "corpus_typology_v3.jsonl"

# v2 schema: particle is reasoned + labelled FIRST (its own field), then the verb. Separate
# justifications stop the single shared `reason` from co-deciding both axes.
SCHEMA_V2 = {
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

SYSTEM_V2 = (
    "You are a linguist decomposing a phrasal verb AS USED IN THE GIVEN SENTENCE into two "
    "INDEPENDENT judgments. Judge the particle FIRST, then the verb.\n\n"
    "STEP 1 — particle_function (judge the PARTICLE ALONE, holding the verb constant):\n"
    "Ask only: what does THIS PARTICLE contribute here? Do NOT let the verb's meaning decide "
    "this. A verb can be fully idiomatic while its particle still has a clear, ordinary "
    "function — that is the normal case, not the exception.\n"
    "- spatial-directional: marks a literal direction / path / position "
    "(up=upward, out=outward/away, off=away, down=downward, in=inward).\n"
    "- aspectual-completive: marks aspect/Aktionsart — completion, result, intensification, or "
    "continuation — while contributing no literal direction (the 'up' of 'eat up'/'stand up "
    "for', the 'out' of 'turn out'/'try out', the 'on' of 'talk on').\n"
    "- idiomatic: ONLY when the PARTICLE'S OWN contribution is genuinely unrecoverable as "
    "either a direction OR an aspectual role. This is a last resort. Do NOT choose it merely "
    "because the whole phrasal verb, or the verb, is idiomatic.\n"
    "Tie-break: if the particle plausibly marks any completion/result/intensification, choose "
    "aspectual-completive over idiomatic.\n\n"
    "STEP 2 — verb_contribution: a number 0.0-1.0, how fully the VERB keeps its own ordinary "
    "literal meaning here (1.0 = fully literal, 0.0 = idiomatic/unrecoverable). This is "
    "separate; a low verb_contribution does NOT force the particle to be idiomatic.\n\n"
    "Reply only with JSON."
)

# v3 = v2 ablation: same decoupling, but the blunt 'always prefer aspectual' tie-break is
# replaced by a balanced rule so genuinely fossilized particles can still be idiomatic.
SYSTEM_V3 = SYSTEM_V2.replace(
    "Tie-break: if the particle plausibly marks any completion/result/intensification, choose "
    "aspectual-completive over idiomatic.\n\n",
    "Decide between aspectual-completive and idiomatic on the particle's OWN contribution: if "
    "it marks a recoverable completion/result/intensification/continuation, choose "
    "aspectual-completive; if it is a fossilized, non-analyzable part of a fixed expression "
    "(discourse markers, fully lexicalized idioms) with no recoverable aspectual role, choose "
    "idiomatic.\n\n")

VARIANTS = {"v2": (SYSTEM_V2, V2_JSONL), "v3": (SYSTEM_V3, V3_JSONL)}


def elicit(system, sentence, pv, verb, particle, model):
    user = (f'Sentence: "{sentence}"\nTarget phrasal verb: "{pv}" '
            f'(verb="{verb}", particle="{particle}"). Decompose its use in this sentence.')
    out = llm.query_json(system, user, SCHEMA_V2, model=model)
    vc = max(0.0, min(1.0, float(out["verb_contribution"])))
    pf = out["particle_function"]
    return {"verb_contribution": vc, "particle_function": pf,
            "overall": derive_overall(vc, pf),
            "particle_analysis": out.get("particle_analysis", ""),
            "verb_analysis": out.get("verb_analysis", "")}


def run(variant, model):
    system, out_path = VARIANTS[variant]
    items = [r for r in C.load_items(C.DATA_DIR / "corpus_items.jsonl")
             if r["particle"] not in NOISE]
    done = {json.loads(l)["id"] for l in out_path.read_text().splitlines()} \
        if out_path.exists() else set()
    todo = [r for r in items if r["id"] not in done]
    print(f"[{variant}] {len(todo)} to run (cached {len(done)}); model={model}")
    with open(out_path, "a") as fh:
        for i, r in enumerate(todo, 1):
            try:
                rec = {"id": r["id"], "pv": r["pv"], "sentence": r["sentence"],
                       **elicit(system, r["sentence"], r["pv"], r["verb"], r["particle"], model)}
            except Exception as e:
                rec = {"id": r["id"], "pv": r["pv"], "sentence": r["sentence"],
                       "particle_function": "ERROR", "verb_contribution": "?",
                       "overall": "ERROR", "particle_analysis": str(e)[:160]}
            fh.write(json.dumps(rec) + "\n"); fh.flush()
            print(f"  [{i}/{len(todo)}] {rec['pv']:16s} pf={rec['particle_function']}")


def _load(path):
    return {json.loads(l)["id"]: json.loads(l) for l in path.read_text().splitlines()}


def score():
    human = {h["id"]: _norm_pf(h["your_particle_function"])
             for h in csv.DictReader(open(BLIND_CSV))}
    v1 = _load(V1_JSONL)
    variants = {v: _load(p) for v, (_, p) in VARIANTS.items() if p.exists()}
    # ids fully annotated by the human and present in v1 + every loaded variant
    ids = [i for i, pf in human.items() if pf and i in v1
           and all(i in mv and mv[i]["particle_function"] in PARTICLE_FUNCS
                   for mv in variants.values())]

    def agree(model):
        return sum(human[i] == model[i]["particle_function"] for i in ids) / len(ids)

    a1 = agree(v1)
    print(f"\nparticle-function agreement on the same {len(ids)} items:")
    print(f"  v1 (coupled)                 : {a1:.0%}")
    for v, mv in variants.items():
        av = agree(mv)
        bleed = [i for i in ids if human[i] != v1[i]["particle_function"]
                 and v1[i]["particle_function"] == "idiomatic"]
        fixed = sum(human[i] == mv[i]["particle_function"] for i in bleed)
        broke = sum(human[i] == v1[i]["particle_function"]
                    and human[i] != mv[i]["particle_function"] for i in ids)
        print(f"  {v} (decoupled)               : {av:.0%}   "
              f"({'+' if av>=a1 else ''}{(av-a1)*100:.0f} pts; "
              f"bleed recovered {fixed}/{len(bleed)}; newly broke {broke})")

    for v, mv in variants.items():
        conf = defaultdict(lambda: defaultdict(int))
        for i in ids:
            conf[human[i]][mv[i]["particle_function"]] += 1
        print(f"\n{v} confusion (human rows -> model cols):")
        for f in PARTICLE_FUNCS:
            print(f"  {f:22s} {dict(conf[f])}")


def main():
    args = sys.argv[1:]
    if "--score" in args:
        score(); return
    variant = next((a for a in args if a in VARIANTS), "v2")
    model = C.load_config()["probe"]["model"]
    run(variant, model)
    score()


if __name__ == "__main__":
    main()
