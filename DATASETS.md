# Phrasal-Verb Dataset Landscape

A consolidated summary of the dataset search: what exists for (a) phrasal-verb (PV)
inventories with senses/definitions, (b) **compositionality** gold (graded, type/sense-level),
and (c) **idiomaticity** gold (token-level, in-context — the "boundary detection" task), plus
the corpora for naturalistic examples. Companion to `PLAN.md` (build plan) and `PILOT.md`.

## TL;DR

- **The existing `data/` sets are unusable** (provenance): dictionary-scraped or unknown origin.
- **No single off-the-shelf dataset fits the goal.** There is **no large, modern, PV-specific,
  in-context idiomaticity dataset that is also compositionality-rated.** What exists is either
  small + old + type-level, or modern + token-level but mostly *noun compounds*.
- **Classic PV compositionality gold is small and high-frequency-sparse.** Bannard (40) +
  McCarthy (116) ≈ 150 PV forms — great as an independent **calibration anchor**, but it barely
  covers common PVs (8 of the pilot 10 absent).
- **The only PV-specific in-context gold (Tu & Roth, 2012)** needs BNC reconstruction and covers
  just 6 verbs. **PARSEME** is the open, full-text alternative but uses a different annotation
  scheme (VMWE identification/typing, not literal-vs-idiomatic binary).
- **Idiomaticity vs compositionality:** compositionality (predictable from parts) is the
  principled, graded axis; it also correctly handles aspectual particles (e.g. `pay off`,
  `eat up`) that a literal/figurative binary mislabels.
- **Circularity caution:** if measuring whether models detect the boundary, the gold must be
  independent of the model under test (human ratings / distributional scores — not an LLM).

---

## 1. In-repo data — unusable (provenance)

| Dataset | Problem |
|---|---|
| `ALL-IN-ONE.csv` / `ALL PVS (with definitions).xlsx` (Dagtan 2024, Mendeley) | CC BY 4.0, but corpora (BDC/TDC) are undocumented/self-compiled and definitions ≈ verbatim dictionary text; no accompanying paper to verify source. |
| `generated-english-phrasal-verbs/` (GitHub WithEnglishWeCan) | **No license**; definitions match Macmillan Online → not redistributable. |

Only the **bare list of PV forms** (facts, not copyrightable) is salvageable from these.

## 2. PV inventories with senses/definitions (for the build track)

| Source | What | License | Coverage / note |
|---|---|---|---|
| **PHaVE List** (Garnier & Schmitt 2015) | 150 top PVs, sense splits + frequency %, definitions, examples | © SAGE; "educational use," no clear redistribution grant | High-frequency core; cite, don't redistribute verbatim |
| **Wiktionary** via **Kaikki.org / wiktextract** | Broad PV glosses, examples, grammatical labels | **CC BY-SA** (share-alike) | Largest definition source; share-alike is viral |
| **WordNet** (Princeton) | Multiword verb lemmas + glosses + example | Permissive (WordNet license) | Cleaner but smaller PV coverage |

## 3. Compositionality gold — type/sense-level, graded (RETRIEVED)

The principled "boundary-strength" axis. Both are independent human gold (no LLM).

| Dataset | What | Local copy | Source |
|---|---|---|---|
| **McCarthy, Keller & Carroll (2003)** | 116 PVs, **graded 0–10** (10=compositional, 0=idiomatic), 3 judges | `data/external/mccarthy2003/mccarthy_gs.csv` | [dianamccarthy.co.uk](http://www.dianamccarthy.co.uk/files/McCarthyGS.tar.gz) |
| **Bannard, Baldwin & Lascarides (2003)** | 40 VPCs, **decomposed** verb/particle entailment (n=26) | `data/external/bannard2003/bannard_table1.csv` | Paper Table 1, [ACL W03-1809](https://aclanthology.org/W03-1809/) |
| **Baldwin (2005)** | VPC compositionality set (incl. non-compositional VPCs) | — | cited; access via author |

**Caveats:** McCarthy gives one score per *form* (judges anchor on the dominant sense — no sense
split). Both skew to mid/low-frequency PVs.

**Pilot-10 overlap (only 2 PVs), both cross-validate the typology:**

| pilot PV | Bannard | McCarthy | verdict |
|---|---|---|---|
| `carry out` | verb 0/26, particle 0/26 → non-compositional | 2.0 (idiomatic) | both agree: idiomatic |
| `pay off` | verb 11/26, particle 16/26 → particle-only | (absent) | semi-compositional via aspectual *off* |

## 4. Idiomaticity gold — token-level, in-context (the detection task)

| Dataset | What | Access | Note |
|---|---|---|---|
| **Tu & Roth (2012)** | 1,348 BNC sentences, VPC(idiomatic) vs literal verb+prep; 6 verbs × ~19 particles | labels in [`vered1986/lexcomp`](https://github.com/vered1986/lexcomp) `diagnostic_classifiers/data/vpc_classification/` (`ids_*.jsonl` = `bnc_id`+`span_text`+`true/false`) | **Needs BNC reconstruction** (BNC XML free, OTA 2554, + repo's `get_sentences_from_bnc.py`). Only PV-specific in-context gold. |
| **SemEval-2022 Task 2 / AStitchInLanguageModels** (Tayyar Madabushi et al.) | token-level idiomatic/literal in context, with before/after sentences; EN/PT/GL | [GitHub](https://github.com/H-TayyarMadabushi/SemEval_2022_Task2-idiomaticity), [paper](https://arxiv.org/abs/2204.10050) | Downloadable, but MWEs skew to **noun compounds** → thin PV coverage. Best as format/methodology template. |
| **VNC-Tokens** (Cook, Fazly & Stevenson 2008) | verb–noun idiom tokens, literal/idiomatic in context | available (BNC-derived) | Same paradigm, **verb-noun** idioms, not VPCs. |
| **PARSEME** verbal-MWE corpora | token-level VMWE annotation in running text, multilingual incl. EN | open, **CC-licensed** (varies) | Full sentences, no reconstruction — but identifies/types VMWEs (LVC/idiom/VPC) rather than a literal-vs-idiomatic binary. |
| **LexBench** (Liu et al. 2024) | LLM-era semantic-phrase benchmark; "verbal" task = **VMWE extraction** (PARSEME-style) | [GitHub](https://github.com/jacklanda/LexBench), [paper](https://arxiv.org/abs/2405.02861) | Not a drop-in for the Tu & Roth binary task. |

## 5. Related but NOT phrasal verbs (don't mine for PVs)

| Dataset | What |
|---|---|
| **Reddy et al. (2011)** | 90 English **noun compounds**, graded compositionality + constituent contributions |
| **Cordeiro et al. (2019) NCC** | extends Reddy with more noun compounds + PT/FR |

## 6. Corpora for naturalistic examples (single occurrences, no pairs)

- **BNC / BNC2014** — general; license free-for-research (underlies Tu & Roth).
- **BAWE** — British Academic Written English; the standard licensed academic-writing corpus.
- **GUM** (Georgetown) — fully open (CC BY), dependency-parsed → easy verb+particle extraction.
  The local discovery run uses UD English GUM train/dev/test; the train split was fetched from
  `https://raw.githubusercontent.com/UniversalDependencies/UD_English-GUM/master/en_gum-ud-train.conllu`
  on 2026-09-18 (SHA-256 `88c410ca6a51ccc79f9536d75feb1633421691165cd191f8137f8b37569a0329`).
- **OpenSubtitles / OPUS** — large, colloquial (PV-dense), but underlying-subtitle copyright is murky.
- **COCA** — broad register coverage (used by PHaVE/Liu frequency work).

## 7. The gap & recommendation

- **No turnkey resource** matches "large + PV-specific + in-context idiomaticity + graded
  compositionality." This is the **argument for building** a provenanced PV resource (`PLAN.md`),
  not reinventing one.
- **Use the classic gold (Bannard + McCarthy) as a calibration/validation anchor**: have a model
  rate those items, correlate against human gold, and only trust model-generated compositionality
  scores at scale if the correlation holds — avoiding the circularity trap.
- For the *token detection* task, the practical paths are **Tu & Roth via lexcomp + BNC**
  (comparability with prior work) or **PARSEME** (open, full-text, different scheme).

---

## Local artifacts
- `data/external/mccarthy2003/` — `mccarthy_gs.csv` + raw `Judge1-3`, `Instructions`, `readme`
- `data/external/bannard2003/` — `bannard_table1.csv` + paper PDF

## Sources
- [PHaVE List (Garnier & Schmitt 2015)](https://journals.sagepub.com/doi/10.1177/1362168814559798)
- [Kaikki.org / wiktextract](https://kaikki.org/)
- [McCarthy data downloads](http://dianamccarthy.co.uk/downloads.html)
- [Bannard et al. 2003 (ACL W03-1809)](https://aclanthology.org/W03-1809/)
- [lexcomp repo (Tu & Roth VPC task)](https://github.com/vered1986/lexcomp)
- [SemEval-2022 Task 2](https://github.com/H-TayyarMadabushi/SemEval_2022_Task2-idiomaticity)
- [PARSEME](https://gitlab.com/parseme) · [LexBench](https://github.com/jacklanda/LexBench)
