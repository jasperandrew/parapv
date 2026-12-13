# ParaPV dataset description

## `parapv.csv`

```text
    id                         integer — Release row ID, starting at 1 in ascending source-ID order.
    target_pv                  string — Target expression exactly as recorded.
    source                     string — Original source sentence with line breaks normalized for CSV.
    basic                      string — Paraphrase from the basic generation prompt.
    pv_span                    string — Paraphrase from the prompt targeting the PV span.
```

## `parapv-details.jsonl`

```text
    id                         integer — Matching parapv.csv row ID.
    target_pv_lemma            string — Approved base form of the target expression.
    record_ids                 string array — Sorted, unique IDs of the corpus records behind the source.
    jev_annotation             object — Jev judgments about the source and its paraphrases.
        source_construction    object — Classification of the target expression in the source.
            confidence         number [0, 1] or null — Jev's native confidence in its selected class.
            probabilities      object or null — Jev's probabilities for the four construction labels.
                verb_particle      number [0, 1] — Probability of a verb-particle construction.
                verb_preposition   number [0, 1] — Probability of a verb-preposition construction.
                other              number [0, 1] — Probability of another construction.
                unclear            number [0, 1] — Probability that the construction is unclear.
        meaning_retainment      object — Jev's meaning judgments by paraphrase mode.
            basic              object — Judgments for the basic paraphrase.
                full_meaning_preserved   number [0, 1] — Probability that all source meaning survives.
                core_message_preserved   number [0, 1] — Probability that the main message survives.
            pv_span            object — Same fields as basic, for the PV-span paraphrase.
    metrics                    object — Source sentence form and paraphrase scores.
        source_sentence_form   "full_sentence", "fragment", or null — Stanza's source form classification.
        basic                  object — Scores for the basic paraphrase.
            bertscore          object or null — Contextual token similarity to the source.
                precision      number — Average best source match for each paraphrase token.
                recall         number — Average best paraphrase match for each source token.
            cola_class_1_probability  number [0, 1] or null — CoLA's acceptability probability.
            percent_modified   number [0, 100] — Word-token edit distance divided by the longer token count, as a percentage.
            target_pv_retained boolean or null — Whether the target verb-particle lemma occurs in the paraphrase parse.
            target_only_edit   boolean or null — Whether the edit replaces the target while preserving the surrounding context.
            sentence_form      "full_sentence", "fragment", or null — Stanza's paraphrase form classification.
        pv_span                object — Same fields as basic, for the PV-span paraphrase.
    Sentence form treats finite clauses with subjects and imperative roots as full sentences.
    Null marks an unavailable value. The per-paraphrase metrics report records the reasons.
```

## `parapv-id-map.csv`

```text
    pre_exclusion_id           integer — Original release row ID.
    post_exclusion_id          integer or empty — Revised release row ID. Empty for an excluded source.
    The map contains one record for each original release row, in original ID order.
```

## `parapv-stats.json`

```text
    dataset                    object — Counts for the prepared pool and final release.
        prepared_sources       integer — Distinct source sentences before selection.
        selected_sources       integer — Distinct source sentences included in the release.
        original_records       integer — Corpus records contributing to the selected sources.
        selected_sources_by_corpus  object — Corpus name to count of selected sentences with a record in that corpus.
    metrics                    object — Phrasal verb type counts and headlines for each paraphrase mode.
        overall                object — Summary across all selected sources.
            pv_types           integer — Distinct approved target_pv_lemma values across the release after corrections and exclusions.
            basic              object — Summary for the basic paraphrases.
                mean_percent_modified             number [0, 100] or null — Mean word-token edit percentage.
                mean_full_meaning_preserved       number [0, 1] or null — Mean Jev full-meaning probability.
                target_pv_retained_rate           number [0, 1] or null — Fraction retaining the target.
                target_only_edit_rate             number [0, 1] or null — Fraction editing only the target.
                target_only_edit_missing          integer — Number of null target-only edit values.
                meaning_preserved_and_target_replaced_rate  number [0, 1] or null — Fraction with full-meaning probability at least 0.70 and no retained target.
            pv_span            object — Same fields as basic, for PV-span paraphrases.
        by_corpus              object — Corpus name to summaries with the same structure as overall. Each pv_types counts distinct approved lemmas among that corpus's selected sources.
    Means and rates use valid rows and are rounded to three decimal places.
    Sources with records in more than one corpus count toward each applicable corpus.
```
