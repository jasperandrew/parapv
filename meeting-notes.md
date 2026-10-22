- transformer lens
    - find compositionality direction
    - intervene to improve
    - evaluate
- llm-as-judge paradigms
- find other annotator(s)
    - run double size sample first
    - 500ish sample final size eval set

- Q1: in a gen setting, can the model distinguish between senses, and choose the right continuation?
- given a continuation, is the model surprised?
- is context used to disambiguate?
- is particle separation/difference represented in the model?
- black-box: observe flipping results
- minimal pair comp/non-comp PVs: find as many as possible
    - can i use the entailment test to choose?

- phrasal verb paraphrasal: paraphrased as simplex vs. unmodified
    - replicate TACL paper (dataset curation, PAWS dataset)
    - pick better performance models (BERTscore), compatible with TransformerLens (Mistral7B?)
    - 2 modes: target specified/unspecified
    - fewshot prompt: no UM/simplex instance examples

- princeton cluster
- mistral to filter correct paraphrasals
- mark non-simplex

- euph paper
    - expand introduction - research questions, why deep layer analysis? why this model?

- active learning, validate paraphrases
    - prompt model
        - give a few examples of both valid and invalid paraphrases
        - flag ones where not confident
            - logit/probability on decision labels
    - jev?
- paraphrase extensions
    - does the model learn particle functions
        - give PVs w/ "up"
