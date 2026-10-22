"""Shared Stanza helpers for phrasal-verb curation and preparation."""

from __future__ import annotations

from collections.abc import Callable


def build_stanza_pipeline(*, use_gpu: bool, download_models: bool = False):
    """Create the dependency-parsing pipeline used consistently by both stages."""
    try:
        import stanza
    except ImportError as exc:
        raise SystemExit('Stanza is required to identify phrasal verbs') from exc
    if download_models:
        stanza.download('en', processors='tokenize,pos,lemma,depparse', verbose=False)
    return stanza.Pipeline(
        lang='en', processors='tokenize,pos,lemma,depparse', use_gpu=use_gpu, verbose=False
    )


def extract_sentence_vpcs(doc) -> list[str]:
    """Return Stanza-detected verb-particle constructions in sentence order."""
    return [detail['lemma'] for detail in extract_sentence_vpc_details(doc)]


def extract_sentence_vpc_details(doc) -> list[dict[str, str]]:
    """Return normalized and source-surface forms for each detected VPC."""
    result = []
    token_offset = 0
    for sentence in doc.sentences:
        for particle in sentence.words:
            if particle.deprel != 'compound:prt' or particle.head <= 0:
                continue
            head = sentence.words[particle.head - 1]
            if head.upos in {'VERB', 'AUX'}:
                result.append({
                    'lemma': f'{(head.lemma or head.text).lower()} '
                             f'{(particle.lemma or particle.text).lower()}',
                    'surface': f'{head.text} {particle.text}',
                    'head_token_index': token_offset + head.id - 1,
                    'particle_token_index': token_offset + particle.id - 1,
                })
        token_offset += len(sentence.words)
    return result


def extract_sentence_vpc_parse(doc) -> dict:
    """Return lowercased word tokens plus VPC details for sentence-pair alignment."""
    return {
        'tokens': [word.text.lower() for sentence in doc.sentences for word in sentence.words],
        'vpcs': extract_sentence_vpc_details(doc),
    }


def is_pv_only_paraphrase(source_parse: dict, reference_parse: dict, target_lemma: str) -> bool:
    """Whether source/reference differ only by replacing the selected source VPC.

    The check is deliberately conservative: after removing the source VPC head
    and particle, the remaining source tokens must equal the reference tokens
    with one nonempty contiguous span removed. That span is the replacement.
    """
    target = next((vpc for vpc in source_parse['vpcs'] if vpc['lemma'] == target_lemma), None)
    if target is None:
        return False
    excluded = {target['head_token_index'], target['particle_token_index']}
    source_context = [
        token for index, token in enumerate(source_parse['tokens']) if index not in excluded
    ]
    reference_tokens = reference_parse['tokens']
    for start in range(len(reference_tokens)):
        for end in range(start + 1, len(reference_tokens) + 1):
            if reference_tokens[:start] + reference_tokens[end:] == source_context:
                return True
    return False


def parse_unique_texts(
    nlp,
    texts: list[str],
    batch_size: int,
    *,
    cache: dict[str, list] | None = None,
    on_batch: Callable[[int, int], None] | None = None,
    extractor: Callable = extract_sentence_vpcs,
) -> dict[str, list[str]]:
    """Parse unique uncached texts in batches, returning the supplied/new cache."""
    if batch_size < 1:
        raise ValueError('batch_size must be positive')
    parsed = {} if cache is None else cache
    missing = list(dict.fromkeys(text for text in texts if text not in parsed))
    total = len(missing)
    for start in range(0, total, batch_size):
        batch = missing[start:start + batch_size]
        docs = nlp.bulk_process(batch)
        if len(docs) != len(batch):
            raise RuntimeError('Stanza returned a different number of documents than requested')
        for text, doc in zip(batch, docs):
            parsed[text] = extractor(doc)
        if on_batch:
            on_batch(min(start + len(batch), total), total)
    return parsed
