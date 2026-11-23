"""Shared Stanza helpers for phrasal-verb curation and preparation."""

from __future__ import annotations

from collections.abc import Callable


def select_pair_pv(vpcs1: list[str], vpcs2: list[str]) -> str | None:
    """Apply the PAWS curation rule to two parsed sentences.

    Reject pairs with no VPC or any shared VPC; otherwise select the first
    distinct VPC in sentence order. This is candidate selection, not a
    semantic paraphrase judgment.
    """
    if not vpcs1 and not vpcs2:
        return None
    if set(vpcs1) & set(vpcs2):
        return None
    return next(iter(dict.fromkeys(vpcs1 + vpcs2)))


def build_stanza_pipeline(*, use_gpu: bool, download_models: bool = False, local_only: bool = False):
    """Create the dependency-parsing pipeline used consistently by both stages."""
    try:
        import stanza
    except ImportError as exc:
        raise SystemExit('Stanza is required to identify phrasal verbs') from exc
    if download_models:
        stanza.download('en', processors='tokenize,pos,lemma,depparse', verbose=False)
    options = {'download_method': None} if local_only else {}
    return stanza.Pipeline(
        lang='en', processors='tokenize,pos,lemma,depparse', use_gpu=use_gpu, verbose=False,
        **options,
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


def extract_sentence_vpc_spans(doc, source: str) -> list[dict]:
    """Extract PVs with offsets supplied by Stanza, never by string search.

    Multiword tokens only provide a usable word span when Stanza supplies
    word-level offsets. Otherwise the affected candidate remains diagnostic
    evidence with a null span and an explicit mapping error.
    """
    result = []
    word_offset = 0
    for sentence_index, sentence in enumerate(doc.sentences):
        spans = {}
        for token in sentence.tokens:
            for word in token.words:
                start = getattr(word, 'start_char', None)
                end = getattr(word, 'end_char', None)
                if start is None or end is None:
                    if len(token.words) != 1:
                        continue
                    start, end = token.start_char, token.end_char
                if (type(start) is int and type(end) is int
                        and 0 <= start < end <= len(source)
                        and token.start_char <= start < end <= token.end_char
                        and source[start:end] == word.text):
                    spans.setdefault(word.id, []).append([start, end])
        words = {word.id: word for word in sentence.words}
        indices = {word.id: word_offset + index for index, word in enumerate(sentence.words)}
        for particle in sentence.words:
            if particle.deprel != 'compound:prt' or particle.head <= 0:
                continue
            head = words.get(particle.head)
            if head is None or head.upos not in {'VERB', 'AUX'}:
                continue
            def span(word):
                values = spans.get(word.id, [])
                return values[0] if len(values) == 1 else None
            head_span, particle_span = span(head), span(particle)
            result.append({
                'lemma': f'{(head.lemma or head.text).lower()} {(particle.lemma or particle.text).lower()}',
                'surface': f'{head.text} {particle.text}',
                'head_token_index': indices[head.id],
                'particle_token_index': indices[particle.id],
                'sentence_index': sentence_index,
                'head_span': head_span, 'particle_span': particle_span,
                'span_mapping_error': None if head_span and particle_span else 'ambiguous_span_mapping',
            })
        word_offset += len(sentence.words)
    return result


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


def parser_fingerprint(*, cpu: bool, download_models: bool) -> dict:
    import importlib.metadata
    from pathlib import Path

    from stanza.resources.common import DEFAULT_MODEL_DIR

    from parapv.tools.io import file_hash

    if download_models:
        import stanza

        stanza.download('en', processors='tokenize,pos,lemma,depparse', verbose=False)
    model_dir = Path(DEFAULT_MODEL_DIR)
    # Hash resources metadata and all English model artifacts, including
    # pretrains/charLM dependencies chosen by Stanza's default packages.
    files = sorted([path for path in (model_dir / 'en').rglob('*') if path.is_file()])
    resources = model_dir / 'resources.json'
    if resources.exists():
        files.append(resources)
    if not files:
        raise ValueError('no Stanza English models found; use --download-models once')
    return {'stanza_version': importlib.metadata.version('stanza'),
            'processors': 'tokenize,pos,lemma,depparse', 'lang': 'en', 'use_gpu': not cpu,
            'model_dir': str(model_dir.resolve()),
            'model_sha256': {str(path.relative_to(model_dir)): file_hash(path) for path in files}}
