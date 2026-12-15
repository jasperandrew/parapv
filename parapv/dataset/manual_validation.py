"""Select released ParaPV pairs and persist an annotator's confirmed judgments."""

from __future__ import annotations

import argparse
import csv
from itertools import pairwise
from pathlib import Path
import random
import re

from parapv.dataset.dataset_export import FINAL_CSV_FIELDS, dataset_csv_bytes
from parapv.dataset.manual_review import QUESTIONS, REVIEW_HELP, review
from parapv.dataset.metrics_frequency import normalize_lemma
from parapv.dataset.paired_export import FINAL_REFERENCES, valid_record_ids
from parapv.dataset.prepare import DATASETS, default_pools
from parapv.tools.io import digest, file_hash, lock, read_json, read_jsonl, write_bytes
from parapv.tools.jev import validate_run_name
from parapv.tools.paths import OUTPUT, PACKAGE, default_path_help

RELEASE_DIR = PACKAGE.parent / 'release'
REVIEW_DIR = OUTPUT / 'manual-validation'
DEFAULT_SIZE = 50
DEFAULT_SEED = 42
PAWS_PREFIXES = {'labeled_final', 'labeled_swap', 'unlabeled_final'}
ITEM_FIELDS = ('release_sha256', 'assignment_sha256', 'id', 'mode', 'annotator', 'source_sentence',
               'target_pv', 'target_pv_lemma', 'paraphrase_sentence')
# The CSV schema is independent of the order in which questions are asked.
JUDGMENT_FIELDS = ('target_is_phrasal_verb', 'pv_handling', 'full_meaning_preserved',
                   'core_message_preserved', 'reference_usable')
FIELDS = (*ITEM_FIELDS, *JUDGMENT_FIELDS, 'notes')
LEGACY_JUDGMENTS = ('full_meaning_preserved', 'core_message_preserved', 'reference_usable', 'pv_handling')
LEGACY_FIELDS = (*ITEM_FIELDS, *LEGACY_JUDGMENTS, 'notes')


def configure_parser(parser):
    parser.description = 'Review ParaPV paraphrases in the terminal and save confirmed judgments to a CSV.'
    parser.formatter_class = argparse.RawDescriptionHelpFormatter
    parser.epilog = REVIEW_HELP
    parser.add_argument('--annotator', required=True, metavar='ID',
                        help='Reviewer ID recorded in the CSV and used for the default output directory.')
    parser.add_argument('--release-dir', type=Path, default=RELEASE_DIR, metavar='DIR',
                        help='Directory containing parapv.csv and parapv-details.jsonl '
                             f'{default_path_help(RELEASE_DIR)}')
    parser.add_argument('--out-dir', type=Path, metavar='DIR',
                        help='Write annotations.csv here. Defaults to output/manual-validation/ID from the repo root.')
    parser.add_argument('--config', type=Path, metavar='JSON',
                        help='Version 1 JSON selection file with include_ids or samples. '
                             'Use this in place of --sample-size and --seed.')
    parser.add_argument('--sample-size', type=int, metavar='N',
                        help=f'Number of source rows to sample without --config (default: {DEFAULT_SIZE}). '
                             'Each source contributes two paraphrases.')
    parser.add_argument('--seed', type=int, metavar='N',
                        help=f'Random seed for the sample and queue without --config (default: {DEFAULT_SEED}).')


def selection_settings(config, size, seed):
    if config is None:
        size = DEFAULT_SIZE if size is None else size
        if size <= 0:
            raise ValueError('--sample-size must be a positive integer')
        return {'version': 1, 'seed': DEFAULT_SEED if seed is None else seed, 'include_ids': [],
                'samples': [{'name': 'random', 'count': size}]}
    if size is not None or seed is not None:
        raise ValueError('--config supplies the selection settings. Omit --sample-size and --seed.')

    saved = read_json(config)
    if (not isinstance(saved, dict) or saved.keys() - {'version', 'seed', 'include_ids', 'samples'}
            or type(saved.get('version')) is not int or saved['version'] != 1):
        raise ValueError(f'{config} must be a version 1 validation config with known fields')
    seed = saved.get('seed', DEFAULT_SEED)
    ids = saved.get('include_ids', [])
    groups = saved.get('samples', [])
    if type(seed) is not int:
        raise ValueError('config seed must be an integer')
    if (not isinstance(ids, list) or any(type(number) is not int or number <= 0 for number in ids)
            or len(ids) != len(set(ids))):
        raise ValueError('include_ids must be a list of distinct positive release IDs')
    if not isinstance(groups, list) or not (groups or ids):
        raise ValueError('config must select at least one source using include_ids or samples')

    samples = []
    names = set()
    for group in groups:
        if not isinstance(group, dict) or group.keys() - {'name', 'count', 'corpora', 'pv_lemmas'}:
            raise ValueError('each sample must be an object with known fields')
        name, count = group.get('name'), group.get('count')
        if not isinstance(name, str) or not name.strip() or name.strip() in names:
            raise ValueError('sample groups require distinct nonempty names')
        name = name.strip()
        if type(count) is not int or count <= 0:
            raise ValueError(f'sample {name!r} must have a positive integer count')
        sample = {'name': name, 'count': count}
        for field in ('corpora', 'pv_lemmas'):
            if field not in group:
                continue
            values = group[field]
            if (not isinstance(values, list) or not values
                    or any(not isinstance(value, str) or not value.strip() for value in values)):
                raise ValueError(f'sample {name!r} {field} must be a nonempty list of strings')
            sample[field] = sorted({normalize_lemma(value) for value in values})
        if set(sample.get('corpora', ())) - set(DATASETS):
            raise ValueError(f'sample {name!r} contains an unknown corpus')
        names.add(name)
        samples.append(sample)
    return {'version': 1, 'seed': seed, 'include_ids': ids, 'samples': samples}


def record_corpus(record):
    prefix = record.partition(':')[0]
    return 'paws' if prefix in PAWS_PREFIXES else prefix


def load_release(directory):
    dataset = directory / 'parapv.csv'
    details = directory / 'parapv-details.jsonl'
    hashes = {path.name: file_hash(path) for path in (dataset, details)}
    metadata = {}
    for row in read_jsonl(details):
        if not isinstance(row, dict):
            raise ValueError('ParaPV release details must contain one JSON object per row')
        number, lemma = row.get('id'), row.get('target_pv_lemma')
        if (type(number) is not int or number <= 0 or number in metadata
                or not isinstance(lemma, str) or not lemma.strip() or not valid_record_ids(row.get('record_ids'))):
            raise ValueError(f'invalid ParaPV release details for ID {number!r}')
        metadata[number] = row

    sources = {}
    with dataset.open(encoding='utf-8', newline='') as handle:
        reader = csv.DictReader(handle, strict=True)
        if reader.fieldnames != list(FINAL_CSV_FIELDS):
            raise ValueError('unexpected ParaPV release CSV header')
        for line, row in enumerate(reader, 2):
            if None in row or any(value is None or not value.strip() for value in row.values()):
                raise ValueError(f'invalid ParaPV release CSV record {line}')
            try:
                number = int(row['id'])
            except ValueError:
                raise ValueError(f'invalid ParaPV release ID in CSV record {line}') from None
            if row['id'] != str(number) or number in sources or number not in metadata:
                raise ValueError(f'unmatched or duplicate ParaPV release ID {row["id"]!r}')
            detail = metadata[number]
            sources[number] = {**row, 'target_pv_lemma': detail['target_pv_lemma'],
                               'record_ids': detail['record_ids'],
                               'corpora': {record_corpus(record) for record in detail['record_ids']}}
    if not sources or sources.keys() != metadata.keys():
        raise ValueError('ParaPV release CSV and details must contain the same nonempty set of IDs')
    if any(hashes[path.name] != file_hash(path) for path in (dataset, details)):
        raise ValueError('ParaPV release changed while loading')
    return sources, digest(hashes)


def select_sources(sources, settings, rng):
    selected = set(settings['include_ids'])
    if unknown := selected - sources.keys():
        raise ValueError(f'unknown release IDs in include_ids: {", ".join(map(str, sorted(unknown)))}')
    for group in settings['samples']:
        corpora = set(group.get('corpora', ()))
        lemmas = set(group.get('pv_lemmas', ()))
        eligible = sorted(number for number, row in sources.items() if number not in selected
                          and (not corpora or corpora & row['corpora'])
                          and (not lemmas or normalize_lemma(row['target_pv_lemma']) in lemmas))
        count = group['count']
        if count > len(eligible):
            raise ValueError(f'sample {group["name"]!r} requested {count} sources with {len(eligible)} available')
        selected.update(rng.sample(eligible, count))
    return sorted(selected)


def valid_span(span, source):
    return (isinstance(span, (list, tuple)) and len(span) == 2
            and all(type(offset) is int for offset in span) and 0 <= span[0] < span[1] <= len(source))


def prepared_targets(record_ids):
    """Look up available original target selections without loading a parser."""
    targets = {}
    corpora = {record_corpus(record) for record in record_ids}
    for corpus, path in default_pools().items():
        if corpus not in corpora or not path.is_file():
            continue
        for row in read_jsonl(path):
            record = row['record_id']
            if record not in record_ids:
                continue
            source = row['source_sentence']
            provenance = row.get('provenance', {})
            selection = provenance.get('selection')
            if selection and not selection.get('span_mapping_error'):
                targets[record] = (source, (selection.get('head_span'), selection.get('particle_span')))
            elif corpus == 'tu_roth_2012':
                # Tu & Roth records the whole target phrase as a single character range.
                position = provenance.get('annotation', {}).get('position')
                if valid_span(position, source):
                    start, end = position
                    target = source[start:end]
                    if target == row['target_pv']:
                        spans = tuple((start + word.start(), start + word.end()) for word in re.finditer(r'\S+', target))
                        targets[record] = source, spans
    return targets


def surface_spans(source, words):
    """Match one ordered sequence of whole words within a sentence, or leave it unresolved."""
    patterns = [re.compile(r'(?<!\w)' + re.escape(word) + r'(?!\w)', re.IGNORECASE) for word in words]
    boundaries = [0, *(match.end() for match in re.finditer(r'(?<=[.!?])\s+|[\r\n]+', source)), len(source)]
    found = ()
    for start, end in pairwise(boundaries):
        matches = []
        cursor = start
        for pattern in patterns:
            match = pattern.search(source, cursor, end)
            if match is None:
                break
            matches.append(match.span())
            cursor = match.end()
        if len(matches) != len(patterns):
            continue
        # The first match for each word yields the earliest sequence. In any later sequence,
        # the rightmost changed word must still fit before the next word in this sequence.
        limits = [left for left, _ in matches[1:]] + [end]
        if found or any(pattern.search(source, left + 1, limit)
                        for pattern, (left, _), limit in zip(patterns, matches, limits)):
            return ()
        found = tuple(matches)
    return found


def target_spans(row, targets):
    source = row['source']
    words = row['target_pv'].split()
    stored = set()
    for record in row['record_ids']:
        text, spans = targets.get(record, (None, ()))
        if text != source or len(spans) != len(words):
            continue
        if all(valid_span(span, source) and source[slice(*span)].casefold() == word.casefold()
               for span, word in zip(spans, words)):
            ordered = tuple(sorted(map(tuple, spans)))
            if all(left[1] <= right[0] for left, right in pairwise(ordered)):
                stored.add(ordered)
    if len(stored) == 1:
        return stored.pop()
    if stored:
        return ()
    return surface_spans(source, words)


def build_queue(sources, release, settings, annotator):
    rng = random.Random(settings['seed'])
    selected = select_sources(sources, settings, rng)
    queue = [(number, mode) for number in selected for mode in FINAL_REFERENCES]
    rng.shuffle(queue)
    targets = prepared_targets({record for number in selected for record in sources[number]['record_ids']})
    spans = {number: target_spans(sources[number], targets) for number in selected}
    assignment = digest({'release': release, 'settings': settings, 'queue': queue, 'target_spans': spans})
    rows = []
    for number, mode in queue:
        source = sources[number]
        rows.append({'release_sha256': release, 'assignment_sha256': assignment, 'id': str(number),
                     'mode': mode, 'annotator': annotator, 'source_sentence': source['source'],
                     'target_pv': source['target_pv'], 'target_pv_lemma': source['target_pv_lemma'],
                     'paraphrase_sentence': source[FINAL_REFERENCES[mode]],
                     **dict.fromkeys(JUDGMENT_FIELDS, ''), 'notes': ''})
    return rows, [spans[number] for number, _ in queue]


def resume_rows(path, expected):
    with path.open(encoding='utf-8', newline='') as handle:
        reader = csv.DictReader(handle, strict=True)
        legacy = reader.fieldnames == list(LEGACY_FIELDS)
        if not legacy and reader.fieldnames != list(FIELDS):
            raise ValueError(f'unexpected annotations CSV header in {path}')
        rows = list(reader)
    if (len(rows) != len(expected)
            or any(None in row or None in row.values() or any(row[field] != item[field] for field in ITEM_FIELDS)
                   for row, item in zip(rows, expected))):
        raise ValueError(f'saved annotations do not match the release, assignment, or annotator in {path}. '
                         'Use a new --out-dir for a different assignment.')
    for index, row in enumerate(rows, 1):
        if legacy:
            row['target_is_phrasal_verb'] = ''
        if not row['notes'] and all(not row[field] for field in JUDGMENT_FIELDS):
            continue
        # A migrated pair can have all four original answers and a blank source judgment.
        if any(row[field] not in choices.values() and (row[field] or field in LEGACY_JUDGMENTS)
               for field, (_, choices) in QUESTIONS.items()):
            raise ValueError(f'invalid saved labels for pair {index} in {path}')
    return rows


def validate(args):
    try:
        validate_run_name(args.annotator)
    except ValueError:
        raise ValueError('--annotator must be a single ID using letters, numbers, dots, underscores, or hyphens') from None
    directory = args.out_dir if args.out_dir is not None else REVIEW_DIR / args.annotator
    path = directory / 'annotations.csv'
    try:
        settings = selection_settings(args.config, args.sample_size, args.seed)
        sources, release = load_release(args.release_dir)
        expected, spans = build_queue(sources, release, settings, args.annotator)

        def save(rows):
            write_bytes(path, dataset_csv_bytes(rows, FIELDS))

        with lock(directory):
            if path.exists():
                rows = resume_rows(path, expected)
            else:
                rows = expected
                save(rows)
            return review(rows, spans, path, save)
    except csv.Error as exc:
        raise ValueError(f'invalid CSV: {exc}') from exc
