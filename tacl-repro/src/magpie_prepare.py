"""Validate MAGPIE releases and select dependency PVs inside annotation ranges."""
from __future__ import annotations

import json
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path

from integration_io import bind_manifest, digest, directory_lock, write_json, write_jsonl
from paws_judge import read_jsonl, source_file_sha256
from pv_parsing import extract_sentence_vpc_spans


ATTRIBUTION = {
    'corpus': 'MAGPIE: A Large Corpus of Potentially Idiomatic Expressions',
    'authors': 'Haagsma, Bos and Nissim (2020)',
    'repository': 'https://github.com/hslh/magpie-corpus',
    'paper': 'https://aclanthology.org/2020.lrec-1.35/',
    'license': 'CC BY 4.0 (see other-data/magpie-corpus/LICENSE)',
    'source_corpus': 'British National Corpus (BNC)',
}
SELECTION_POLICY = 'compound:prt; VERB/AUX; both spans in range union; first head then particle'


def read_annotations(random_path: Path, typebased_path: Path) -> list[dict]:
    def indexed(path):
        result = {}
        for row in read_jsonl(path):
            identifier = row.get('id')
            if type(identifier) not in {int, str} or not str(identifier):
                raise ValueError(f'invalid annotation ID in {path}')
            key = str(identifier)
            if key in result:
                raise ValueError(f'duplicate annotation ID {key} in {path}')
            context = row.get('context')
            if (not isinstance(context, list) or len(context) < 3
                    or not isinstance(context[2], str) or not context[2].strip()):
                raise ValueError(f'nonempty context[2] required: {key}')
            if row.get('label') not in {'i', 'l'}:
                raise ValueError(f'invalid filtered sense label: {key}')
            if not isinstance(row.get('idiom'), str) or not row['idiom'].strip():
                raise ValueError(f'missing expression: {key}')
            if row.get('split') not in {'training', 'development', 'test'}:
                raise ValueError(f'invalid released split: {key}')
            offsets = row.get('offsets')
            if not isinstance(offsets, list) or not offsets:
                raise ValueError(f'missing offsets: {key}')
            for span in offsets:
                if (not isinstance(span, list) or len(span) != 2
                        or any(type(x) is not int for x in span)
                        or not 0 <= span[0] < span[1] <= len(context[2])):
                    raise ValueError(f'invalid character range: {key}: {span}')
            result[key] = row
        return result
    canonical, typebased = indexed(random_path), indexed(typebased_path)
    if canonical.keys() != typebased.keys():
        raise ValueError('filtered releases have different annotation IDs')
    result = []
    for key, row in canonical.items():
        other = typebased[key]
        if {k: v for k, v in row.items() if k != 'split'} != {
                k: v for k, v in other.items() if k != 'split'}:
            raise ValueError(f'filtered annotation content mismatch: {key}')
        result.append({'annotation': row, 'released_splits': {
            'random': row['split'], 'typebased': other['split']}})
    return result


def covered(span: list[int] | None, ranges: list[list[int]]) -> bool:
    """Containment in a union allows overlapping/adjacent/unordered ranges."""
    if span is None:
        return False
    cursor, end = span
    for start, stop in sorted(ranges):
        if stop <= cursor:
            continue
        if start > cursor:
            return False
        cursor = max(cursor, stop)
        if cursor >= end:
            return True
    return False


def select_annotation(item: dict, parse: dict) -> tuple[dict | None, dict]:
    annotation = item['annotation']
    candidates = parse.get('candidates', [])
    qualifying = sorted(
        [candidate for candidate in candidates
         if covered(candidate['head_span'], annotation['offsets'])
         and covered(candidate['particle_span'], annotation['offsets'])],
        key=lambda c: (c['head_span'][0], c['particle_span'][0]))
    # An unmapped candidate might precede a mapped one, unless its other
    # known span already rules out membership in this annotation.
    ambiguous = any(c.get('span_mapping_error')
                    and (c['head_span'] is None or covered(c['head_span'], annotation['offsets']))
                    and (c['particle_span'] is None or covered(c['particle_span'], annotation['offsets']))
                    for c in candidates)
    status = ('parser_failure' if parse['status'] == 'parser_failure' else
              'ambiguous_span_mapping' if ambiguous else
              'selected' if qualifying else
              'detected_pv_outside_annotations' if candidates else 'no_detected_pv')
    identifier = f"magpie:all:{annotation['id']}"
    diagnostic = {
        'record_id': identifier, 'expression': annotation['idiom'],
        'source_expression_label': annotation['label'], 'status': status,
        'detected_candidates': candidates, 'qualifying_candidates': qualifying,
        'selected_candidate': qualifying[0] if status == 'selected' else None,
        'parser_error': parse.get('error'),
    }
    if status != 'selected':
        return None, diagnostic
    selected = qualifying[0]
    source = {
        'record_id': identifier, 'dataset_source': 'magpie',
        'source_sentence': annotation['context'][2],
        'target_pv': selected['surface'], 'target_pv_lemma': selected['lemma'],
        'provenance': {
            'corpus_attribution': ATTRIBUTION,
            'annotation': annotation, 'released_splits': item['released_splits'],
            'sense_label_scope': 'whole_annotated_expression',
            'bnc_document_id': annotation.get('document_id'),
            'bnc_sentence_no': annotation.get('sentence_no'),
            'selection_policy': SELECTION_POLICY,
            'selection': selected, 'qualifying_candidates': qualifying,
        },
    }
    return source, diagnostic


def prepare_magpie(random_path: Path, typebased_path: Path, out_dir: Path, *,
                   parser_config: dict, pipeline_factory, batch_size=32,
                   retry_failures=False, on_progress=None) -> dict:
    if batch_size < 1:
        raise ValueError('batch_size must be positive')
    outputs = {out_dir / name for name in ('preparation-config.json', 'manifest.json', 'coverage.json',
                                          'sources.jsonl', 'selection-diagnostics.jsonl', 'parses.sqlite3')}
    if {random_path.resolve(), typebased_path.resolve()} & {path.resolve() for path in outputs}:
        raise ValueError('preparation outputs must not overwrite inputs')
    inputs = {'random': source_file_sha256(random_path),
              'typebased': source_file_sha256(typebased_path)}
    expected = {'kind': 'magpie-preparation-v1', 'input_sha256': inputs,
                'parser_config': parser_config, 'batch_size': batch_size,
                'selection_policy': SELECTION_POLICY,
                'implementation_sha256': {
                    name: source_file_sha256(Path(__file__).with_name(name))
                    for name in ('magpie_prepare.py', 'pv_parsing.py')},
                'corpus_attribution': ATTRIBUTION}
    annotations = read_annotations(random_path, typebased_path)
    texts = list(dict.fromkeys(item['annotation']['context'][2] for item in annotations))
    with directory_lock(out_dir):
        bind_manifest(out_dir / 'preparation-config.json', expected)
        with sqlite3.connect(out_dir / 'parses.sqlite3') as db:
            db.execute('CREATE TABLE IF NOT EXISTS metadata (signature TEXT NOT NULL)')
            signature = digest(expected)
            saved = db.execute('SELECT signature FROM metadata').fetchall()
            if saved and saved != [(signature,)]:
                raise ValueError('incompatible parse cache configuration')
            if not saved:
                db.execute('INSERT INTO metadata VALUES (?)', (signature,))
            db.execute('CREATE TABLE IF NOT EXISTS parses (text TEXT PRIMARY KEY, result TEXT NOT NULL)')
            db.commit()
            parsed = {text: json.loads(value) for text, value in db.execute('SELECT text, result FROM parses')}
            pending = [text for text in texts if text not in parsed or
                       (retry_failures and parsed[text]['status'] == 'parser_failure')]
            done = len(texts) - len(pending)
            if on_progress:
                on_progress(done, len(texts))
            nlp = pipeline_factory() if pending else None
            def persist(text, result):
                parsed[text] = result
                db.execute('INSERT OR REPLACE INTO parses VALUES (?, ?)',
                           (text, json.dumps(result, ensure_ascii=False)))
                db.commit()
            def extract(text, doc):
                try:
                    return {'status': 'ok', 'candidates': extract_sentence_vpc_spans(doc, text)}
                except Exception as exc:
                    return {'status': 'parser_failure', 'error': str(exc)[:1000]}
            for start in range(0, len(pending), batch_size):
                batch = pending[start:start + batch_size]
                try:
                    docs = list(nlp.bulk_process(batch))
                    if len(docs) != len(batch):
                        raise RuntimeError('Stanza document count mismatch')
                except Exception:
                    # Isolate a bad document instead of losing the whole batch.
                    for text in batch:
                        try:
                            docs = list(nlp.bulk_process([text]))
                            if len(docs) != 1:
                                raise RuntimeError('Stanza document count mismatch')
                            persist(text, extract(text, docs[0]))
                        except Exception as exc:
                            persist(text, {'status': 'parser_failure', 'error': str(exc)[:1000]})
                else:
                    for text, doc in zip(batch, docs):
                        persist(text, extract(text, doc))
                done += len(batch)
                if on_progress:
                    on_progress(done, len(texts))
        sources, diagnostics = [], []
        coverage = defaultdict(Counter)
        for item in annotations:
            row, diagnostic = select_annotation(item, parsed[item['annotation']['context'][2]])
            diagnostics.append(diagnostic)
            if row:
                row['provenance']['preparation_signature'] = digest(expected)
                row['provenance']['input_sha256'] = inputs
                sources.append(row)
            coverage[(diagnostic['expression'], diagnostic['source_expression_label'])][diagnostic['status']] += 1
        report = {
            'annotation_count': len(annotations), 'unique_sentence_count': len(texts),
            'sense_label_counts': dict(Counter(item['annotation']['label'] for item in annotations)),
            'prepared_count': len(sources),
            'status_counts': dict(Counter(row['status'] for row in diagnostics)),
            'by_expression_and_sense_label': [
                {'expression': expression, 'source_expression_label': label,
                 'total': sum(counts.values()), 'statuses': dict(counts)}
                for (expression, label), counts in sorted(coverage.items())],
        }
        write_jsonl(out_dir / 'sources.jsonl', sources)
        write_jsonl(out_dir / 'selection-diagnostics.jsonl', diagnostics)
        write_json(out_dir / 'coverage.json', report)
        write_json(out_dir / 'manifest.json', {
            **expected, 'coverage': report,
            'output_sha256': {name: source_file_sha256(out_dir / name) for name in
                              ('sources.jsonl', 'selection-diagnostics.jsonl', 'coverage.json')}})
        return report
