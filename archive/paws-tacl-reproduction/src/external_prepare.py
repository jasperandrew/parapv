"""Prepare selected ParaAMR and all saved ParaSCI candidates for integration."""
from __future__ import annotations

import json
import math
import sqlite3
from collections import Counter
from pathlib import Path

from integration_io import bind_manifest, digest, directory_lock, write_json, write_jsonl
from paws_judge import read_jsonl, source_file_sha256
from pv_parsing import extract_sentence_vpc_spans


DATASETS = {'paraamr': {'paraamr_small'}, 'parasci': {'parasci_acl', 'parasci_arxiv'}}


def read_candidates(input_path: Path, corpus: str) -> list[dict]:
    if corpus not in DATASETS:
        raise ValueError(f'unsupported corpus: {corpus}')
    rows, ids = read_jsonl(input_path), set()
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError('expected candidate object')
        for field in ('src_set', 'src_split', 'sentence1', 'sentence2', 'pv'):
            if not isinstance(row.get(field), str) or not row[field].strip():
                raise ValueError(f'missing candidate field: {field}')
        if row['src_set'] not in DATASETS[corpus]:
            raise ValueError(f'candidate source set does not match {corpus}: {row["src_set"]}')
        allowed_splits = {'all'} if corpus == 'paraamr' else {'train', 'val', 'test'}
        if row['src_split'] not in allowed_splits:
            raise ValueError(f'invalid released split: {row["src_split"]}')
        for field in ('src_id', 'source_line'):
            if type(row.get(field)) is not int or row[field] < 1:
                raise ValueError(f'invalid candidate field: {field}')
        for field in ('sentence1_vpcs', 'sentence2_vpcs'):
            if (not isinstance(row.get(field), list)
                    or any(not isinstance(v, str) or not v.strip() for v in row[field])):
                raise ValueError(f'invalid candidate field: {field}')
        if corpus == 'paraamr' and row['pv'] not in row['sentence1_vpcs']:
            raise ValueError('selected PV is not in the original source; use source-only filtered inputs')
        if row['pv'] not in row['sentence1_vpcs'] + row['sentence2_vpcs']:
            raise ValueError('selected PV is missing from both saved candidate sides')
        if set(row['sentence1_vpcs']) & set(row['sentence2_vpcs']):
            raise ValueError('candidate violates saved no-shared-PV curation rule')
        if corpus == 'paraamr':
            if type(row.get('paraphrase_index')) is not int or row['paraphrase_index'] < 1:
                raise ValueError('invalid candidate field: paraphrase_index')
            value = row.get('perplexity')
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError('invalid candidate field: perplexity')
        key = (row['src_set'], row['src_split'], row['source_line'])
        if key in ids:
            raise ValueError('duplicate source record; use one ParaAMR pair per source (lowest-perplexity filtered input)')
        ids.add(key)
    return sorted(rows, key=lambda row: (row['src_set'], row['src_split'], row['source_line']))


def record_id(row: dict, corpus: str) -> str:
    return f'{corpus}:{row["src_set"]}:{row["src_split"]}:{row["source_line"]}'


def source_field(row: dict) -> str:
    return 'sentence1' if row['pv'] in row['sentence1_vpcs'] else 'sentence2'


def prepare_external(input_path: Path, out_dir: Path, *, corpus: str, parser_config: dict,
                     pipeline_factory, evidence_paths=(), batch_size=32,
                     retry_failures=False, on_progress=None) -> dict:
    """Parse only candidate sources; orient ParaSCI to the selected PV side."""
    if batch_size < 1:
        raise ValueError('batch_size must be positive')
    evidence_paths = list(evidence_paths)
    outputs = {out_dir / name for name in ('preparation-config.json', 'manifest.json', 'coverage.json',
                                          'sources.jsonl', 'selection-diagnostics.jsonl', 'parses.sqlite3',
                                          '.integration.lock')}
    if {path.resolve() for path in (input_path, *evidence_paths)} & {p.resolve() for p in outputs}:
        raise ValueError('preparation outputs must not overwrite inputs')
    rows = read_candidates(input_path, corpus)
    evidence = [{'path': str(path), 'sha256': source_file_sha256(path),
                 'manifest': json.loads(path.read_text(encoding='utf-8'))} for path in evidence_paths]
    config = {
        'kind': 'external-source-preparation-v1', 'dataset_source': corpus,
        'input_sha256': source_file_sha256(input_path), 'curation_evidence': evidence,
        'parser_config': parser_config, 'batch_size': batch_size,
        'implementation_sha256': {name: source_file_sha256(Path(__file__).with_name(name))
                                  for name in ('external_prepare.py', 'pv_parsing.py')},
        'selection_policy': ('ParaAMR original sentence1, supplied lowest-perplexity selection; '
                             'ParaSCI either-side orientation; saved PV lemma; '
                             'first mapped matching occurrence; one row per release source record'),
    }
    texts = list(dict.fromkeys(row[source_field(row)] for row in rows))
    with directory_lock(out_dir):
        bind_manifest(out_dir / 'preparation-config.json', config)
        with sqlite3.connect(out_dir / 'parses.sqlite3') as db:
            db.execute('CREATE TABLE IF NOT EXISTS metadata (signature TEXT NOT NULL)')
            signature = digest(config)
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
        for row in rows:
            field = source_field(row)
            reference_field = 'sentence2' if field == 'sentence1' else 'sentence1'
            text = row[field]
            parse = parsed[text]
            matching = [candidate for candidate in parse.get('candidates', []) if candidate['lemma'] == row['pv']]
            mapped = sorted([c for c in matching if not c.get('span_mapping_error')],
                            key=lambda c: (c['head_span'][0], c['particle_span'][0]))
            status = ('parser_failure' if parse['status'] == 'parser_failure' else
                      'ambiguous_span_mapping' if any(c.get('span_mapping_error') for c in matching) else
                      'selected' if mapped else 'saved_target_not_detected')
            selected = mapped[0] if status == 'selected' else None
            identifier = record_id(row, corpus)
            diagnostics.append({'record_id': identifier, 'status': status, 'target_pv_lemma': row['pv'],
                                'source_sentence': text, 'source_field': field,
                                'detected_candidates': parse.get('candidates', []),
                                'selected_candidate': selected, 'parser_error': parse.get('error')})
            if selected:
                sources.append({
                    'record_id': identifier, 'dataset_source': corpus,
                    'source_sentence': text, 'target_pv': selected['surface'],
                    'target_pv_lemma': row['pv'], 'reference_sentence': row[reference_field],
                    'provenance': {'annotation': row, 'selection': selected,
                                   'input_path': str(input_path), 'input_sha256': config['input_sha256'],
                                   'curation_evidence': evidence, 'preparation_signature': signature,
                                   'orientation': {'source': field, 'reference': reference_field},
                                   'released_split': row['src_split'],
                                   'reference_status': 'original corpus candidate; not human-reviewed or Jev-validated'},
                })
        sources.sort(key=lambda row: row['record_id'])
        coverage = {'dataset_source': corpus, 'candidate_source_count': len(rows),
                    'unique_sentence_count': len(texts), 'prepared_count': len(sources),
                    'reversed_pairs': sum(source_field(row) == 'sentence2' for row in rows),
                    'status_counts': dict(Counter(row['status'] for row in diagnostics)),
                    'prepared_by_released_split': dict(Counter(
                        row['provenance']['released_split'] for row in sources)),
                    'distinct_target_lemmas': len({row['target_pv_lemma'] for row in sources})}
        write_jsonl(out_dir / 'selection-diagnostics.jsonl', diagnostics)
        write_json(out_dir / 'coverage.json', coverage)
        if len(sources) != len(rows):
            raise ValueError('some saved targets could not be recovered; inspect coverage.json and '
                             'selection-diagnostics.jsonl; no sources published')
        write_jsonl(out_dir / 'sources.jsonl', sources)
        write_json(out_dir / 'manifest.json', {
            'configuration': config, 'coverage': coverage,
            'outputs_sha256': {name: source_file_sha256(out_dir / name) for name in
                               ('sources.jsonl', 'selection-diagnostics.jsonl', 'coverage.json')}})
        return coverage
