"""Preview or compute metrics for the completed paired ParaPV release."""

import argparse
import hashlib
import json
import logging
import math
from pathlib import Path

from parapv.dataset.metrics_frequency import frequency_table, normalize_lemma
from parapv.dataset.metrics_models import LocalModels
from parapv.dataset.metrics_report import CATEGORICAL, NUMERIC, render_report, summarize, values_for
from parapv.dataset.metrics_values import MEANING_THRESHOLD, TRANSITIONS, meaning_scores, measure
from parapv.dataset.paired_export import load_release
from parapv.dataset.prepare import ROOT, load_prepared
from parapv.pipeline.prompts import MODES
from parapv.tools.io import append, bind, digest, events, file_hash, lock, read_json, write_bytes, write_json, write_jsonl
from parapv.tools.jev import csv_bytes
from parapv.tools.paths import OUTPUT, default_path_help

LOG = logging.getLogger(__name__)
DEFAULT_WORK = OUTPUT
DEFAULT_MCCARTHY = ROOT / 'sources/mccarthy2003/mccarthy_gs.csv'
REPORTS = ('per-paraphrase.jsonl', 'pv-frequency.csv', 'report.md')


def release_inputs(work):
    LOG.info('Validating paired ParaPV release in %s', work / 'exports')
    rows, hashes = load_release(work)
    if any(not row.get('target_pv_lemma') for row in rows):
        LOG.info('Resolving older export lemmas from the prepared snapshot')
        manifest = work / 'prepared/manifest.json'
        hashes['prepared/manifest.json'] = file_hash(manifest)
        if 'sources.jsonl' not in read_json(manifest)['files']:
            raise ValueError('prepared manifest lacks the source snapshot hash')
        prepared = {row['source_id']: row for row in load_prepared(work)}
        if file_hash(manifest) != hashes['prepared/manifest.json']:
            raise ValueError('prepared manifest changed during validation')
        for row in rows:
            if not row.get('target_pv_lemma'):
                source = prepared.get(row['source_id'])
                if (source is None or source['source_sentence'] != row['source_sentence']
                        or source['record_ids'] != row['record_ids']):
                    raise ValueError(f"prepared source mismatch for dataset ID {row['id']}")
                row['target_pv_lemma'] = source.get('target_pv_lemma')
    return rows, hashes


def normalize_targets(rows):
    for row in rows:
        lemma = row.get('target_pv_lemma')
        if not isinstance(lemma, str) or not normalize_lemma(lemma):
            raise ValueError(f"invalid target lemma for dataset ID {row['id']}")
        row['target_pv_lemma'] = normalize_lemma(lemma)


def archive_digest(rows):
    return digest([
        (row['id'], row['source_id'], row['source_sentence'], row['target_pv_lemma'], row['datasets'],
         [(mode, row['references'][mode]['selected_reference_sentence'], meaning_scores(row, mode))
          for mode in MODES])
        for row in rows
    ])


def inputs(work, mccarthy, *, from_final=False):
    if from_final:
        from parapv.dataset.final_archive import replay_final

        LOG.info('Replaying committed generations and Jev scores')
        with lock(work, shared=True):
            rows = replay_final(load_prepared(work)).scoring_rows()
        hashes = {}
    else:
        rows, hashes = release_inputs(work)
    normalize_targets(rows)
    if from_final:
        hashes['scoring_inputs'] = archive_digest(rows)
    mccarthy_bytes = Path(mccarthy).read_bytes()
    hashes['mccarthy_csv'] = hashlib.sha256(mccarthy_bytes).hexdigest()
    frequencies, coverage = frequency_table(rows, mccarthy_bytes)
    return rows, hashes, frequencies, coverage


def batch_rows(sources, engine, batch_size):
    entries = [(row, mode) for row in sources for mode in MODES]
    pairs = [(row['source_sentence'], row['references'][mode]['selected_reference_sentence'])
             for row, mode in entries]
    parsed, bert, cola = engine.score(pairs, batch_size)
    return [measure(row, mode, parsed, b, c) for (row, mode), b, c in zip(entries, bert, cola, strict=True)]


def validate_rows(rows, sources):
    expected = [(row['id'], row['source_id'], mode, row['datasets'], row['target_pv_lemma'])
                for row in sources for mode in MODES]
    keys = ('id', 'source_id', 'mode', 'datasets', 'target_pv_lemma')
    if [tuple(row[key] for key in keys) for row in rows] != expected:
        raise ValueError('metrics rows do not align with the requested pairs')
    for field in NUMERIC:
        if any(type(value) not in (int, float) or not math.isfinite(value) for value in values_for(rows, field)):
            raise ValueError(f'invalid numeric metrics for {field}')
    for field, labels in {**CATEGORICAL, 'sentence_form_transition': TRANSITIONS}.items():
        if any(value not in labels for value in values_for(rows, field)):
            raise ValueError(f'invalid categorical metrics for {field}')


def recover(checkpoint, configuration_sha, sources, batch_size):
    rows = []
    for batch in events(checkpoint, recover=True):
        start = len(rows) // len(MODES)
        if (start >= len(sources) or batch.get('start') != start
                or batch.get('configuration_sha256') != configuration_sha
                or batch.get('rows_sha256') != digest(batch.get('rows'))):
            raise ValueError('invalid metrics checkpoint')
        validate_rows(batch['rows'], sources[start:start + batch_size])
        rows.extend(batch['rows'])
    return rows


def validate_publication(directory, config, run_id):
    summary = read_json(directory / 'summary.json')
    if (summary.get('status') != 'complete' or summary.get('configuration') != config
            or summary.get('run_id') != run_id
            or summary.get('output_sha256') != {name: file_hash(directory / name) for name in REPORTS}):
        raise ValueError(f'invalid completed metrics publication: {directory}')
    return summary


def publish(state, directory, summary, rows, sources, frequencies):
    validate_rows(rows, sources)
    staged = state / 'publication'
    write_jsonl(staged / 'per-paraphrase.jsonl', rows)
    write_bytes(staged / 'pv-frequency.csv', csv_bytes(list(frequencies.values())))
    write_bytes(staged / 'report.md', render_report(summary).encode('utf-8'))
    summary['output_sha256'] = {name: file_hash(staged / name) for name in REPORTS}
    write_json(staged / 'summary.json', summary)
    validate_publication(staged, summary['configuration'], summary['run_id'])
    staged.rename(directory)


def execute(work=DEFAULT_WORK, *, mccarthy_csv=DEFAULT_MCCARTHY, run=False, limit=None,
            batch_size=16, download_models=False, from_final=False, model_factory=LocalModels,
            lemma_corrections=None, exclusions=None, reuse_metrics_run=None, from_original_archive=False):
    if batch_size < 1 or (limit is not None and limit < 1):
        raise ValueError('batch size and limit must be positive')
    if download_models and not run:
        raise ValueError('--download-models requires --run')
    work = Path(work)
    revision_options = (lemma_corrections, exclusions, reuse_metrics_run)
    if (from_final and from_original_archive
            or not from_final and any(option is not None for option in revision_options)):
        raise ValueError('revision inputs require --from-final and cannot be used with --from-original-archive')
    if from_final:
        if limit is not None:
            raise ValueError('--from-final uses the complete revised cohort')
        from parapv.dataset.release_revision import (
            DEFAULT_CORRECTIONS, DEFAULT_EXCLUSIONS, original_metrics_path, revised_metrics,
        )

        return revised_metrics(work, lemma_corrections or DEFAULT_CORRECTIONS, exclusions or DEFAULT_EXCLUSIONS,
                               reuse_metrics_run or original_metrics_path(DEFAULT_WORK), mccarthy_csv,
                               run=run, download_models=download_models)
    rows, hashes, frequencies, coverage = inputs(work, mccarthy_csv, from_final=from_original_archive)
    sources = rows[:limit]
    cohort = {
        'full_sources': len(rows), 'full_paraphrases': len(rows) * len(MODES),
        'selected_sources': len(sources), 'selected_paraphrases': len(sources) * len(MODES),
        'sources_with_attached_jev_meaning': sum(
            all(None not in meaning_scores(row, mode).values() for mode in MODES) for row in rows),
        'smoke_run': limit is not None,
    }
    result = {'cohort': cohort, 'frequency': coverage}
    input_kind = {'input_kind': 'final_archive'} if from_original_archive else {}
    if not run:
        return {**result, 'status': 'preview', 'input_sha256': hashes, **input_kind}

    engine = model_factory(download_models)
    config = {'version': 1, 'input_sha256': hashes, 'limit': limit, 'batch_size': batch_size,
              'meaning_threshold': MEANING_THRESHOLD, 'models': engine.fingerprint, **input_kind}
    configuration_sha = digest(config)
    run_id = ('smoke-' if limit is not None else 'full-') + configuration_sha
    root = work / ('metrics' if from_original_archive else 'exports/metrics')
    directory = root / run_id
    state = root / '.checkpoints' / run_id
    with lock(state):
        if directory.exists():
            LOG.info('Validating completed run %s', run_id)
            return validate_publication(directory, config, run_id)
        bind(state / 'configuration.json', config)
        checkpoint = state / 'batches.jsonl'
        measured = recover(checkpoint, configuration_sha, sources, batch_size)
        start = len(measured) // len(MODES)
        LOG.info('Run %s has %d/%d paired sources checkpointed', run_id, start, len(sources))
        for offset in range(start, len(sources), batch_size):
            batch = sources[offset:offset + batch_size]
            LOG.info('Scoring dataset IDs %d–%d of %d', offset + 1, offset + len(batch), len(sources))
            scored = batch_rows(batch, engine, batch_size)
            validate_rows(scored, batch)
            append(checkpoint, {'start': offset, 'configuration_sha256': configuration_sha,
                                'rows_sha256': digest(scored), 'rows': scored})
            measured.extend(scored)
            LOG.info('Checkpointed %d/%d paired sources', offset + len(batch), len(sources))
        LOG.info('Aggregating metrics and validating reports')
        summary = {**result, **summarize(measured, frequencies), 'status': 'complete',
                   'configuration': config, 'run_id': run_id}
        publish(state, directory, summary, measured, sources, frequencies)
        LOG.info('Published four reports to %s', directory)
        return summary


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog='python -m parapv.dataset.metrics',
        description='Measure meaning, target replacement, BERTScore, sentence form, and acceptability. '
                    'The default previews the completed paired export and its frequency coverage. '
                    'Add --run to compute and save scores locally.',
        epilog='Regular runs write exports/metrics/RUN_ID under the workspace. Archive runs write '
               'metrics/RUN_ID. Rerun with the same inputs and settings to resume saved batches.',
    )
    parser.add_argument('--work-dir', type=Path, default=DEFAULT_WORK,
                        help='Workspace containing the paired export or the prepared archive inputs '
                             f'{default_path_help(DEFAULT_WORK)}')
    parser.add_argument('--mccarthy-csv', type=Path, default=DEFAULT_MCCARTHY, metavar='CSV',
                        help='McCarthy frequency table with pv and freq columns '
                             f'{default_path_help(DEFAULT_MCCARTHY)}')
    archive = parser.add_mutually_exclusive_group()
    archive.add_argument('--from-final', action='store_true',
                         help='Score the complete revised release using original archive metrics and the '
                              'approved lemma corrections and exclusions.')
    archive.add_argument('--from-original-archive', action='store_true',
                         help='Build baseline metrics from committed runs before applying release corrections '
                              'or exclusions. Start with a prepared workspace.')
    parser.add_argument('--lemma-corrections', type=Path, metavar='CSV',
                        help='Approved lemma corrections for --from-final '
                             '(default: parapv/data/release/lemma-corrections.csv).')
    parser.add_argument('--exclusions', type=Path, metavar='CSV',
                        help='Approved source exclusions for --from-final '
                             '(default: parapv/data/release/exclusions.csv).')
    parser.add_argument('--reuse-metrics-run', type=Path, metavar='DIR',
                        help='Completed original archive metrics directory for --from-final. The default '
                             'uses the original run attached to the default workspace release.')
    parser.add_argument('--run', action='store_true', help='Run local model inference and write reports.')
    parser.add_argument('--download-models', action='store_true',
                        help='Allow missing models to be downloaded. Requires --run.')
    parser.add_argument('--limit', type=int, metavar='N',
                        help='Score the first N paired sources as a smoke run. The default uses the full cohort. '
                             '--from-final requires the full cohort.')
    parser.add_argument('--batch-size', type=int, default=16, metavar='N',
                        help='Paired sources per checkpoint and maximum model batch size for regular and '
                             'original archive scoring (default: %(default)s).')
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
    from_archive = args.from_final or args.from_original_archive
    try:
        result = execute(args.work_dir, mccarthy_csv=args.mccarthy_csv, run=args.run, limit=args.limit,
                         batch_size=args.batch_size, download_models=args.download_models, from_final=args.from_final,
                         from_original_archive=args.from_original_archive,
                         lemma_corrections=args.lemma_corrections, exclusions=args.exclusions,
                         reuse_metrics_run=args.reuse_metrics_run)
    except (ValueError, OSError, ImportError, RuntimeError) as exc:
        parser.exit(1, f'{parser.prog}: {exc}\n')
    if args.run:
        result = {'status': result['status'], 'run_id': result['run_id'], 'cohort': result['cohort'],
                  'directory': str(args.work_dir / ('metrics' if from_archive else 'exports/metrics') / result['run_id'])}
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
