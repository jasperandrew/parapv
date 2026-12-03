"""Apply approved decisions after validating the historical archive."""

import csv
from dataclasses import replace
from hashlib import sha256
import io
import logging
from pathlib import Path

from parapv.dataset.mccarthy_frequency import Replacement
from parapv.dataset.metrics_frequency import normalize_lemma
from parapv.dataset.prepare import ROOT
from parapv.tools.io import read_json

LOG = logging.getLogger(__name__)

RELEASE_DATA = ROOT / 'parapv/data/release'
DEFAULT_CORRECTIONS = RELEASE_DATA / 'lemma-corrections.csv'
DEFAULT_EXCLUSIONS = RELEASE_DATA / 'exclusions.csv'
ID_MAP = 'parapv-id-map.csv'
ID_FIELDS = ('pre_exclusion_id', 'post_exclusion_id')
CORRECTION_FIELDS = ('source_id', 'old_lemma', 'new_lemma', 'reason')
EXCLUSION_FIELDS = ('source_id', 'reason')


def original_metrics_path(work):
    manifest = work / 'exports/comparison-report.json'
    if manifest.is_file():
        binding = read_json(manifest)['final_dataset'].get('metrics')
        if binding and 'release_revision' not in binding['configuration']:
            path = work / 'metrics' / binding['run_id']
            if path.is_dir():
                return path
    raise ValueError('original archive metrics are unavailable in the default workspace; '
                     'provide their directory with --reuse-metrics-run')


def read_decisions(path, fields):
    data = Path(path).read_bytes()
    reader = csv.DictReader(io.StringIO(data.decode('utf-8-sig'), newline=''), strict=True)
    if reader.fieldnames != list(fields):
        raise ValueError(f'{path} requires columns {",".join(fields)}')
    decisions = {}
    for row in reader:
        if set(row) != set(fields) or any(value is None or not value.strip() for value in row.values()):
            raise ValueError(f'invalid release decision at {path}:{reader.line_num}')
        row = {key: value.strip() for key, value in row.items()}
        sid = row['source_id']
        if sid in decisions:
            raise ValueError(f'duplicate release decision for {sid}')
        decisions[sid] = row
    return decisions, sha256(data).hexdigest()


def revise(replay, corrections, exclusions):
    correction_rows, correction_hash = read_decisions(corrections, CORRECTION_FIELDS)
    excluded, exclusion_hash = read_decisions(exclusions, EXCLUSION_FIELDS)
    originals = {source['source_id']: source for source in replay.sources}
    if (correction_rows.keys() | excluded.keys()) - originals.keys():
        raise ValueError('release decision refers to a source outside the archived cohort')
    if correction_rows.keys() & excluded.keys():
        raise ValueError('a source cannot be both corrected and excluded')
    changed = {}
    for sid, row in correction_rows.items():
        old = normalize_lemma(row['old_lemma'])
        new = normalize_lemma(row['new_lemma'])
        if (old != normalize_lemma(originals[sid]['target_pv_lemma'])
                or old == new or len(new.split()) < 2):
            raise ValueError(f'stale or invalid lemma correction for {sid}')
        changed[sid] = Replacement(old, new, sid, row['reason'])
    summary, data, metadata = replay.dataset
    sources, rows, details, mapping = [], [], [], []
    for source, row, detail in zip(replay.sources, data, metadata, strict=True):
        sid = source['source_id']
        number = None
        if sid not in excluded:
            number = len(sources) + 1
            if sid in changed:
                source = {**source, 'target_pv_lemma': changed[sid].new_lemma}
            sources.append(source)
            rows.append({**row, 'id': number})
            details.append({**detail, 'id': number})
        mapping.append(dict(zip(ID_FIELDS, (row['id'], number), strict=True)))
    if not sources:
        raise ValueError('release decisions exclude the entire cohort')
    results = {
        mode: tuple([{
            **row, 'target_pv_lemma': changed[row['source_id']].new_lemma,
        } if row['source_id'] in changed else row for row in group if row['source_id'] not in excluded]
                    for group in groups)
        for mode, groups in replay.results.items()
    }
    binding = {
        'lemma_corrections_sha256': correction_hash, 'exclusions_sha256': exclusion_hash,
        'corrected_sources': len(changed), 'excluded_sources': len(excluded),
    }
    updated = replace(replay, sources=sources, results=results, dataset=(
        {**summary, 'selected_sources': len(sources), 'rows': len(sources)}, rows, details))
    return updated, binding, changed, mapping


def revised_metrics(work, corrections, exclusions, baseline, mccarthy, *, run, download_models=False):
    """Publish revision-bound metrics with new IDs and rescored target fields."""
    from tempfile import TemporaryDirectory

    from parapv.dataset.final_archive import replay_final
    from parapv.dataset.mccarthy_frequency import parser_configuration, repair_target_metrics, reparse
    from parapv.dataset.metrics import archive_digest, normalize_targets, publish, validate_publication
    from parapv.dataset.metrics_attachment import load_metrics
    from parapv.dataset.metrics_frequency import frequency_table
    from parapv.dataset.metrics_report import summarize
    from parapv.dataset.metrics_values import meaning_scores
    from parapv.dataset.prepare import load_prepared
    from parapv.pipeline.prompts import MODES
    from parapv.tools.io import digest, lock

    LOG.info('Validating the historical release and baseline metrics')
    with lock(work, shared=True):
        original = replay_final(load_prepared(work))
    replay, revision, changed, mapping = revise(original, corrections, exclusions)
    _, baseline_binding, baseline_report, saved = load_metrics(baseline, original, include_rows=True)
    sources = replay.scoring_rows()
    normalize_targets(sources)
    mccarthy_bytes = Path(mccarthy).read_bytes()
    frequencies, coverage = frequency_table(sources, mccarthy_bytes)
    count = len(sources)
    cohort = {**baseline_report['cohort'], 'full_sources': count, 'selected_sources': count,
              'full_paraphrases': count * len(MODES), 'selected_paraphrases': count * len(MODES)}

    cohort['sources_with_attached_jev_meaning'] = sum(
        all(None not in meaning_scores(row, mode).values() for mode in MODES) for row in sources)
    config = {**baseline_binding['configuration'], 'release_revision': revision,
              'baseline_metrics': {key: baseline_binding[key] for key in ('run_id', 'output_sha256')},
              'input_sha256': {'scoring_inputs': archive_digest(sources),
                               'mccarthy_csv': sha256(mccarthy_bytes).hexdigest()}}
    summary = {'cohort': cohort, 'frequency': coverage, 'configuration': config}
    if not run:
        return {**summary, 'status': 'preview'}

    config['target_reparse'] = parser_configuration(download_models=download_models) if changed else None
    run_id = 'full-' + digest(config)
    root = work / 'metrics'
    directory = root / run_id
    with lock(root):
        if directory.exists():
            return validate_publication(directory, config, run_id)
        selected = [row for row in sources if row['source_id'] in changed]
        LOG.info('Reparsing target metrics for %d corrected sources', len(selected))
        parsed = reparse(selected, config['target_reparse']['use_gpu']) if selected else {}
        old_ids = {row['post_exclusion_id']: row['pre_exclusion_id'] for row in mapping
                   if row['post_exclusion_id'] is not None}
        measured = []
        for source in sources:
            number = source['id']
            rule = changed.get(source['source_id'])
            for mode in MODES:
                row = {**saved[old_ids[number], mode], 'id': number}
                if rule is not None:
                    row, _ = repair_target_metrics(row, source, rule, parsed)
                measured.append(row)
        LOG.info('Rebuilding summaries for %d retained sources', count)
        summary.update(summarize(measured, frequencies), status='complete', run_id=run_id)
        with TemporaryDirectory(prefix='.revision-', dir=root) as stage:
            publish(Path(stage), directory, summary, measured, sources, frequencies)
        LOG.info('Published revised metrics to %s', directory)
    return summary
