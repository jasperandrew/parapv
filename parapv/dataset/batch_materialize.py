"""Export generation-first runs without requiring pair judgments."""
from collections import Counter
from contextlib import ExitStack, nullcontext
from pathlib import Path

from parapv.pipeline.annotation import ANNOTATION_MODES, DEFAULT_ANNOTATION_MODE, validate_mode
from parapv.pipeline.batch import (STAGES, directory, generated_by_source, generation_configuration, read_log)
from parapv.pipeline.clients import JEV_ENDPOINT
from parapv.tools.costs import cost_report
from parapv.dataset.dataset_export import dataset_rows, dataset_statistics, fact_sheet, write_dataset
from parapv.tools.jev import csv_bytes
from parapv.tools.io import file_hash, lock, read_json, write_bytes, write_json, write_jsonl
from parapv.dataset.materialize import annotation_for, optional_stage
from parapv.dataset.prepare import load_prepared
from parapv.pipeline.prompts import MODES, edit_diagnostics
from parapv.tools.reporting import annotation_markdown, annotation_summary
from parapv.pipeline.selection import excluded_sources, generation_cohort
from parapv.pipeline.workflow import group_events, stage_directory


def load_variant(work, mode, sources, selection):
    gen_config = generation_configuration(work, mode, selection)
    gen_log = read_log(work, 'generation', mode, gen_config, sources)
    return gen_config, gen_log

def variant_rows(sources, mode, generation, annotations):
    generated = generated_by_source(generation)
    histories = group_events(generation)
    references, unresolved = [], []
    for source in sources:
        sid = source['source_id']
        base = {**source, 'prompt_mode': mode, 'source_pv_annotation': annotations[sid]}
        event = generated.get(sid)
        if event is None:
            history = histories[sid]
            status = 'generation_error' if history else 'generation_pending'
            unresolved.append({**base, 'resolution_status': status,
                               **({'last_generation_event': history[-1]} if history else {})})
            continue
        selected = {'selected_reference_sentence': event['candidate_reference_sentence'],
                    'generation_stage': event['stage'], 'generation_origin': 'generated_reference',
                    'generation_model': event['model'], 'generation_attempt': event['attempt'],
                    'generation_config': {'reasoning_effort': event['reasoning_effort'], 'prompt_style': event['prompt_style']},
                    'generation_response_id': event.get('response_id'), 'generation_usage': event.get('usage'),
                    'reference_trace': event}
        references.append({**base, **selected,
                           'edit_diagnostics': edit_diagnostics(source, selected['selected_reference_sentence'])})
    return references, unresolved


def attach_meaning(work, name, sources, dataset, *, archived=None):
    from parapv.dataset import jev_meaning
    from parapv.tools.io import events
    from parapv.tools.jev import corpus, report_lock

    summary, rows, metadata = dataset
    if summary['status'] != 'complete':
        raise ValueError('meaning judgments require a complete paired export')
    directory = archived if archived is not None else jev_meaning.run_directory(work, name)
    with (nullcontext() if archived is not None else report_lock(directory)):
        config, pairs, config_hash = jev_meaning.load_snapshot(directory / 'snapshot.json')
        completed, _, drift = jev_meaning.replay(
            config, pairs, config_hash, events(directory / 'attempts.jsonl'))
    if drift or len(completed) != len(pairs):
        raise ValueError('meaning run is incomplete or has model drift')
    sources_by_id = sorted(sources, key=lambda source: source['source_id'])
    expected = [
        {'id': row['id'], 'source_id': source['source_id'], 'corpus': corpus(source),
         'prompt_mode': mode, 'source_sentence': row['source'],
         'reference_sentence': row[jev_meaning.REFERENCES[mode]]}
        for row, source in zip(rows, sources_by_id) for mode in MODES
    ]
    if pairs != expected:
        raise ValueError('meaning run pairs do not match the selected export')
    for index, row in enumerate(metadata):
        row['jev_annotation']['meaning_retainment'] = {
            'basic_probabilities': completed[2 * index],
            'pv_probabilities': completed[2 * index + 1],
        }
    return {'configuration_sha256': config_hash, **{
        key: config[key] for key in ('run_name', 'jev_model', 'jev_endpoint', 'sampling', 'prompt', 'questions')
    }}


def build_dataset(all_sources, sources, snapshots, annotation_run, annotation_mode, modes):
    annotation_log, annotation_config = annotation_run
    histories = group_events(annotation_log)
    attached = {s['source_id']: annotation_for(s, histories, annotation_config, annotation_mode) for s in all_sources}
    results = {mode: variant_rows(sources, mode, snapshots[mode][1], attached) for mode in modes}
    dataset = dataset_rows(sources, results, attached) if modes == MODES else None
    return attached, results, dataset


def materialize(work, *, meaning_run=None, prompt_mode='both', annotation_mode=DEFAULT_ANNOTATION_MODE,
                from_final=False, metrics_run=None, lemma_corrections=None, exclusions=None):
    validate_mode(annotation_mode)
    if prompt_mode not in (*MODES, 'both'):
        raise ValueError('invalid prompt mode')
    if meaning_run is not None and prompt_mode != 'both':
        raise ValueError('--meaning-run requires --prompt-mode both')
    if from_final and (prompt_mode != 'both' or annotation_mode != DEFAULT_ANNOTATION_MODE or meaning_run):
        raise ValueError('--from-final requires both modes and uses the committed annotation and meaning runs')
    if from_final != (metrics_run is not None):
        raise ValueError('--from-final and --metrics-run must be supplied together')
    if ((lemma_corrections is None) != (exclusions is None)
            or (lemma_corrections is not None and not from_final)):
        raise ValueError('--lemma-corrections and --exclusions must be supplied together with --from-final')
    work = Path(work)
    modes = MODES if prompt_mode == 'both' else (prompt_mode,)
    with ExitStack() as stack:
        stack.enter_context(lock(work, shared=True))
        root = work / 'exports'
        if not from_final:
            for mode in MODES:
                for stage in STAGES:
                    stack.enter_context(lock(directory(work, stage, mode), shared=True))
            for mode in ANNOTATION_MODES:
                stack.enter_context(lock(stage_directory(work, 'annotation', annotation_mode=mode), shared=True))
            stack.enter_context(lock(root))
        all_sources = load_prepared(work)
        meaning = metrics = stats = revision = None
        historical_sources = None
        if from_final:
            from parapv.dataset.final_archive import replay_final
            from parapv.dataset.metrics_attachment import load_metrics, release_stats

            replay = replay_final(all_sources)
            historical_sources = replay.sources
            if lemma_corrections is not None:
                from parapv.dataset.release_revision import ID_MAP, revise

                replay, revision, _, mapping = revise(replay, lemma_corrections, exclusions)
            sources, meaning = replay.sources, replay.meaning
            selection, annotation_runs, snapshots = replay.selection, replay.annotation_runs, replay.snapshots
            excluded, attached, results = replay.excluded, replay.annotations, replay.results
            dataset, metrics, metrics_report = load_metrics(metrics_run, replay, revision=revision)
            statistics = dataset_statistics(sources, all_sources)
            stats = release_stats(statistics, metrics_report, sources)
            stack.enter_context(lock(root))
        else:
            sources, selection = generation_cohort(work, all_sources)
            annotation_runs = {mode: optional_stage(work, 'annotation', {s['source_id'] for s in all_sources},
                                                    annotation_mode=mode) for mode in ANNOTATION_MODES}
            snapshots = {mode: load_variant(work, mode, sources, selection) for mode in MODES}
            excluded = excluded_sources(all_sources, sources, selection)
            attached, results, dataset = build_dataset(
                all_sources, sources, snapshots, annotation_runs[annotation_mode], annotation_mode, modes)
            if meaning_run is not None:
                meaning = attach_meaning(work, meaning_run, sources, dataset)
        annotation_log, annotation_config = annotation_runs[annotation_mode]
        annotation_rows = [{**{k: s[k] for k in ('source_id', 'source_sentence', 'target_pv', 'target_pv_lemma', 'datasets', 'record_ids')},
                            'source_pv_annotation': attached[s['source_id']]} for s in all_sources]
        distribution = {**annotation_summary(all_sources, annotation_log), 'annotation_mode': annotation_mode}
        write_jsonl(root / 'source-annotations.jsonl', annotation_rows)
        write_json(root / 'annotation-distribution.json', distribution)
        write_bytes(root / 'annotation-distribution.md', annotation_markdown(distribution).encode())
        annotation_out = root / 'annotations' / annotation_mode
        write_jsonl(annotation_out / 'source-annotations.jsonl', annotation_rows)
        write_json(annotation_out / 'distribution.json', distribution)
        write_bytes(annotation_out / 'distribution.md', annotation_markdown(distribution).encode())
        write_jsonl(root / 'generation-excluded.jsonl', excluded)
        logs = [log for log, _ in annotation_runs.values()] + [log for snapshot in snapshots.values() for log in snapshot[1:]]
        costs = cost_report(work, all_sources, logs, save=True, generation_sources=historical_sources if historical_sources is not None else sources,
                            endpoint=annotation_config['jev_endpoint'] if annotation_config else JEV_ENDPOINT,
                            annotation_mode=annotation_mode)
        write_json(root / 'costs.json', costs)
        reports = {}
        for mode in modes:
            references, unresolved = results[mode]
            out = root if mode == 'basic' else root / mode
            for name, rows in (('references.jsonl', references), ('unresolved.jsonl', unresolved)):
                write_jsonl(out / name, rows)
            report = {'pipeline': 'generation-first', 'prompt_mode': mode, 'prompt_style': snapshots[mode][0]['prompt_style'],
                      'annotation_mode': annotation_mode, 'generation_selection': selection,
                      'unique_sources': len(sources), 'prepared_unique_sources': len(all_sources),
                      'references': len(references),
                      'remaining_failures': len(unresolved),
                      'unresolved_status_counts': dict(Counter(r['resolution_status'] for r in unresolved)),
                      'source_pv_distribution': distribution,
                      'output_sha256': {name: file_hash(out / name) for name in
                                        ('references.jsonl', 'unresolved.jsonl')}}
            write_json(out / 'report.json', report)
            write_bytes(out / 'report.md', (
                f'# ParaPV {mode}: generation first\n\nPrompt style: {report["prompt_style"]}.\n\n'
                f'References: {len(references)}. Unresolved: {len(unresolved)}.\n').encode())
            reports[mode] = report
        if prompt_mode != 'both':
            return {**reports[prompt_mode], 'costs': costs}
        facts = None
        if dataset[0]['status'] == 'complete':
            if stats is None:
                statistics = dataset_statistics(sources, all_sources)
            facts = fact_sheet(work, sources, statistics, selection, snapshots, annotation_runs,
                               annotation_mode, reports, meaning=meaning, metrics=metrics, revised=revision is not None)
        final_dataset = write_dataset(root, *dataset, facts=facts, metrics=metrics, stats=stats)
        if revision is not None:
            map_directory = final_dataset['dataset_directory']
            id_map = root / map_directory / ID_MAP
            write_bytes(id_map, csv_bytes(mapping))
            final_dataset['release_revision'] = {
                **revision, 'id_map_directory': map_directory, 'id_map_sha256': file_hash(id_map),
            }
        maps = {mode: {r['source_id']: r for r in (*rows[0], *rows[1])} for mode, rows in results.items()}
        comparison = [{**{k: s[k] for k in ('source_id', 'source_sentence', 'target_pv', 'target_pv_lemma', 'datasets', 'record_ids')},
                       'source_pv_annotation': attached[s['source_id']],
                       'references': {mode: {
                           'status': maps[mode][s['source_id']].get('resolution_status', 'generated'),
                           **{k: maps[mode][s['source_id']].get(k) for k in
                              ('selected_reference_sentence', 'generation_stage', 'generation_model')}} for mode in MODES}}
                      for s in sources]
        write_jsonl(root / 'prompt-comparison.jsonl', comparison)
        report = {'pipeline': 'generation-first', 'prompt_mode': 'both', 'variants': reports,
                  'final_dataset': final_dataset,
                  'prompt_comparison_sha256': file_hash(root / 'prompt-comparison.jsonl'),
                  'prompt_styles': {mode: snapshots[mode][0]['prompt_style'] for mode in MODES},
                  'generation_selection': selection, 'costs': costs,
                  'interpretation': 'Both modes select current-run outputs; '
                                    'no cross-prompt winner is selected.'}
        write_json(root / 'comparison-report.json', report)
        write_bytes(root / 'comparison-report.md', ('# Generation-first comparison\n\n' + report['interpretation'] + '\n').encode())
        return report
