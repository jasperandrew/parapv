"""Offline, one-row-per-source exports, independent references, and comparisons."""
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

from .annotation import ANNOTATION_MODES, DEFAULT_ANNOTATION_MODE, validate_mode
from .clients import JEV_MODEL, JEV_ENDPOINT
from .costs import cost_report
from .io import digest, file_hash, lock, read_json, write_bytes, write_json, write_jsonl
from .prepare import load_prepared
from .prompt_layout import compatible_configuration
from .prompts import MODES, edit_diagnostics
from .reporting import annotation_markdown, annotation_summary
from .selection import excluded_sources, generation_cohort
from .workflow import (configuration, group_events, log_hash, primary_results, read_stage,
                       recovery_queue, stage_directory, state, verify_frozen_primary)


def optional_stage(work, stage, ids, queue=None, *, prompt_mode='basic',
                   annotation_mode=DEFAULT_ANNOTATION_MODE):
    directory = stage_directory(work, stage, prompt_mode, annotation_mode=annotation_mode)
    path = directory / 'config.json'
    if not path.exists():
        if (directory / 'attempts.jsonl').exists():
            raise ValueError(f'{stage} log lacks configuration')
        return [], None
    saved = read_json(path)
    if stage == 'annotation':
        # Read historical judgments under their own saved specification. Execution
        # still requires the current configuration; exports never rebind old runs.
        if (saved.get('annotation_mode') != annotation_mode
                or saved.get('sources_sha256') != file_hash(Path(work) / 'prepared/sources.jsonl')
                or saved.get('prepared_manifest_sha256') != file_hash(Path(work) / 'prepared/manifest.json')
                or digest(saved.get('rubric')) != saved.get('rubric_sha256')
                or digest(saved.get('questions')) != saved.get('questions_sha256')):
            raise ValueError('saved annotation specification or prepared-source binding is inconsistent')
        config = saved
    else:
        config = configuration(work, stage, jev_model=saved['jev_model'], jev_endpoint=saved['jev_endpoint'],
                               prompt_mode=prompt_mode, annotation_mode=annotation_mode,
                               prompt_style=saved.get('prompt_style', 'normal'))
    if stage == 'recovery':
        if queue is None:
            raise ValueError('recovery log lacks frozen queue')
        config['queue_sha256'] = digest(queue)
        config = compatible_configuration(path, config)
    return read_stage(work, stage, config, ids, prompt_mode=prompt_mode), config


def annotation_for(source, histories, config, annotation_mode=DEFAULT_ANNOTATION_MODE):
    history = histories[source['source_id']]
    result, _, _ = state(history, annotation=True)
    if result:
        return {**result['source_pv_annotation'], 'status': 'completed', 'annotation_mode': annotation_mode,
                'model': result['jev_model'], 'rubric_sha256': result['rubric_sha256'],
                'request_payload': result['request_payload'],
                **({'target_mapping': result['target_mapping']} if 'target_mapping' in result else {}),
                'request_metadata': {k: result[k] for k in
                                     ('configuration_sha256', 'judge_idempotency_key', 'request_payload_sha256',
                                      'created_unix', 'jev_endpoint')}}
    return {'status': 'failed' if history else 'missing', 'annotation_mode': annotation_mode,
            'class': None, 'is_true_pv': None,
            'confidence': None, 'selected_option_probability': None, 'probabilities': None,
            'model': config['jev_model'] if config else None,
            'rubric_sha256': config['rubric_sha256'] if config else None,
            'last_error': history[-1].get('error') if history else None}


def reference_fields(source, event, stage):
    if stage == 'imported':
        ref = source['imported_reference']
        row = ref['original_final_row']
        return {'selected_reference_sentence': ref['reference_sentence'],
                'generation_stage': 'imported', 'generation_origin': ref['origin'],
                'generation_model': ref['model'], 'generation_attempt': ref['attempt'],
                'generation_config': ref['generation_config'],
                'generation_response_id': row.get('generation_response_id'),
                'generation_usage': row.get('generation_usage'),
                'jev_model': row.get('jev_model', JEV_MODEL), 'jev_judgment': ref['jev_judgment'],
                'reference_trace': ref}
    return {'selected_reference_sentence': event['candidate_reference_sentence'],
            'generation_stage': stage, 'generation_origin': 'generated_reference',
            'generation_model': event['model'], 'generation_attempt': event['attempt'],
                'generation_config': {'reasoning_effort': event['reasoning_effort'],
                                      'prompt_style': event.get('prompt_style', 'normal')},
            'generation_response_id': event.get('response_id'), 'generation_usage': event.get('usage'),
            'jev_model': event['jev_model'], 'jev_judgment': event['jev_judgment'], 'reference_trace': event}


def variant_rows(sources, primary, recovery, queue, annotations, mode):
    ph, rh = group_events(primary), group_events(recovery)
    final, unresolved = [], []
    for source in sources:
        sid = source['source_id']
        first, pa, pp = state(ph[sid])
        second, ra, rp = state(rh[sid])
        stage = ('imported' if mode == 'basic' and source['imported_reference'] else
                 'primary' if first else 'recovery' if second else None)
        base = {**source, 'prompt_mode': mode, 'source_pv_annotation': annotations[sid]}
        if stage:
            selected = reference_fields(source, first if stage == 'primary' else second, stage)
            confidence = selected['jev_judgment'].get('uncalibrated_confidence')
            final.append({**base, **selected, 'uncalibrated_confidence': confidence,
                          'edit_diagnostics': edit_diagnostics(source, selected['selected_reference_sentence']),
                          'review_flag': isinstance(confidence, (int, float)) and confidence < .70})
        else:
            status = 'primary_pending' if pa <= 4 else (
                'primary_exhausted' if queue is None else 'recovery_pending' if ra <= 4 else 'recovery_exhausted')
            unresolved.append({**base, 'resolution_status': status, 'primary_completed_attempts': pa - 1,
                               'recovery_completed_attempts': ra - 1, 'saved_candidate': rp or pp,
                               'last_primary_event': next(iter(reversed(ph[sid])), None),
                               'last_recovery_event': next(iter(reversed(rh[sid])), None)})
    return final, unresolved


def variant_report(work, sources, final, unresolved, annotation_rows, distribution, mode, out):
    counts = Counter(row['generation_stage'] for row in final)
    annotation_counts = Counter(r['source_pv_annotation']['status'] for r in annotation_rows)
    by_dataset = {}
    for dataset in sorted({d for s in sources for d in s['datasets']}):
        pool = [s for s in sources if dataset in s['datasets']]
        accepted_rows = [r for r in final if dataset in r['datasets']]
        by_dataset[dataset] = {
            'original_records': sum(c['dataset'] == dataset for s in pool for c in s['contributions']),
            'unique_sources': len(pool), 'accepted': len(accepted_rows),
            'imported_references': sum(r['generation_stage'] == 'imported' for r in accepted_rows),
            'terra_acceptances': sum(r['generation_stage'] == 'primary' for r in accepted_rows),
            'sol_recoveries': sum(r['generation_stage'] == 'recovery' for r in accepted_rows),
            'remaining_failures': len(pool) - len(accepted_rows),
            'annotation_coverage': dict(Counter(r['source_pv_annotation']['status'] for r in annotation_rows
                                                if dataset in r['datasets'])),
            'source_pv_distribution': distribution['by_dataset'][dataset],
        }
    import_audit = read_json(work / 'prepared/audit.json')
    records = sum(len(s['contributions']) for s in sources)
    diag = Counter('unverifiable' if r['edit_diagnostics']['pv_only_edit_verified'] is None else
                   'pv_only_edit' if r['edit_diagnostics']['pv_only_edit_verified'] else 'not_pv_only_edit' for r in final)
    return {'prompt_mode': mode, 'original_records': records,
            'input_records_before_exclusions': records + len(import_audit['excluded_records']),
            'excluded_records': len(import_audit['excluded_records']), 'unique_sources': len(sources),
            'accepted': len(final), 'remaining_failures': len(unresolved),
            'imported_references': counts['imported'], 'terra_acceptances': counts['primary'],
            'sol_recoveries': counts['recovery'], 'annotation_coverage': dict(annotation_counts),
            'annotation_classes': {k: v for k, v in distribution['classes'].items() if v},
            'source_pv_distribution': distribution, 'edit_diagnostics': dict(diag),
            'unresolved_status_counts': dict(Counter(r['resolution_status'] for r in unresolved)),
            'generation_model_counts': dict(Counter(r['generation_model'] for r in final)),
            'generation_origin_counts': dict(Counter(r['generation_origin'] for r in final)),
            'by_dataset': by_dataset, 'prepared_manifest_sha256': file_hash(work / 'prepared/manifest.json'),
            'attempt_logs_sha256': {s: log_hash(work, s, mode, annotation_mode=distribution['annotation_mode'])
                                    for s in ('primary', 'recovery', 'annotation')},
            'source_annotation_table': str(work / 'exports/source-annotations.jsonl'),
            'output_sha256': {**{name: file_hash(out / name) for name in ('accepted.jsonl', 'unresolved.jsonl')},
                              'source-annotations.jsonl': file_hash(work / 'exports/source-annotations.jsonl')}}


def report_markdown(report):
    selection = report.get('generation_selection')
    if selection:
        policy = selection['policy']
        cutoff = 'any confidence' if policy['min_confidence'] is None else f'confidence >= {policy["min_confidence"]}'
        selection_text = (f'{"PV-only" if policy["pv_only"] else "All annotation classes"}, {cutoff}; '
                          f'{selection["retained_sources"]} retained, {selection["excluded_sources"]} excluded.')
    else:
        selection_text = 'Full prepared source pool.'
    lines = [f'# ParaPV {report["prompt_mode"]} materialization', '',
             f'Annotation mode: {report["annotation_mode"]}.',
             f'Generation prompt style: {report.get("prompt_style", "normal")}.',
             f'Original retained records: {report["original_records"]}; exact unique sources: {report["unique_sources"]}.',
             f'Accepted: {report["accepted"]} (imported {report["imported_references"]}, '
             f'Terra {report["terra_acceptances"]}, Sol {report["sol_recoveries"]}).',
             f'Remaining failures or pending sources: {report["remaining_failures"]}.',
             f'Source annotation coverage: {report["annotation_coverage"]}.',
             f'PV-only edit diagnostics: {report["edit_diagnostics"]}.', '',
             '| Dataset | Records | Sources | Imported | Terra | Sol | Remaining |',
             '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for d, r in report['by_dataset'].items():
        lines.append(f'| {d} | {r["original_records"]} | {r["unique_sources"]} | {r["imported_references"]} | '
                     f'{r["terra_acceptances"]} | {r["sol_recoveries"]} | {r["remaining_failures"]} |')
    lines += ['', 'Released subsets and splits are provenance; no project split is created.',
              f'Generation source selection: {selection_text}',
              'Paraphrase acceptance and review flags use the existing meaning/usability judgments.',
              'See annotation-distribution.md and costs.json in the shared exports directory.', '']
    return '\n'.join(lines)


def comparison_rows(sources, results, annotations):
    maps = {mode: {r['source_id']: r for r in (*pair[0], *pair[1])} for mode, pair in results.items()}
    for source in sources:
        sid = source['source_id']
        row = {k: source[k] for k in ('source_id', 'source_sentence', 'target_pv', 'target_pv_lemma', 'datasets', 'record_ids')}
        row['source_pv_annotation'] = annotations[sid]
        row['references'] = {}
        for mode in MODES:
            r = maps[mode][sid]
            if 'selected_reference_sentence' in r:
                fields = ('selected_reference_sentence', 'generation_stage', 'generation_origin', 'generation_model',
                          'generation_attempt', 'jev_judgment', 'edit_diagnostics', 'review_flag')
                row['references'][mode] = {**{k: r[k] for k in fields}, 'status': 'accepted',
                                           'historical_reuse': r['generation_stage'] == 'imported'}
            else:
                row['references'][mode] = {'status': r['resolution_status'], 'selected_reference_sentence': None,
                                           'historical_reuse': False}
        yield row


def materialize(work, *, prompt_mode='basic', annotation_mode=DEFAULT_ANNOTATION_MODE):
    validate_mode(annotation_mode)
    if prompt_mode not in (*MODES, 'both'):
        raise ValueError('prompt mode must be basic, pv-span, or both')
    modes = MODES if prompt_mode == 'both' else (prompt_mode,)
    work = Path(work)
    with ExitStack() as stack:
        stack.enter_context(lock(work, shared=True))
        # Costs aggregate all variants, so protect both even when exporting one.
        for mode in MODES:
            for stage in ('primary', 'recovery'):
                stack.enter_context(lock(stage_directory(work, stage, mode), shared=True))
        for mode in ANNOTATION_MODES:
            stack.enter_context(lock(stage_directory(work, 'annotation', annotation_mode=mode), shared=True))
        stack.enter_context(lock(work / 'exports'))
        sources = load_prepared(work)
        generation_sources, selection = generation_cohort(work, sources)
        annotation_runs = {mode: optional_stage(work, 'annotation', {s['source_id'] for s in sources},
                                               annotation_mode=mode) for mode in ANNOTATION_MODES}
        annotations, annotation_config = annotation_runs[annotation_mode]
        annotation_history = group_events(annotations)
        attached = {s['source_id']: annotation_for(s, annotation_history, annotation_config, annotation_mode)
                    for s in sources}
        annotation_rows = [{**{k: s[k] for k in ('source_id', 'source_sentence', 'target_pv', 'target_pv_lemma',
                                                'datasets', 'record_ids')}, 'source_pv_annotation': attached[s['source_id']]}
                           for s in sources]
        root = work / 'exports'
        distribution = {**annotation_summary(sources, annotations), 'annotation_mode': annotation_mode}
        reports, results, logs = {}, {}, [log for log, _ in annotation_runs.values()]
        prompt_styles = {}
        # Validate every selected and cost-contributing log before replacing any export.
        for mode in MODES:
            verify_frozen_primary(work, mode)
            primary_config, primary, _ = primary_results(work, sources, prompt_mode=mode)
            prompt_styles[mode] = primary_config['prompt_style']
            queue = (recovery_queue(work, sources, prompt_mode=mode)
                     if (stage_directory(work, 'recovery', mode) / 'queue.json').exists() else None)
            recovery, _ = optional_stage(work, 'recovery', set(queue['source_ids']) if queue else set(), queue,
                                         prompt_mode=mode)
            logs.extend([primary, recovery])
            if mode in modes:
                results[mode] = variant_rows(generation_sources, primary, recovery, queue, attached, mode)
        write_jsonl(root / 'source-annotations.jsonl', annotation_rows)
        write_json(root / 'annotation-distribution.json', distribution)
        write_bytes(root / 'annotation-distribution.md', annotation_markdown(distribution).encode())
        annotation_out = root / 'annotations' / annotation_mode
        write_jsonl(annotation_out / 'source-annotations.jsonl', annotation_rows)
        write_json(annotation_out / 'distribution.json', distribution)
        write_bytes(annotation_out / 'distribution.md', annotation_markdown(distribution).encode())
        write_jsonl(root / 'generation-excluded.jsonl', excluded_sources(sources, generation_sources, selection))
        generation_ids = {s['source_id'] for s in generation_sources}
        generation_annotations = [r for r in annotation_rows if r['source_id'] in generation_ids]
        generation_distribution = {**annotation_summary(generation_sources, annotations), 'annotation_mode': annotation_mode}
        for mode in modes:
            final, unresolved = results[mode]
            out = root if mode == 'basic' else root / mode
            write_jsonl(out / 'accepted.jsonl', final)
            write_jsonl(out / 'unresolved.jsonl', unresolved)
            report = variant_report(work, generation_sources, final, unresolved, generation_annotations,
                                    generation_distribution, mode, out)
            report['annotation_mode'] = annotation_mode
            report['prompt_style'] = prompt_styles[mode]
            report['prepared_unique_sources'] = len(sources)
            report['generation_selection'] = selection
            write_json(out / 'report.json', report)
            write_bytes(out / 'report.md', report_markdown(report).encode())
            reports[mode] = report
        endpoint = annotation_config['jev_endpoint'] if annotation_config else JEV_ENDPOINT
        costs = cost_report(work, sources, logs, endpoint=endpoint, save=True, annotation_mode=annotation_mode,
                            generation_sources=generation_sources)
        write_json(root / 'costs.json', costs)
        if prompt_mode != 'both':
            return {**reports[prompt_mode], 'costs': costs}
        comparison = list(comparison_rows(generation_sources, results, attached))
        write_jsonl(root / 'prompt-comparison.jsonl', comparison)
        paired = Counter(('both_accepted' if all(v['status'] == 'accepted' for v in r['references'].values()) else
                          'basic_only' if r['references']['basic']['status'] == 'accepted' else
                          'pv_span_only' if r['references']['pv-span']['status'] == 'accepted' else 'neither_accepted')
                         for r in comparison)
        report = {'prompt_mode': 'both', 'annotation_mode': annotation_mode,
                  'prompt_styles': prompt_styles,
                  'unique_sources': len(generation_sources), 'prepared_unique_sources': len(sources),
                  'generation_selection': selection, 'variants': reports,
                  'paired_status_counts': dict(paired), 'costs': costs,
                  'comparison_sha256': file_hash(root / 'prompt-comparison.jsonl'),
                  'interpretation': 'Historical basic references are marked; this is not a fresh controlled comparison. '
                                    'No cross-prompt winner is selected.'}
        write_json(root / 'comparison-report.json', report)
        write_bytes(root / 'comparison-report.md', ('# Prompt comparison\n\n' +
                    f'Annotation mode: {annotation_mode}.\n\n' +
                    f'Generation sources: {len(generation_sources)} of {len(sources)} prepared. '
                    f'Paired statuses: {dict(paired)}.\n\n' + report['interpretation'] + '\n').encode())
        return report
