"""Export generation-first runs without requiring pair judgments."""
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

from .annotation import ANNOTATION_MODES, DEFAULT_ANNOTATION_MODE, validate_mode
from .batch import (STAGES, completed_by_source, directory, generated_by_source,
                    generation_configuration, judgment_configuration, read_log, repair_configuration)
from .clients import JEV_ENDPOINT
from .costs import cost_report
from .dataset_export import dataset_rows, fact_sheet, write_dataset
from .io import file_hash, lock, read_json, write_bytes, write_json, write_jsonl
from .materialize import annotation_for, optional_stage
from .prepare import load_prepared
from .prompt_layout import compatible_configuration
from .prompts import MODES, edit_diagnostics
from .reporting import annotation_markdown, annotation_summary
from .selection import excluded_sources, generation_cohort
from .workflow import group_events, stage_directory, state


def load_variant(work, mode, sources, selection):
    eligible = sources
    gen_config = generation_configuration(work, mode, selection)
    gen_log = read_log(work, 'generation', mode, gen_config, eligible)
    generations = generated_by_source(gen_log)
    judge_path = directory(work, 'judgment', mode) / 'config.json'
    judgment_log, repair_log = [], []
    judge_config = None
    if judge_path.exists():
        saved = read_json(judge_path)
        judge_config = judgment_configuration(gen_config, model=saved['jev_model'], endpoint=saved['jev_endpoint'])
        judge_config = compatible_configuration(judge_path, judge_config)
        judgment_log = read_log(work, 'judgment', mode, judge_config, eligible, generations=generations)
    elif (judge_path.parent / 'attempts.jsonl').exists():
        raise ValueError('judgment log lacks configuration')
    repair_path = directory(work, 'repair', mode) / 'config.json'
    if repair_path.exists():
        if judge_config is None:
            raise ValueError('repair log lacks judgment configuration')
        repair_config = compatible_configuration(repair_path, repair_configuration(gen_config, judge_config))
        repair_log = read_log(work, 'repair', mode, repair_config, eligible,
                              judgments=completed_by_source(judgment_log))
    elif (repair_path.parent / 'attempts.jsonl').exists():
        raise ValueError('repair log lacks configuration')
    return gen_config, gen_log, judgment_log, repair_log


def variant_rows(sources, mode, generation, judgments, repairs, annotations):
    generated, judged, repair_histories = generated_by_source(generation), completed_by_source(judgments), group_events(repairs)
    generation_histories, judgment_histories = group_events(generation), group_events(judgments)
    references, unresolved = [], []
    for source in sources:
        sid = source['source_id']
        base = {**source, 'prompt_mode': mode, 'source_pv_annotation': annotations[sid]}
        event, decision = generated.get(sid), judged.get(sid)
        repaired, attempt, pending = state(repair_histories[sid])
        if repaired:
            event, decision = repaired, repaired
        if event is None or (decision is not None and not decision['accepted']):
            status = ('generation_error' if generation_histories[sid] else 'generation_pending') if event is None else (
                'repair_exhausted' if attempt > 4 else 'repair_pending' if repair_histories[sid] else 'judgment_rejected')
            unresolved.append({**base, 'resolution_status': status, 'saved_candidate': pending or event,
                               'jev_judgment': decision['jev_judgment'] if decision else None,
                               'last_generation_event': next(iter(reversed(generation_histories[sid])), None),
                               'last_judgment_event': next(iter(reversed(judgment_histories[sid])), None),
                               'last_repair_event': next(iter(reversed(repair_histories[sid])), None)})
            continue
        selected = {'selected_reference_sentence': event['candidate_reference_sentence'],
                    'generation_stage': event['stage'], 'generation_origin': 'generated_reference',
                    'generation_model': event['model'], 'generation_attempt': event['attempt'],
                    'generation_config': {'reasoning_effort': event['reasoning_effort'], 'prompt_style': event['prompt_style']},
                    'generation_response_id': event.get('response_id'), 'generation_usage': event.get('usage'),
                    'judgment_status': 'accepted' if decision else 'error' if judgment_histories[sid] else 'unjudged',
                    'jev_model': decision['jev_model'] if decision else None,
                    'jev_judgment': decision['jev_judgment'] if decision else None,
                    'reference_trace': event, 'judgment_trace': decision}
        confidence = (selected['jev_judgment'] or {}).get('uncalibrated_confidence')
        references.append({**base, **selected, 'uncalibrated_confidence': confidence,
                           'edit_diagnostics': edit_diagnostics(source, selected['selected_reference_sentence']),
                           'review_flag': None if selected['jev_judgment'] is None else
                           isinstance(confidence, (int, float)) and confidence < .70})
    return references, unresolved


def materialize(work, *, prompt_mode='both', annotation_mode=DEFAULT_ANNOTATION_MODE):
    validate_mode(annotation_mode)
    if prompt_mode not in (*MODES, 'both'):
        raise ValueError('invalid prompt mode')
    work = Path(work)
    modes = MODES if prompt_mode == 'both' else (prompt_mode,)
    with ExitStack() as stack:
        stack.enter_context(lock(work, shared=True))
        for mode in MODES:
            for stage in STAGES:
                stack.enter_context(lock(directory(work, stage, mode), shared=True))
        for mode in ANNOTATION_MODES:
            stack.enter_context(lock(stage_directory(work, 'annotation', annotation_mode=mode), shared=True))
        stack.enter_context(lock(work / 'exports'))
        all_sources = load_prepared(work)
        sources, selection = generation_cohort(work, all_sources)
        annotation_runs = {mode: optional_stage(work, 'annotation', {s['source_id'] for s in all_sources}, annotation_mode=mode)
                           for mode in ANNOTATION_MODES}
        annotation_log, annotation_config = annotation_runs[annotation_mode]
        histories = group_events(annotation_log)
        attached = {s['source_id']: annotation_for(s, histories, annotation_config, annotation_mode) for s in all_sources}
        snapshots = {mode: load_variant(work, mode, sources, selection) for mode in MODES}
        results = {mode: variant_rows(sources, mode, *snapshots[mode][1:], attached) for mode in modes}
        # Validate all logs before replacing any output. Old primary/recovery runs are historical only.
        dataset = dataset_rows(sources, results, attached) if prompt_mode == 'both' else None
        root = work / 'exports'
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
        write_jsonl(root / 'generation-excluded.jsonl', excluded_sources(all_sources, sources, selection))
        logs = [log for log, _ in annotation_runs.values()] + [log for snapshot in snapshots.values() for log in snapshot[1:]]
        costs = cost_report(work, all_sources, logs, save=True, generation_sources=sources,
                            endpoint=annotation_config['jev_endpoint'] if annotation_config else JEV_ENDPOINT,
                            annotation_mode=annotation_mode, include_imported=True)
        write_json(root / 'costs.json', costs)
        reports = {}
        for mode in modes:
            references, unresolved = results[mode]
            accepted_rows = [r for r in references if r['judgment_status'] == 'accepted']
            out = root if mode == 'basic' else root / mode
            for name, rows in (('references.jsonl', references), ('accepted.jsonl', accepted_rows), ('unresolved.jsonl', unresolved)):
                write_jsonl(out / name, rows)
            report = {'pipeline': 'generation-first', 'prompt_mode': mode, 'prompt_style': snapshots[mode][0]['prompt_style'],
                      'annotation_mode': annotation_mode, 'generation_selection': selection,
                      'unique_sources': len(sources), 'prepared_unique_sources': len(all_sources),
                      'references': len(references), 'accepted': len(accepted_rows),
                      'unjudged': sum(r['judgment_status'] == 'unjudged' for r in references),
                      'judgment_errors': sum(r['judgment_status'] == 'error' for r in references),
                      'imported_references': sum(r['generation_stage'] == 'imported' for r in references),
                      'repaired_references': sum(r['generation_stage'] == 'repair' for r in references),
                      'remaining_failures': len(unresolved),
                      'unresolved_status_counts': dict(Counter(r['resolution_status'] for r in unresolved)),
                      'source_pv_distribution': distribution,
                      'output_sha256': {name: file_hash(out / name) for name in
                                        ('references.jsonl', 'accepted.jsonl', 'unresolved.jsonl')}}
            write_json(out / 'report.json', report)
            write_bytes(out / 'report.md', (
                f'# ParaPV {mode}: generation first\n\nPrompt style: {report["prompt_style"]}.\n\n'
                f'References: {len(references)}; judged accepted: {len(accepted_rows)}; '
                f'unjudged: {report["unjudged"]}; judgment errors: {report["judgment_errors"]}; unresolved: {len(unresolved)}.\n\n'
                'references.jsonl includes unjudged GPT output; accepted.jsonl contains only judged acceptances. '
                'Jev pair judging and repair are optional. Source annotations are independent.\n').encode())
            reports[mode] = report
        if prompt_mode != 'both':
            return {**reports[prompt_mode], 'costs': costs}
        facts = (fact_sheet(work, sources, all_sources, selection, snapshots, annotation_runs, annotation_mode, reports)
                 if dataset[0]['status'] == 'complete' else None)
        final_dataset = write_dataset(root, *dataset, facts=facts)
        maps = {mode: {r['source_id']: r for r in (*rows[0], *rows[1])} for mode, rows in results.items()}
        comparison = [{**{k: s[k] for k in ('source_id', 'source_sentence', 'target_pv', 'target_pv_lemma', 'datasets', 'record_ids')},
                       'source_pv_annotation': attached[s['source_id']],
                       'references': {mode: {
                           'status': maps[mode][s['source_id']].get('judgment_status', maps[mode][s['source_id']].get('resolution_status')),
                           **{k: maps[mode][s['source_id']].get(k) for k in
                              ('selected_reference_sentence', 'generation_stage', 'generation_model', 'jev_judgment')},
                           'historical_reuse': maps[mode][s['source_id']].get('generation_stage') == 'imported'} for mode in MODES}}
                      for s in sources]
        write_jsonl(root / 'prompt-comparison.jsonl', comparison)
        report = {'pipeline': 'generation-first', 'prompt_mode': 'both', 'variants': reports,
                  'final_dataset': final_dataset,
                  'prompt_styles': {mode: snapshots[mode][0]['prompt_style'] for mode in MODES},
                  'generation_selection': selection, 'costs': costs,
                  'interpretation': 'Unjudged references are explicitly marked. Both modes select current-run outputs; '
                                    'no cross-prompt winner is selected.'}
        write_json(root / 'comparison-report.json', report)
        write_bytes(root / 'comparison-report.md', ('# Generation-first comparison\n\n' + report['interpretation'] + '\n').encode())
        return report
