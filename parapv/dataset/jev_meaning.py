"""Score both paraphrases in the complete ParaPV export with Jev."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path
import sys
import time

from parapv.tools import meaning
from parapv.pipeline.clients import JEV_ENDPOINT, make_judge
from parapv.tools.costs import pricing_for
from parapv.dataset.dataset_export import CSV_FIELDS, DATASET_FILES
from parapv.tools.io import append, digest, events, file_hash, lock, read_json, write_bytes, write_json
from parapv.tools.jev import corpus, csv_bytes, report_lock, usage, validate_run_name
from parapv.dataset.prepare import DATASETS, ROOT
from parapv.pipeline.prompts import MODES

PROMPTS = ROOT / 'parapv/prompts/judgment'
MODEL = 'jev-1.13.0'
DEFAULT_NAME = 'meaning-full-v1'
CUTOFFS = (.5, .7, .8)
QUESTIONS = (meaning.FULL, meaning.CORE)
REFERENCES = {'basic': 'basic_rephrase', 'pv-span': 'pv_rephrase'}


def run_directory(work, name):
    validate_run_name(name)
    return Path(work) / 'meaning-runs' / name


def load_prompts(directory):
    prompt_path = directory / 'meaning.txt'
    questions_path = directory / 'meaning.questions.json'
    prompt_bytes, questions_bytes = prompt_path.read_bytes(), questions_path.read_bytes()
    prompt = prompt_bytes.decode('utf-8').removesuffix('\n')
    questions = json.loads(questions_bytes, object_pairs_hook=unique_object)
    if not prompt.strip() or not isinstance(questions, dict) or set(questions) != set(QUESTIONS):
        raise ValueError('meaning prompt must be nonblank and questions must use the two meaning IDs')
    for name, question in questions.items():
        if (not isinstance(question, dict) or set(question) != {'type', 'instructions'}
                or question['type'] != 'noul' or not isinstance(question['instructions'], str)
                or not question['instructions'].strip()):
            raise ValueError(f'invalid meaning question: {name}')
    hashes = {prompt_path.name: file_hash(prompt_path), questions_path.name: file_hash(questions_path)}
    if (prompt_path.read_bytes(), questions_path.read_bytes()) != (prompt_bytes, questions_bytes):
        raise ValueError('meaning prompt files changed during validation')
    return prompt, questions, hashes


def unique_object(items):
    result = dict(items)
    if len(result) != len(items):
        raise ValueError('duplicate JSON key in meaning questions')
    return result


def load_export(work):
    root = work / 'exports'
    names = (*DATASET_FILES, 'comparison-report.json', 'prompt-comparison.jsonl')
    hashes = {name: file_hash(root / name) for name in names}
    release = read_json(root / 'comparison-report.json')['final_dataset']
    count = release.get('rows')
    if (release.get('status') != 'complete' or type(count) is not int or count <= 0
            or release.get('selected_sources') != count
            or release.get('missing_references') != dict.fromkeys(MODES, 0)
            or release.get('missing_annotations') != 0
            or release.get('output_sha256') != {name: hashes[name] for name in DATASET_FILES}):
        raise ValueError('ParaPV export is incomplete or differs from its recorded hashes')

    comparison = {}
    source_ids = set()
    for row in events(root / 'prompt-comparison.jsonl'):
        source, sid = row['source_sentence'], row['source_id']
        datasets = row['datasets']
        if (not isinstance(source, str) or not source.strip() or source in comparison
                or not isinstance(sid, str) or not sid.strip() or sid in source_ids
                or not isinstance(datasets, list) or not datasets
                or any(d not in DATASETS for d in datasets)
                or set(row['references']) != set(MODES)):
            raise ValueError('invalid or duplicate comparison row')
        comparison[source] = row
        source_ids.add(sid)
    if len(comparison) != count:
        raise ValueError('comparison row count differs from the complete ParaPV export')

    pairs = []
    with (root / 'parapv.csv').open(encoding='utf-8', newline='') as handle:
        reader = csv.DictReader(handle, strict=True)
        if reader.fieldnames != list(CSV_FIELDS):
            raise ValueError('unexpected ParaPV CSV header')
        for number, row in enumerate(reader, 1):
            if (set(row) != set(CSV_FIELDS) or row['id'] != str(number)
                    or any(not value or not value.strip() for value in row.values())):
                raise ValueError(f'malformed ParaPV CSV row {number}')
            aligned = comparison.pop(row['source'], None)
            if aligned is None or aligned['target_pv'] != row['target_pv']:
                raise ValueError(f'ParaPV source or target mismatch at row {number}')
            for mode in MODES:
                reference = row[REFERENCES[mode]]
                if aligned['references'][mode]['selected_reference_sentence'] != reference:
                    raise ValueError(f'ParaPV {mode} reference mismatch at row {number}')
                pairs.append({'id': number, 'source_id': aligned['source_id'], 'corpus': corpus(aligned),
                              'prompt_mode': mode, 'source_sentence': row['source'],
                              'reference_sentence': reference})
    metadata = events(root / 'parapv-metadata.jsonl')
    if (comparison or len(pairs) != count * len(MODES) or len(metadata) != count
            or any(type(row.get('id')) is not int or row['id'] != i for i, row in enumerate(metadata, 1))):
        raise ValueError('ParaPV export has incomplete or misaligned rows')
    if any(file_hash(root / name) != sha for name, sha in hashes.items()):
        raise ValueError('ParaPV inputs changed during validation')
    return pairs, hashes


def configuration(work, name, prompt_dir):
    prompt, questions, prompt_hashes = load_prompts(prompt_dir)
    pairs, input_hashes = load_export(work)
    config = {'version': 1, 'run_name': name, 'jev_model': MODEL, 'jev_endpoint': JEV_ENDPOINT,
              'sampling': 'provider defaults', 'prompt': prompt, 'questions': questions,
              'prompt_sha256': prompt_hashes, 'input_sha256': input_hashes,
              'pairs_sha256': digest(pairs), 'pricing': pricing_for(work)}
    return config, pairs, digest(config)


def load_snapshot(path):
    saved = read_json(path)
    config, pairs = saved['configuration'], saved['pairs']
    config_hash = digest(config)
    if config_hash != saved['configuration_sha256'] or digest(pairs) != config['pairs_sha256']:
        raise ValueError('frozen full meaning snapshot changed')
    return config, pairs, config_hash


def binding(config_hash, index):
    return {'index': index, 'configuration_sha256': config_hash,
            'idempotency_key': 'parapv-meaning-full-' + digest([config_hash, index])}


def model_drift(raw, config):
    return isinstance(raw, dict) and isinstance(raw.get('model'), str) and raw['model'] != config['jev_model']


def replay(config, pairs, config_hash, log):
    """Validate the append-only log and recover the completed prefix."""
    completed = []
    attempt = 0
    previous = None
    drift = False
    for event in log:
        index = len(completed)
        if drift or index == len(pairs) or any(event.get(k) != v for k, v in binding(config_hash, index).items()):
            raise ValueError('invalid full meaning log binding or order')
        status = event['status']
        if status == 'started':
            attempt += 1
            if event['attempt'] != attempt:
                raise ValueError('invalid full meaning attempt sequence')
        elif status in ('completed', 'error'):
            if previous != 'started' or event['attempt'] != attempt:
                raise ValueError('full meaning response lacks a matching request')
            duration = event['duration_seconds']
            if not math.isfinite(duration) or duration < 0:
                raise ValueError('invalid request duration')
            raw = event['raw_response']
            drift = model_drift(raw, config)
            if status == 'completed':
                if event['probabilities'] != meaning.parse_answers(raw, meaning.request_for(config, pairs[index])):
                    raise ValueError('saved full meaning probabilities changed')
                completed.append(event['probabilities'])
                attempt = 0
        else:
            raise ValueError('invalid full meaning log status')
        previous = status
    return completed, attempt, drift


def summarize(config, indices, completed, attempts):
    counts = {str(t): {'full_yes': 0, 'core_yes': 0, 'core_yes_full_no': 0,
                       'full_yes_core_no': 0} for t in CUTOFFS}
    accounting = Counter(dict.fromkeys(('attempts', 'interrupted', 'input_tokens', 'output_tokens',
                                        'unpriced_responses', 'known_cost_usd', 'request_seconds'), 0))
    errors = Counter()
    for index in indices:
        if index < len(completed):
            for cutoff in CUTOFFS:
                full = completed[index][meaning.FULL] >= cutoff
                core = completed[index][meaning.CORE] >= cutoff
                c = counts[str(cutoff)]
                c['full_yes'] += full
                c['core_yes'] += core
                c['core_yes_full_no'] += core and not full
                c['full_yes_core_no'] += full and not core
        for event in attempts.get(index, ()):
            if event['status'] == 'started':
                accounting['attempts'] += 1
                accounting['interrupted'] += 1
                continue
            accounting['interrupted'] -= 1
            accounting['request_seconds'] += event['duration_seconds']
            if event['status'] == 'error':
                errors[event['error_type']] += 1
            raw = event['raw_response']
            raw_usage = raw.get('usage') if isinstance(raw, dict) else None
            tokens, cost = usage(raw_usage, config)
            accounting['input_tokens'] += tokens or 0
            output = raw_usage.get('output_tokens') if isinstance(raw_usage, dict) else None
            if type(output) is int and output >= 0:
                accounting['output_tokens'] += output
            accounting['known_cost_usd'] += cost or 0
            accounting['unpriced_responses'] += cost is None
    successful = sum(i < len(completed) for i in indices)
    return {'total_pairs': len(indices), 'successful_calls': successful,
            'pending_pairs': len(indices) - successful, 'cutoffs': counts,
            'usage': {**accounting, 'errors': dict(errors)}}


def report(directory, config, pairs, config_hash, completed, log):
    attempts = {}
    for event in log:
        attempts.setdefault(event['index'], []).append(event)
    groups = {('all', 'all'): list(range(len(pairs)))}
    rows = []
    for index, pair in enumerate(pairs):
        mode, dataset = pair['prompt_mode'], pair['corpus']
        for key in (('all', mode), (dataset, 'all'), (dataset, mode)):
            groups.setdefault(key, []).append(index)
        if mode == MODES[0]:
            rows.append({key: pair[key] for key in ('id', 'source_id', 'corpus')})
        score = completed[index] if index < len(completed) else {}
        rows[-1][f'{mode}_status'] = 'completed' if score else 'pending'
        for question in QUESTIONS:
            rows[-1][f'{mode}_{question}_probability'] = score.get(question)

    breakdown = {}
    for (dataset, mode), indices in groups.items():
        breakdown.setdefault(dataset, {})[mode] = summarize(config, indices, completed, attempts)
    overall = breakdown['all']['all']
    result = {'run_name': config['run_name'], 'configuration_sha256': config_hash,
              'dataset_rows': len(rows), **overall, 'breakdown': breakdown}
    lines = ['# ParaPV meaning preservation', '',
             f"Scored pairs: {overall['successful_calls']}/{len(pairs)} ({overall['pending_pairs']} pending).",
             '', '| Corpus | Mode | Completed | Cutoff | Full yes | Core yes | Core only | Full only |',
             '|---|---|---:|---:|---:|---:|---:|---:|']
    for dataset, modes in breakdown.items():
        for mode, metrics in modes.items():
            coverage = f"{metrics['successful_calls']}/{metrics['total_pairs']}"
            for cutoff, counts in metrics['cutoffs'].items():
                values = ' | '.join(map(str, counts.values()))
                lines.append(f'| {dataset} | {mode} | {coverage} | {cutoff} | {values} |')
    lines += ['', '## Usage', '', 'Tokens and cost reflect available response usage. Cached retries may '
              'overcount usage, and interrupted requests may omit charges.', '',
              '| Corpus | Mode | Attempts | Interrupted | Input tokens | Output tokens | Known USD | Unpriced responses | Request seconds |',
              '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for dataset, modes in breakdown.items():
        for mode, metrics in modes.items():
            u = metrics['usage']
            lines.append(f"| {dataset} | {mode} | {u['attempts']} | {u['interrupted']} | {u['input_tokens']} | "
                         f"{u['output_tokens']} | {u['known_cost_usd']:.4f} | {u['unpriced_responses']} | "
                         f"{u['request_seconds']:.1f} |")
    out = directory / 'reports'
    write_bytes(out / 'scores.csv', csv_bytes(rows))
    write_json(out / 'summary.json', result)
    write_bytes(out / 'report.md', ('\n'.join(lines) + '\n').encode())
    return result


def score_pending(config, pairs, config_hash, completed, attempt, log, path, judge_factory):
    if len(completed) == len(pairs):
        return
    client = judge_factory(config)
    if (client.model, client.endpoint) != (config['jev_model'], config['jev_endpoint']):
        raise ValueError('client differs from frozen model or endpoint')

    def save(event):
        append(path, event)
        log.append(event)

    for index in range(len(completed), len(pairs)):
        request = meaning.request_for(config, pairs[index])
        common = binding(config_hash, index)
        for number in range(attempt + 1, attempt + 4):
            current = {**common, 'attempt': number}
            save({**current, 'status': 'started', 'created_unix': time.time()})
            start = time.monotonic()
            raw = None
            try:
                raw = client.request(request['state'], request['questions'], common['idempotency_key'])
                probabilities = meaning.parse_answers(raw, request)
            except Exception as exc:
                save({**current, 'status': 'error', 'raw_response': raw, 'error_type': type(exc).__name__,
                      'error': str(exc), 'duration_seconds': time.monotonic() - start})
                if model_drift(raw, config):
                    raise ValueError('Jev resolved model drift') from exc
            else:
                save({**current, 'status': 'completed', 'raw_response': raw, 'probabilities': probabilities,
                      'duration_seconds': time.monotonic() - start})
                completed.append(probabilities)
                if len(completed) % 100 == 0:
                    print(f'Scored {len(completed)}/{len(pairs)} pairs', file=sys.stderr, flush=True)
                break
        else:
            raise RuntimeError(f'Jev request {index + 1} failed three attempts: {log[-1]["error"]}')
        attempt = 0


def execute(work=ROOT / 'parapv/output', *, name=DEFAULT_NAME, run=False, report_only=False,
            judge_factory=make_judge, prompt_dir=PROMPTS):
    if run and report_only:
        raise ValueError('choose one action')
    work = Path(work)
    directory = run_directory(work, name)
    snapshot = directory / 'snapshot.json'
    path = directory / 'attempts.jsonl'
    if not run and not report_only:
        config, pairs, config_hash = (load_snapshot(snapshot) if snapshot.exists()
                                      else configuration(work, name, prompt_dir))
        completed, _, drift = replay(config, pairs, config_hash, events(path))
        return {'preview': True, 'network_calls': 0, 'expected_calls': len(pairs),
                'successful_calls': len(completed), 'pending_pairs': len(pairs) - len(completed),
                'model_drift': drift, 'configuration': config,
                'sample_request': meaning.request_for(config, pairs[0])}

    with (report_lock(directory) if report_only else lock(directory)):
        if snapshot.exists() or report_only:
            config, pairs, config_hash = load_snapshot(snapshot)
        else:
            if path.exists() or (directory / 'manifest.json').exists():
                raise ValueError('run name already belongs to another run or lacks its snapshot')
            config, pairs, config_hash = configuration(work, name, prompt_dir)
            write_json(snapshot, {'configuration': config, 'configuration_sha256': config_hash, 'pairs': pairs})
        log = events(path, recover=run)
        completed, attempt, drift = replay(config, pairs, config_hash, log)
        if run:
            try:
                if drift:
                    raise ValueError('saved model drift; use a new run name')
                score_pending(config, pairs, config_hash, completed, attempt, log, path, judge_factory)
            finally:
                result = report(directory, config, pairs, config_hash, completed, log)
            return result
        return report(directory, config, pairs, config_hash, completed, log)


def main(argv=None):
    parser = argparse.ArgumentParser(prog='python -m parapv.dataset.jev_meaning', description=__doc__)
    parser.add_argument('--work-dir', type=Path, default=ROOT / 'parapv/output')
    parser.add_argument('--run-name', default=DEFAULT_NAME)
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument('--run', action='store_true')
    actions.add_argument('--report-only', action='store_true')
    args = parser.parse_args(argv)
    result = execute(args.work_dir, name=args.run_name, run=args.run, report_only=args.report_only)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
