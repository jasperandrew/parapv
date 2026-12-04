"""Focused full-meaning and core-message Jev pilot on frozen baseline pairs."""
from __future__ import annotations
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import statistics
import time

from parapv.pipeline.clients import make_judge
from parapv.tools.costs import pricing_for
from parapv.tools.io import append, digest, events, lock, read_json, write_bytes, write_json, write_jsonl
from parapv.experiments.jev_batching import load_frozen as load_baseline, rows_for
from parapv.tools.jev import pilot_directory, report_lock, csv_bytes, usage
from parapv.tools.paths import OUTPUT, default_path_help

from parapv.tools.meaning import CORE, FULL, parse_answers, request_for
PROMPT = ('Compare the meaning of the reference sentence with the source sentence. Evaluate semantic content rather than wording, '
          'grammar, fluency, or whether a particular expression was replaced. Ordinary synonyms, grammatical repairs, and changes '
          'of sentence structure can preserve meaning. Consider the whole sentence, including idiomatic expressions in context. '
          'Do not invent missing context or facts to resolve ambiguity. Answer the two questions under their distinct criteria.')
QUESTIONS = {
 FULL: {'type': 'noul', 'instructions': 'Does the reference preserve the full meaning of the source? Allow ordinary paraphrasing, '
        'but require preservation of meaningful details, participants and their roles, relations, negation, quantities, timing, '
        'modality, certainty, and implications. Added or omitted content counts against equivalence when it changes what is conveyed.'},
 CORE: {'type': 'noul', 'instructions': 'Does the reference preserve the source’s main claim or message? Allow minor changes in '
        'nuance, emphasis, specificity, or evidential framing when the central meaning remains the same. Changes to the central '
        'event, participants, relations, polarity, or outcome count against preservation.'}}


def configuration(work, name, baseline):
    directory = pilot_directory(work, baseline)
    c, pairs = load_baseline(directory)
    _, trials = rows_for(c, pairs, events(directory / 'attempts.jsonl'))
    if len(pairs) != 50 or len({p['pair_id'] for p in pairs}) != 50:
        raise ValueError('baseline must contain 50 distinct pairs')
    scores = {}
    for pair in pairs:
        scores[pair['pair_id']] = {}
        for workflow in ('bundled', 'two-stages', 'sequential'):
            selected = sorted((t for t in trials if t['pair_id'] == pair['pair_id'] and t['workflow'] == workflow), key=lambda t:t['repeat'])
            values = [t['meaning_preserved_probability_yes'] for t in selected]
            if len(values) != 3 or any(v is None for v in values):
                raise ValueError('baseline meaning judgments must have three completed repeats')
            scores[pair['pair_id']][workflow] = values
    import random
    order = [{'pair_id':p['pair_id'], 'repeat':r} for p in pairs for r in (1,2,3)]
    random.Random(42).shuffle(order)
    return {'version':1, 'pilot_name':name, 'baseline_pilot':baseline, 'baseline_config_sha256':digest(c),
            'pairs_sha256':digest(pairs), 'baseline_scores':scores, 'prompt':PROMPT, 'questions':QUESTIONS,
            'jev_model':'jev-1.13.0', 'jev_endpoint':c['jev_endpoint'], 'sampling':'provider defaults',
            'seed':42, 'repeats':3, 'order':order, 'pricing':pricing_for(work)}, pairs


def load_frozen(directory):
    config, pairs = read_json(directory/'config.json'), events(directory/'pairs.jsonl')
    if read_json(directory/'manifest.json') != {'config_sha256':digest(config), 'pairs_sha256':digest(pairs)} or config['pairs_sha256'] != digest(pairs):
        raise ValueError('frozen snapshot changed')
    return config, pairs


def request_key(config, pair_id, repeat):
    return 'parapv-meaning-'+digest([config,pair_id,repeat])


def replay(config, items, log):
    lookup = {i['pair_id']: i for i in items}
    histories = {(o['pair_id'], o['repeat']): [] for o in config['order']}
    for event in log:
        identity = event.get('pair_id'), event.get('repeat')
        if identity not in histories or event.get('configuration_sha256') != digest(config):
            raise ValueError('incompatible event binding')
        history = histories[identity]
        request = request_for(config, lookup[identity[0]])
        if (event.get('request') != request or event.get('endpoint') != config['jev_endpoint']
                or event.get('idempotency_key') != request_key(config, *identity)):
            raise ValueError('saved request changed')
        if history and history[-1]['status'] == 'completed':
            raise ValueError('event follows saved success')
        starts = sum(e['status'] == 'started' for e in history)
        if event['status'] == 'started':
            if event.get('attempt') != starts + 1:
                raise ValueError('invalid attempt sequence')
        elif event['status'] in ('completed', 'error'):
            if not history or history[-1]['status'] != 'started' or event.get('attempt') != starts:
                raise ValueError('response lacks matching start')
            duration = event.get('duration_seconds')
            if type(duration) not in (int, float) or not math.isfinite(duration) or duration < 0:
                raise ValueError('invalid monotonic duration')
            raw = event.get('raw_response')
            if (event.get('usage') != (raw.get('usage') if isinstance(raw, dict) else None)
                    or event.get('resolved_model') != (raw.get('model') if isinstance(raw, dict) else None)):
                raise ValueError('saved usage or resolved model changed')
            if event['status'] == 'completed' and event.get('probabilities') != parse_answers(raw, request):
                raise ValueError('saved answer changed')
        else:
            raise ValueError('invalid event status')
        history.append(event)
    return histories


def report(config, items, log, directory=None, inherited=None):
    histories = replay(config, items, log)
    inherited = inherited or {}
    if set(histories) & set(inherited):
        raise ValueError('inherited requests overlap new execution order')
    histories.update(inherited)
    rows=[]
    for item in items:
        pid=item['pair_id']
        row={k:item[k] for k in ('pair_id','source_id','corpus','prompt_mode','source_sentence','reference_sentence')}
        for q in (FULL,CORE):
            ps=[]
            for r in (1,2,3):
                h=histories[pid,r]
                p=h[-1]['probabilities'][q] if h and h[-1]['status']=='completed' else None
                row[f'{q}_{r}']=p
                ps.append(p)
            known=[p for p in ps if p is not None]
            row[q+'_median']=statistics.median(ps) if len(known)==3 else None
            row[q+'_range']=max(known)-min(known) if known else None
            for cutoff in (.5,.7,.8):
                row[f'{q}_consistent_{cutoff}']=len({p>=cutoff for p in ps})==1 if len(known)==3 else None
        for workflow in ('bundled','two-stages','sequential'):
            ps=config['baseline_scores'].get(pid,{}).get(workflow)
            row['baseline_'+workflow]=statistics.median(ps) if ps else None
        if inherited:
            row['result_origin']='retained' if (pid,1) in inherited else 'new'
        rows.append(row)
    metrics={}
    for q in (FULL,CORE):
        metrics[q]={}
        for mode in ('all','basic','pv-span'):
            selected=[r for r in rows if mode=='all' or r['prompt_mode']==mode]
            complete=[r for r in selected if r[q+'_median'] is not None]
            metrics[q][mode]={'complete_items':len(complete),'total_items':len(selected),'cutoffs':{}}
            for cutoff in (.5,.7,.8):
                metrics[q][mode]['cutoffs'][str(cutoff)]={'yes':sum(r[q+'_median']>=cutoff for r in complete),
                    'consistent_items':sum(r[f'{q}_consistent_{cutoff}'] for r in complete),
                    'baseline_comparison':{w:{'compared_items':sum(r['baseline_'+w] is not None for r in complete),
                        'switches':sum((r[q+'_median']>=cutoff)!=(r['baseline_'+w]>=cutoff) for r in complete if r['baseline_'+w] is not None),
                        'mean_score_change':statistics.mean(r[q+'_median']-r['baseline_'+w] for r in complete if r['baseline_'+w] is not None) if any(r['baseline_'+w] is not None for r in complete) else None}
                        for w in ('bundled','two-stages','sequential')}}
    responses=[e for e in log if e['status'] in ('completed','error')]
    measured=[usage(e['usage'],config) for e in responses]
    interrupted=sum(sum(e['status']=='started' for e in h)-sum(e['status'] in ('completed','error') for e in h) for identity,h in histories.items() if identity not in inherited)
    complete=[r for r in rows if r[FULL+'_median'] is not None]
    result={'successful_calls':sum(bool(h) and h[-1]['status']=='completed' for h in histories.values()),'expected_calls':len(items)*3,
            'metrics':metrics,'items':rows,'core_yes_full_no':{str(c):[r['pair_id'] for r in complete if r[CORE+'_median']>=c and r[FULL+'_median']<c] for c in (.5,.7,.8)},
            'reversed_probability_order':[{'pair_id':pid,'repeat':repeat} for (pid,repeat),h in histories.items() if h and h[-1]['status']=='completed' and h[-1]['probabilities'][FULL]>h[-1]['probabilities'][CORE]],
            'accounting':{'attempts':sum(e['status']=='started' for e in log),'errors':dict(Counter(e['error_type'] for e in responses if e['status']=='error')),
                'interrupted':interrupted,'input_tokens_known':sum(t for t,c in measured if t is not None),'known_cost_usd':sum(c for t,c in measured if c is not None),
                'estimated_cost_usd':sum(c for t,c in measured) if all(c is not None for t,c in measured) and not interrupted else None,
                'unpriced_responses':sum(c is None for t,c in measured),'request_seconds':sum(e['duration_seconds'] for e in responses)},
            'note':f'Comparisons are not accuracy estimates. The {len(items)} references share {len({i["source_id"] for i in items})} sources. Returned usage may omit interrupted charges or overcount cached retries; estimates are not invoices.'}
    if directory:
        out=directory/'reports'
        write_json(out/'summary.json',result)
        write_bytes(out/'items.csv',csv_bytes(rows))
        lines=['# Focused meaning preservation pilot','',result['note'],'',f"Successful calls: {result['successful_calls']}/{result['expected_calls']}",'',
               '| Question | Prompt | Completed | Cutoff | Yes | Consistent across repeats |',
               '|---|---|---:|---:|---:|---:|']
        for question, modes in metrics.items():
            for mode, data in modes.items():
                for cutoff, counts in data['cutoffs'].items():
                    lines.append(f"| {question} | {mode} | {data['complete_items']}/{data['total_items']} | ≥ {cutoff} | {counts['yes']} | {counts['consistent_items']} |")
        lines.extend(['', '## Comparison with previous judgments', '',
                      '| Question | Previous workflow | Cutoff | Classification switches | Mean probability change |',
                      '|---|---|---:|---:|---:|'])
        for question in (FULL,CORE):
            for cutoff, counts in metrics[question]['all']['cutoffs'].items():
                for workflow, comparison in counts['baseline_comparison'].items():
                    lines.append(f"| {question} | {workflow} | ≥ {cutoff} | {comparison['switches']} | {comparison['mean_score_change']} |")
        lines.extend(['', '## Core accepted and full meaning rejected', '', json.dumps(result['core_yes_full_no'],indent=2),
                      '', '## Full probability above core probability', '', json.dumps(result['reversed_probability_order'],indent=2),
                      '', '## Usage and errors', '', json.dumps(result['accounting'],indent=2)])
        write_bytes(out/'report.md','\n'.join(lines).encode())
        review=['# Meaning preservation review','','Sorted by median full meaning probability, lowest first. Each score is the median of three repeats. Original sentence text is unchanged.','']
        for r in sorted(rows,key=lambda r:(r[FULL+'_median'] is None,r[FULL+'_median'] or 0)):
            score=lambda q:'pending' if r[q+'_median'] is None else f"{r[q+'_median']:.2f}"
            review.extend([f"## Full {score(FULL)} — core {score(CORE)} — {r['prompt_mode']}",'',r['source_sentence'],'',r['reference_sentence'],''])
        write_bytes(out/'paraphrase-review.md','\n'.join(review).encode())
    return result


def execute_pilot(work=OUTPUT, *, name='meaning-v1', baseline='batching-v1', run=False, report_only=False, judge_factory=make_judge, clock=time.monotonic):
    if run and report_only:
        raise ValueError('choose one action')
    directory=pilot_directory(work,name)
    if name==baseline:
        raise ValueError('new pilot must differ from baseline')
    if report_only:
        with report_lock(directory):
            config,items=load_frozen(directory)
            return report(config,items,events(directory/'attempts.jsonl'),directory)
    config,items=configuration(work,name,baseline)
    if (directory/'manifest.json').exists() and load_frozen(directory)!=(config,items):
        raise ValueError('incompatible frozen settings or baseline')
    if not run:
        return {'preview':True,'network_calls':0,'expected_calls':len(items)*3,'pairs':len(items),'configuration':config,'sample_request':request_for(config,items[0])}
    with lock(directory):
        if (directory/'manifest.json').exists():
            if load_frozen(directory)!=(config,items):
                raise ValueError('snapshot changed')
        else:
            if (directory/'attempts.jsonl').exists():
                raise ValueError('log lacks snapshot')
            write_json(directory/'config.json',config)
            write_jsonl(directory/'pairs.jsonl',items)
            write_json(directory/'manifest.json',{'config_sha256':digest(config),'pairs_sha256':digest(items)})
        path = directory / 'attempts.jsonl'
        log = events(path, recover=True)
        histories = replay(config, items, log)
        if any(isinstance(e.get('raw_response'), dict) and e['raw_response'].get('model') != config['jev_model'] for e in log):
            raise ValueError('saved model drift; inspect reports and use a new pilot name')
        lookup, client = {i['pair_id']: i for i in items}, None

        def save(event, history):
            append(path, event)
            log.append(event)
            history.append(event)

        for order in config['order']:
            iid, repeat = order['pair_id'], order['repeat']
            history = histories[iid, repeat]
            if history and history[-1]['status'] == 'completed':
                continue
            if client is None:
                client = judge_factory(config)
                if client.model != config['jev_model'] or client.endpoint != config['jev_endpoint']:
                    raise ValueError('client differs from pinned model or endpoint')
            request = request_for(config, lookup[iid])
            common = {**order, 'configuration_sha256': digest(config), 'request': request,
                      'endpoint': config['jev_endpoint'], 'idempotency_key': request_key(config, iid, repeat)}
            for _ in range(3):
                attempt = 1 + sum(e['status'] == 'started' for e in history)
                save({**common, 'attempt': attempt, 'status': 'started', 'created_unix': time.time()}, history)
                raw, error, probability = None, None, None
                started = clock()
                try:
                    raw = client.request(request['state'], request['questions'], common['idempotency_key'])
                except (Exception, KeyboardInterrupt, SystemExit) as exc:
                    error = exc
                duration = clock() - started
                if error is None:
                    try:
                        probability = parse_answers(raw, request)
                    except Exception as exc:
                        error = exc
                result = {**common, 'attempt': attempt, 'duration_seconds': duration, 'raw_response': raw,
                          'resolved_model': raw.get('model') if isinstance(raw, dict) else None,
                          'usage': raw.get('usage') if isinstance(raw, dict) else None}
                if error is None:
                    save({**result, 'status': 'completed', 'probabilities': probability}, history)
                    break
                drift = isinstance(raw, dict) and raw.get('model') != config['jev_model']
                save({**result, 'status': 'error', 'error': str(error), 'error_type': type(error).__name__}, history)
                if drift or isinstance(error, (KeyboardInterrupt, SystemExit)):
                    report(config, items, log, directory)
                    raise error
        return report(config, items, log, directory)


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog='python -m parapv.experiments.meaning', description=__doc__,
        epilog='The default previews the pairs and request design. Runs are saved under WORK_DIR/jev-pilots/NAME. '
               'Repeat the same settings to resume.',
    )
    parser.add_argument('--work-dir', type=Path, default=OUTPUT,
                        help=f'Workspace containing the saved Jev batching pilot {default_path_help(OUTPUT)}')
    parser.add_argument('--pilot-name', default='meaning-v1', metavar='NAME',
                        help='Name of the meaning pilot. Use a name distinct from the baseline (default: %(default)s).')
    parser.add_argument('--baseline-pilot', default='batching-v1', metavar='NAME',
                        help='Completed batching pilot with 50 pairs and three repeats per workflow '
                             '(default: %(default)s).')
    action = parser.add_mutually_exclusive_group()
    action.add_argument('--run', action='store_true',
                        help='Make paid Jev calls for pending full-meaning and core-message judgments. '
                             'Requires JEV_API_KEY.')
    action.add_argument('--report-only', action='store_true',
                        help='Rebuild reports from the saved pilot without making API calls.')
    args = parser.parse_args(argv)
    result = execute_pilot(args.work_dir, name=args.pilot_name, baseline=args.baseline_pilot,
                           run=args.run, report_only=args.report_only)
    print(json.dumps(result, ensure_ascii=False, indent=2))

if __name__=='__main__':
    main()
