"""Expand the meaning pilot using saved paraphrases, retaining historical responses."""
from __future__ import annotations
import argparse
from collections import Counter
from pathlib import Path
import json
import random
import time

from parapv.experiments import meaning as pilot
from parapv.pipeline.batch import directory as generation_directory, generated_by_source, read_log
from parapv.pipeline.clients import make_judge
from parapv.tools.io import append, digest, events, file_hash, lock, read_json, write_bytes, write_json, write_jsonl
from parapv.tools.jev import corpus, pilot_directory, report_lock
from parapv.dataset.prepare import DATASETS, load_prepared
from parapv.tools.paths import OUTPUT, default_path_help
from parapv.pipeline.selection import generation_cohort


def validate_parent(bundle):
    c, items, log = bundle['config'], bundle['pairs'], bundle['attempts']
    histories = pilot.replay(c, items, log)
    if len(items) != 50 or len(histories) != 150 or any(not h or h[-1]['status']!='completed' for h in histories.values()):
        raise ValueError('expansion requires the completed 50-pair meaning pilot')
    if c['prompt']!=pilot.PROMPT or c['questions']!=pilot.QUESTIONS:
        raise ValueError('expansion must use the original focused prompt')
    return histories


def select_additions(work, parent_items, count, excluded=()):
    if count <= 0 or count % 10:
        raise ValueError('new pair count must be a positive multiple of ten')
    paths=[Path(work)/'prepared'/n for n in ('manifest.json','sources.jsonl')]
    for mode in ('basic','pv-span'):
        paths.extend(generation_directory(work,'generation',mode)/n for n in ('config.json','attempts.jsonl'))
    hashes={str(p.relative_to(work)):file_hash(p) for p in paths}
    sources, selection=generation_cohort(work,load_prepared(work))
    generations={}
    for mode in ('basic','pv-span'):
        saved=read_json(generation_directory(work,'generation',mode)/'config.json')
        if (saved['sources_sha256']!=hashes['prepared/sources.jsonl']
                or saved['prepared_manifest_sha256']!=hashes['prepared/manifest.json']
                or saved['generation_selection']!=selection):
            raise ValueError('saved generations do not match the prepared cohort')
        generations[mode]=generated_by_source(read_log(work,'generation',mode,saved,sources))
    prior={i['source_id'] for i in parent_items}
    chosen=[]
    for dataset in DATASETS:
        pool=sorted((s for s in sources if corpus(s)==dataset and s['source_id'] not in prior
                     and s['source_sentence'] not in excluded and all(s['source_id'] in generations[m] for m in generations)),
                    key=lambda s:digest([42,dataset,s['source_id']]))
        if len(pool)<count//10:
            raise ValueError('insufficient saved paired generations for '+dataset)
        chosen.extend(pool[:count//10])
    pairs=[]
    for source in chosen:
        for mode in ('basic','pv-span'):
            generation=generations[mode][source['source_id']]
            pair={k:source[k] for k in ('source_id','source_sentence','target_pv','target_pv_lemma','datasets')}
            pair.update(pair_id=digest([source['source_id'],mode]),corpus=corpus(source),prompt_mode=mode,
                        reference_sentence=generation['candidate_reference_sentence'],generation_event_sha256=digest(generation))
            pairs.append(pair)
    if any(file_hash(Path(work)/name)!=sha for name,sha in hashes.items()):
        raise ValueError('production inputs changed during selection')
    return pairs,hashes


def configuration(work, name, parent, pair_count):
    parent_dir=pilot_directory(work,parent)
    c, retained=pilot.load_frozen(parent_dir)
    bundle={'config':c,'pairs':retained,'attempts':events(parent_dir/'attempts.jsonl')}
    validate_parent(bundle)
    additions,hashes=select_additions(Path(work),retained,pair_count-len(retained))
    pairs=retained+additions
    if len({p['pair_id'] for p in pairs})!=pair_count:
        raise ValueError('duplicate pair IDs')
    order=[{'pair_id':p['pair_id'],'repeat':r} for p in additions for r in (1,2,3)]
    random.Random(42).shuffle(order)
    config={**c,'version':2,'pilot_name':name,'parent_pilot':parent,'inherited_sha256':digest(bundle),
            'input_sha256':hashes,'pairs_sha256':digest(pairs),'order':order,'pair_count':pair_count,
            'retained_pairs':len(retained),'new_pairs':len(additions)}
    return config,pairs,bundle


def load_frozen(directory):
    c,items=pilot.load_frozen(directory)
    bundle=read_json(directory/'inherited.json')
    if digest(bundle)!=c['inherited_sha256']:
        raise ValueError('inherited snapshot changed')
    inherited=validate_parent(bundle)
    if items[:len(bundle['pairs'])]!=bundle['pairs']:
        raise ValueError('retained pairs changed')
    for key in ('prompt','questions','jev_model','jev_endpoint','sampling','seed','repeats'):
        if c[key]!=bundle['config'][key]:
            raise ValueError('expanded settings differ from parent')
    expected={(p['pair_id'],r) for p in items[len(bundle['pairs']):] for r in (1,2,3)}
    if {(o['pair_id'],o['repeat']) for o in c['order']}!=expected or len(c['order'])!=len(expected):
        raise ValueError('expanded request order changed')
    return c,items,bundle,inherited


def report(c,items,log,directory,bundle,inherited):
    result=pilot.report(c,items,log,inherited=inherited)
    old=pilot.report(bundle['config'],bundle['pairs'],bundle['attempts'])
    result['retained_calls']=old['successful_calls']
    result['new_successful_calls']=result['successful_calls']-old['successful_calls']
    result['expected_new_calls']=len(c['order'])
    result['retained_accounting']=old['accounting']
    result['accounting_scope']='New attempts only; retained accounting is reported separately.'
    result['groups']={}
    for label,subset in [('retained',[r for r in result['items'] if r['result_origin']=='retained']),
                         ('new',[r for r in result['items'] if r['result_origin']=='new'])]+[
                             (d,[r for r in result['items'] if r['corpus']==d]) for d in DATASETS]:
        result['groups'][label]={'items':len(subset),'complete_items':sum(r[pilot.FULL+'_median'] is not None for r in subset),
            **{q:{str(t):sum(r[q+'_median'] is not None and r[q+'_median']>=t for r in subset) for t in (.5,.7,.8)} for q in (pilot.FULL,pilot.CORE)}}
    if directory:
        # The common writer keeps the same local review format; final summary includes incremental accounting.
        pilot.report(c,items,log,directory,inherited=inherited)
        write_json(directory/'reports/summary.json',result)
        path=directory/'reports/report.md'
        lines=['','## Expansion accounting','',f"Retained calls: {result['retained_calls']}; new successes: {result['new_successful_calls']}/{result['expected_new_calls']}.",
               '',result['accounting_scope'],'','## Results by corpus and retained or new items','',
               '| Group | Items complete | Full ≥0.7 | Full ≥0.8 | Core ≥0.7 | Core ≥0.8 |','|---|---:|---:|---:|---:|---:|']
        for label,g in result['groups'].items():
            lines.append(f"| {label} | {g['complete_items']}/{g['items']} | {g[pilot.FULL]['0.7']} | {g[pilot.FULL]['0.8']} | {g[pilot.CORE]['0.7']} | {g[pilot.CORE]['0.8']} |")
        write_bytes(path,(path.read_text()+'\n'+'\n'.join(lines)).encode())
    return result


def execute(work=OUTPUT, *, name='meaning-v2-250', parent='meaning-v1', pair_count=250,
            run=False, report_only=False, judge_factory=make_judge, clock=time.monotonic):
    directory=pilot_directory(work,name)
    if run and report_only or name==parent:
        raise ValueError('invalid action or pilot name')
    if report_only:
        with report_lock(directory):
            c,items,bundle,inherited=load_frozen(directory)
            return report(c,items,events(directory/'attempts.jsonl'),directory,bundle,inherited)
    if (directory/'manifest.json').exists():
        c,items,bundle,inherited=load_frozen(directory)
        if (c['parent_pilot'],c['pair_count'])!=(parent,pair_count):
            raise ValueError('incompatible expansion options')
    else:
        c,items,bundle=configuration(work,name,parent,pair_count)
        inherited=validate_parent(bundle)
    if not run:
        return {'preview':True,'network_calls':0,'pair_count':len(items),'retained_pairs':50,'new_pairs':len(items)-50,
                'new_calls':len(c['order']),'corpus_counts':dict(Counter(p['corpus'] for p in items)),
                'sample_request':pilot.request_for(c,items[-1])}
    with lock(directory):
        if (directory/'manifest.json').exists():
            if load_frozen(directory)[:3]!=(c,items,bundle):
                raise ValueError('snapshot changed before execution')
        else:
            if (directory/'attempts.jsonl').exists():
                raise ValueError('log lacks frozen snapshot')
            write_json(directory/'config.json',c)
            write_jsonl(directory/'pairs.jsonl',items)
            write_json(directory/'inherited.json',bundle)
            write_json(directory/'manifest.json',{'config_sha256':digest(c),'pairs_sha256':digest(items)})
        path=directory/'attempts.jsonl'
        log=events(path,recover=True)
        histories=pilot.replay(c,items,log)
        if any(isinstance(e.get('raw_response'),dict) and e['raw_response'].get('model')!=c['jev_model'] for e in log):
            raise ValueError('saved model drift')
        lookup={p['pair_id']:p for p in items}
        client=None
        for order in c['order']:
            pid,repeat=order['pair_id'],order['repeat']
            history=histories[pid,repeat]
            if history and history[-1]['status']=='completed':
                continue
            if client is None:
                client=judge_factory(c)
                if client.model!=c['jev_model'] or client.endpoint!=c['jev_endpoint']:
                    raise ValueError('client differs from frozen settings')
            request=pilot.request_for(c,lookup[pid])
            common={**order,'configuration_sha256':digest(c),'request':request,'endpoint':c['jev_endpoint'],
                    'idempotency_key':pilot.request_key(c,pid,repeat)}
            def save(e):
                append(path,e);log.append(e);history.append(e)
            for _ in range(3):
                attempt=1+sum(e['status']=='started' for e in history)
                save({**common,'status':'started','attempt':attempt,'created_unix':time.time()})
                raw,error,probabilities=None,None,None
                start=clock()
                try:
                    raw=client.request(request['state'],request['questions'],common['idempotency_key'])
                except (Exception,KeyboardInterrupt,SystemExit) as exc:
                    error=exc
                duration=clock()-start
                if error is None:
                    try: probabilities=pilot.parse_answers(raw,request)
                    except Exception as exc: error=exc
                result={**common,'attempt':attempt,'duration_seconds':duration,'raw_response':raw,
                        'resolved_model':raw.get('model') if isinstance(raw,dict) else None,
                        'usage':raw.get('usage') if isinstance(raw,dict) else None}
                if error is None:
                    save({**result,'status':'completed','probabilities':probabilities})
                    break
                save({**result,'status':'error','error':str(error),'error_type':type(error).__name__})
                if isinstance(error,(KeyboardInterrupt,SystemExit)) or isinstance(raw,dict) and raw.get('model')!=c['jev_model']:
                    report(c,items,log,directory,bundle,inherited)
                    raise error
            if history[-1]['status']!='completed':
                break  # Preserve progress and stop after three failed technical attempts.
        return report(c,items,log,directory,bundle,inherited)


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog='python -m parapv.experiments.meaning_expansion', description=__doc__,
        epilog='The default previews inherited and new pairs and the pending request count. Results go under '
               'WORK_DIR/jev-pilots/NAME. Repeat the same settings to resume.',
    )
    parser.add_argument('--work-dir', type=Path, default=OUTPUT,
                        help='Workspace containing the completed meaning pilot and both saved generation modes '
                             f'{default_path_help(OUTPUT)}')
    parser.add_argument('--pilot-name', default='meaning-v2-250', metavar='NAME',
                        help='Name of the expanded pilot. Use a name distinct from the parent (default: %(default)s).')
    parser.add_argument('--parent-pilot', default='meaning-v1', metavar='NAME',
                        help='Completed 50-pair meaning pilot whose scores are retained (default: %(default)s).')
    parser.add_argument('--pair-count', type=int, default=250, metavar='N',
                        help='Total pairs including the 50 retained pairs. Supply a multiple of 10 greater than 50 '
                             '(default: %(default)s).')
    action = parser.add_mutually_exclusive_group()
    action.add_argument('--run', action='store_true',
                        help='Make paid Jev calls for pending judgments on new pairs. Requires JEV_API_KEY.')
    action.add_argument('--report-only', action='store_true',
                        help='Rebuild reports from saved and inherited judgments without making API calls.')
    args = parser.parse_args(argv)
    result = execute(args.work_dir, name=args.pilot_name, parent=args.parent_pilot, pair_count=args.pair_count,
                     run=args.run, report_only=args.report_only)
    print(json.dumps(result, ensure_ascii=False, indent=2))

if __name__=='__main__':main()
