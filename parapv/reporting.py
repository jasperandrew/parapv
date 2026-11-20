"""Source-level descriptive summaries, independent of paraphrase acceptance."""
from collections import Counter, defaultdict

CLASSES = ('verb_particle', 'verb_preposition', 'other', 'unclear')


def annotation_summary(sources, log):
    histories = defaultdict(list)
    for event in log:
        histories[event['source_id']].append(event)

    def counts(pool):
        labels, coverage = Counter(), Counter()
        for source in pool:
            history = histories[source['source_id']]
            done = next((e for e in history if e['status'] == 'completed'), None)
            if done:
                labels[done['source_pv_annotation']['class']] += 1
                coverage['completed'] += 1
            elif history and history[-1]['status'] == 'judge_error':
                coverage['failed'] += 1
            else:
                coverage['pending'] += 1
        determinate = sum(labels[k] for k in CLASSES if k != 'unclear')
        completed = coverage['completed']
        return {'total': len(pool), 'classes': {k: labels[k] for k in CLASSES},
                'coverage': {k: coverage[k] for k in ('completed', 'pending', 'failed')},
                'coverage_fraction': completed / len(pool) if pool else None,
                'determinate_count': determinate,
                'pv_fraction_determinate': labels['verb_particle'] / determinate if determinate else None,
                'class_proportions_completed': {k: labels[k] / completed if completed else None for k in CLASSES}}

    return {**counts(sources), 'by_dataset': {
        d: counts([s for s in sources if d in s['datasets']])
        for d in sorted({d for s in sources for d in s['datasets']})}}


def annotation_markdown(report):
    lines = ['# Source-PV annotation', '',
             f'Annotation mode: {report.get("annotation_mode", "full-construction")}.', '',
             'Counts use exact unique sources. Unclear and failed judgments are separate from determinate labels.', '',
             '| Dataset | Total | Completed | Pending | Failed | Particle | Preposition | Other | Unclear | PV / determinate |',
             '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for name, r in [('Overall', report), *report['by_dataset'].items()]:
        c, v = r['classes'], r['coverage']
        ratio = f'{r["pv_fraction_determinate"]:.1%}' if r['pv_fraction_determinate'] is not None else '—'
        lines.append(f'| {name} | {r["total"]} | {v["completed"]} | {v["pending"]} | {v["failed"]} | '
                     f'{c["verb_particle"]} | {c["verb_preposition"]} | {c["other"]} | {c["unclear"]} | {ratio} |')
    return '\n'.join(lines) + '\n'
