"""Generate standalone LemmInflect predictions for the completed ParaPV release."""

import argparse
from collections import Counter
import csv
from hashlib import sha256
from importlib.metadata import version
import io
import json
import logging
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

from parapv.dataset.mccarthy_frequency import DEFAULT_REPLACEMENTS, apply_replacements, load_replacements
from parapv.tools.paths import default_path_help
from parapv.dataset.metrics import DEFAULT_WORK, normalize_targets, release_inputs
from parapv.dataset.metrics_frequency import normalize_lemma
from parapv.sources.pv_parsing import build_stanza_pipeline, extract_sentence_vpc_spans, parser_fingerprint
from parapv.tools.io import digest, file_hash, lock, read_json, write_bytes, write_json

LOG = logging.getLogger(__name__)

FIELDS = (
    'id', 'source_id', 'datasets', 'source_sentence', 'target_pv', 'saved_lemma',
    'raw_prediction', 'conservative_candidate', 'reviewed_correction', 'reviewed_reason',
    'alignment', 'candidate_status', 'head_span', 'particle_span', 'head_pos', 'dictionary_lemmas',
)
REPORTS = ('lemmas.csv', 'review.csv', 'report.md')


def predict(source, doc, repair, get_lemma, is_base_form):
    sentence = source['source_sentence']
    surface = normalize_lemma(source['target_pv'])
    matches = [span for span in extract_sentence_vpc_spans(doc, sentence)
               if normalize_lemma(span['surface']) == surface]
    row = dict.fromkeys(FIELDS)
    row.update({key: source[key] for key in FIELDS[:5]})
    row.update(datasets=','.join(source['datasets']), saved_lemma=source['target_pv_lemma'],
               reviewed_correction=repair.new_lemma if repair else None,
               reviewed_reason=repair.reason if repair else None)
    if len(matches) != 1:
        row['alignment'] = 'repeated_match' if matches else 'missing_match'
    elif matches[0]['span_mapping_error']:
        row['alignment'] = 'unusable_offsets'
    else:
        target, = matches
        words = [word for segment in doc.sentences for word in segment.words]
        head = words[target['head_token_index']]
        particle = words[target['particle_token_index']].text
        raw = get_lemma(head.text, upos='VERB')
        base = is_base_form(head.xpos or '')
        dictionary = tuple(dict.fromkeys(normalize_lemma(value) for value in
                           get_lemma(head.text, upos='VERB', lemmatize_oov=False)))
        row.update(alignment='aligned', head_pos=head.xpos,
                   head_span=json.dumps(target['head_span']), particle_span=json.dumps(target['particle_span']),
                   dictionary_lemmas=json.dumps(dictionary, ensure_ascii=False))
        if base or raw:
            row['raw_prediction'] = normalize_lemma(f'{head.text if base else raw[0]} {particle}')
        if head.xpos not in {'VB', 'VBD', 'VBG', 'VBN', 'VBP', 'VBZ'}:
            row['candidate_status'] = 'unusable_pos'
        elif not dictionary or (base and normalize_lemma(head.text) not in dictionary):
            row['candidate_status'] = 'unsupported_lemma'
        elif not base and len(dictionary) > 1:
            row['candidate_status'] = 'ambiguous_lemma'
        else:
            lemma = normalize_lemma(head.text) if base else dictionary[0]
            row.update(conservative_candidate=normalize_lemma(f'{lemma} {particle}'),
                       candidate_status='available')
    if row['candidate_status'] is None:
        row['candidate_status'] = row['alignment']
    return row


def requires_review(row):
    candidate = row['conservative_candidate']
    reviewed = row['reviewed_correction']
    raw = row['raw_prediction']
    return (candidate is None or candidate != row['saved_lemma'] or raw != row['saved_lemma']
            or (reviewed is not None and (candidate != reviewed or raw != reviewed)))


def counts(rows):
    result = Counter()
    for row in rows:
        raw, candidate, saved, reviewed = (row[key] for key in
            ('raw_prediction', 'conservative_candidate', 'saved_lemma', 'reviewed_correction'))
        result.update({
            'sources': 1,
            'raw_available': raw is not None,
            'raw_changes': raw is not None and raw != saved,
            'candidates': candidate is not None,
            'candidate_changes': candidate is not None and candidate != saved,
            'reviewed_repairs': reviewed is not None,
            'raw_agreement': reviewed is not None and raw == reviewed,
            'candidate_agreement': reviewed is not None and candidate == reviewed,
            'review_rows': requires_review(row),
        })
    return {**result, 'alignment': dict(Counter(row['alignment'] for row in rows)),
            'candidate_status': dict(Counter(row['candidate_status'] for row in rows))}


def render(summary):
    lines = ['# ParaPV lemmatization', '',
             'A change is a prediction that differs from the saved lemma. Agreement uses the reviewed '
             'repair cases as its denominator, including abstentions. Corpus counts include each '
             'source in every corpus it belongs to.', '',
             '| Cohort | Sources | Raw predictions | Raw changes | Conservative candidates | Candidate changes | Reviewed repairs | Raw agreement | Candidate agreement | Review rows |',
             '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    keys = ('sources', 'raw_available', 'raw_changes', 'candidates', 'candidate_changes',
            'reviewed_repairs', 'raw_agreement', 'candidate_agreement', 'review_rows')
    for group, stats in [('Overall', summary['overall']), *summary['by_corpus'].items()]:
        lines.append('| ' + ' | '.join([group, *(f'{stats[key]:,}' for key in keys)]) + ' |')
    lines.extend(['', '## Candidate outcomes', ''])
    lines.extend(f'- {status.replace("_", " ")} ({count:,})'
                 for status, count in sorted(summary['overall']['candidate_status'].items()))
    return ('\n'.join(lines) + '\n').encode()


def serialize(rows):
    output = io.StringIO(newline='')
    writer = csv.DictWriter(output, fieldnames=FIELDS)
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue().encode()


def execute(work=DEFAULT_WORK, *, replacements=DEFAULT_REPLACEMENTS, cpu=False, run=False):
    work, replacements = Path(work), Path(replacements)
    sources, hashes = release_inputs(work)
    normalize_targets(sources)
    repair_data = replacements.read_bytes()
    _, repairs = apply_replacements(sources, *load_replacements(repair_data, sources))
    summary = {'status': 'preview', 'sources': len(sources), 'reviewed_repairs': len(repairs)}
    if not run:
        return summary

    from lemminflect import getLemma, isTagBaseForm
    import torch

    use_gpu = not cpu and torch.cuda.is_available()
    LOG.info('Preparing lemmatization for %s sources', f'{len(sources):,}')
    LOG.info('Checking local Stanza model files for %s inference', 'CUDA' if use_gpu else 'CPU')
    configuration = {'version': 1, 'release_sha256': hashes, 'replacements_sha256': sha256(repair_data).hexdigest(),
                     'lemminflect': version('lemminflect'), 'torch': version('torch'),
                     'stanza': parser_fingerprint(cpu=not use_gpu, download_models=False)}
    run_id = digest(configuration)
    root = work / 'lemmatization'
    directory = root / run_id
    with lock(root):
        if directory.exists():
            LOG.info('Validating existing results in %s', directory)
            saved = read_json(directory / 'summary.json')
            if (saved.get('configuration') != configuration or saved.get('status') != 'complete'
                    or saved.get('output_sha256') != {name: file_hash(directory / name) for name in REPORTS}):
                raise ValueError(f'invalid completed lemmatization run: {directory}')
            return saved

        LOG.info('Loading the Stanza English pipeline')
        nlp = build_stanza_pipeline(use_gpu=use_gpu, local_only=True)
        rows = []
        started = last_logged = monotonic()
        LOG.info('Lemmatizing %s sources on %s', f'{len(sources):,}', nlp.device)
        for start in range(0, len(sources), 32):
            batch = sources[start:start + 32]
            docs = nlp.bulk_process([source['source_sentence'] for source in batch])
            for source, doc in zip(batch, docs, strict=True):
                rows.append(predict(source, doc, repairs.get(source['source_id']), getLemma, isTagBaseForm))
            now = monotonic()
            completed = len(rows)
            if start == 0 or now - last_logged >= 10 or completed == len(sources):
                elapsed = now - started
                remaining = elapsed / completed * (len(sources) - completed)
                LOG.info('Lemmatized %s / %s sources (%.1f%%), %.0fs elapsed, about %.0fs remaining',
                         f'{completed:,}', f'{len(sources):,}', 100 * completed / len(sources),
                         elapsed, remaining)
                last_logged = now
        LOG.info('Summarizing results and writing reports')
        corpora = sorted({corpus for source in sources for corpus in source['datasets']})
        summary.update(status='complete', run_id=run_id, configuration=configuration, overall=counts(rows),
                       by_corpus={corpus: counts([row for source, row in zip(sources, rows, strict=True)
                                                 if corpus in source['datasets']]) for corpus in corpora})
        with TemporaryDirectory(prefix='.staging-', dir=root) as temporary:
            stage = Path(temporary)
            write_bytes(stage / 'lemmas.csv', serialize(rows))
            write_bytes(stage / 'review.csv', serialize(row for row in rows if requires_review(row)))
            write_bytes(stage / 'report.md', render(summary))
            summary['output_sha256'] = {name: file_hash(stage / name) for name in REPORTS}
            write_json(stage / 'summary.json', summary)
            stage.rename(directory)
        LOG.info('Published lemmatization results to %s', directory)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog='python -m parapv.dataset.lemmatization', description=__doc__,
        epilog='The default previews release and review coverage. A run uses local Stanza and LemmInflect '
               'and writes predictions, review candidates, and reports under WORK_DIR/lemmatization/RUN_ID.',
    )
    parser.add_argument('--work-dir', type=Path, default=DEFAULT_WORK,
                        help=f'Workspace containing the completed paired release {default_path_help(DEFAULT_WORK)}')
    parser.add_argument('--lemma-replacements', type=Path, default=DEFAULT_REPLACEMENTS, metavar='CSV',
                        help='Reviewed corrections to include alongside predictions '
                             f'{default_path_help(DEFAULT_REPLACEMENTS)}')
    parser.add_argument('--cpu', action='store_true', help='Force CPU inference. The default uses CUDA when available.')
    parser.add_argument('--run', action='store_true', help='Run local inference and write the lemmatization reports.')
    args = parser.parse_args(argv)
    if args.run:
        logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s', datefmt='%H:%M:%S')
    try:
        summary = execute(args.work_dir, replacements=args.lemma_replacements, cpu=args.cpu, run=args.run)
    except (ValueError, OSError, ImportError, RuntimeError, KeyError, csv.Error) as exc:
        parser.exit(1, f'{parser.prog}: {exc}\n')
    output = {key: summary[key] for key in ('status', 'sources', 'reviewed_repairs')}
    if args.run:
        output['directory'] = str(args.work_dir / 'lemmatization' / summary['run_id'])
    print(json.dumps(output, indent=2))


if __name__ == '__main__':
    main()
