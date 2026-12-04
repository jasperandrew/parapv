"""Compare English verb lemmatizers on fixed ParaPV target spans."""
import argparse
import csv
import hashlib
import importlib.metadata
import io
import json
import random
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CORPORA = ('paws', 'magpie', 'paraamr', 'parasci')
METHODS = ('stanza', 'lemminflect', 'spacy')
SEED = 2026


def normalize(text):
    return ' '.join(text.casefold().split())


def read_csv(path):
    return list(csv.DictReader(io.StringIO(path.read_text(encoding='utf-8-sig'))))


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def sample(sources, rules):
    global_rules = {normalize(r['old_lemma']): r for r in rules if not r['source_id']}
    local_rules = {(r['source_id'], normalize(r['old_lemma'])): r for r in rules if r['source_id']}
    known, ordinary = [], []
    for row in sorted(sources, key=lambda r: r['source_id']):
        sid = row['source_id']
        lemma = normalize(row['target_pv_lemma'])
        rule = local_rules.get((sid, lemma), global_rules.get(lemma))
        item = {k: row[k] for k in ('source_id', 'datasets', 'source_sentence', 'target_pv')}
        item['saved_lemma'] = lemma
        if rule:
            known.append(dict(item, cohort='repairs', gold=normalize(rule['new_lemma']),
                              repair_reason=rule['reason']))
        else:
            ordinary.append(dict(item, cohort='ordinary'))
    rng = random.Random(SEED)
    for corpus in CORPORA:
        known.extend(rng.sample([row for row in ordinary if row['datasets'] == [corpus]], 15))
    return known


def word_spans(sentence, source):
    spans = {}
    for token in sentence.tokens:
        for word in token.words:
            start, end = word.start_char, word.end_char
            if (start is None or end is None) and len(token.words) == 1:
                start, end = token.start_char, token.end_char
            if (type(start) is int and type(end) is int
                    and 0 <= start < end <= len(source)
                    and token.start_char <= start < end <= token.end_char
                    and source[start:end] == word.text):
                spans.setdefault(word.id, []).append([start, end])
    return {wid: values[0] for wid, values in spans.items() if len(values) == 1}


def align(doc, source, target):
    matches = []
    for sentence in doc.sentences:
        words = {word.id: word for word in sentence.words}
        for particle in sentence.words:
            head = words.get(particle.head)
            if (particle.deprel == 'compound:prt' and head
                    and head.upos in {'VERB', 'AUX'}
                    and normalize(f'{head.text} {particle.text}') == normalize(target)):
                matches.append((sentence, head, particle))
    if len(matches) != 1:
        return {'alignment': 'repeated_match' if matches else 'missing_match'}
    sentence, head, particle = matches[0]
    spans = word_spans(sentence, source)
    if head.id not in spans or particle.id not in spans:
        return {'alignment': 'unusable_offsets'}
    return {
        'alignment': 'aligned',
        'head_span': spans[head.id], 'particle_span': spans[particle.id],
        'head': head.text, 'particle': particle.text,
        'head_lemma': head.lemma or head.text, 'particle_lemma': particle.lemma or particle.text,
        'upos': head.upos, 'xpos': head.xpos, 'feats': head.feats,
    }


def hash_file(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def prepare(args):
    import stanza
    import torch

    if not args.cpu and not torch.cuda.is_available():
        raise SystemExit('CUDA unavailable. Run outside the sandbox or pass --cpu.')
    sources = [json.loads(line) for line in args.references.read_text(encoding='utf-8').splitlines()]
    items = sample(sources, read_csv(args.repairs))
    nlp = stanza.Pipeline('en', processors='tokenize,pos,lemma,depparse',
                          use_gpu=not args.cpu, download_method=None, verbose=False)
    for start in range(0, len(items), 32):
        batch = items[start:start + 32]
        docs = nlp.bulk_process([row['source_sentence'] for row in batch])
        for row, doc in zip(batch, docs, strict=True):
            row.update(align(doc, row['source_sentence'], row['target_pv']))
    models = {}
    for name, processor in nlp.processors.items():
        path = processor.config.get('model_path')
        if path:
            models[name] = {'file': Path(path).name, 'sha256': hash_file(Path(path))}
    write_json(args.output / 'prepared.json', {
        'items': items, 'seed': SEED, 'device': str(nlp.device),
        'stanza': stanza.__version__, 'torch': torch.__version__, 'models': models,
        'inputs': {str(path): hash_file(path) for path in (args.references, args.repairs)},
    })
    review = args.output / 'review.csv'
    with review.open('x', encoding='utf-8', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['source_id', 'corpus', 'sentence', 'target', 'alignment', 'gold', 'note'])
        for row in items:
            if row['cohort'] != 'ordinary':
                continue
            sentence = row['source_sentence']
            if row['alignment'] == 'aligned':
                for first, last in sorted((row['head_span'], row['particle_span']), reverse=True):
                    sentence = sentence[:first] + '[' + sentence[first:last] + ']' + sentence[last:]
            writer.writerow([row['source_id'], ','.join(row['datasets']), sentence, row['target_pv'],
                             row['alignment'], '', ''])


def predict(args):
    import spacy
    from lemminflect import getLemma, isTagBaseForm
    from spacy.tokens import Doc

    nlp = spacy.load('en_core_web_trf', enable=['lemmatizer'])
    prepared = json.loads((args.output / 'prepared.json').read_text(encoding='utf-8'))
    prepared['versions'] = {name: importlib.metadata.version(name)
                            for name in ('lemminflect', 'spacy', 'en_core_web_trf')}
    for row in prepared['items']:
        if row['alignment'] != 'aligned':
            continue
        head, particle = row['head'], row['particle']
        candidates = getLemma(head, upos='VERB')
        base = isTagBaseForm(row['xpos'] or '')
        doc = Doc(nlp.vocab, words=[head], pos=[row['upos']], morphs=[row['feats'] or ''])
        spa = nlp(doc)[0].lemma_
        row['lemminflect_candidates'] = candidates
        row['predictions'] = {
            'stanza': normalize(f"{row['head_lemma']} {particle}"),
            'lemminflect': normalize(f'{head if base else candidates[0]} {particle}')
            if base or candidates else None,
            'spacy': normalize(f'{spa} {particle}') if spa else None,
            'stanza_original': normalize(f"{row['head_lemma']} {row['particle_lemma']}"),
        }
    write_json(args.output / 'predictions.json', prepared)


def scorable(items):
    return [row for row in items if row['alignment'] == 'aligned' and row['gold']]


def tally(items, method, inventory):
    counts = dict(correct=0, fixes=0, regressions=0, abstentions=0, inventory_matches=0)
    for row in items:
        predicted = row['predictions'][method]
        correct = predicted == row['gold']
        baseline = row['predictions']['stanza'] == row['gold']
        counts['correct'] += correct
        counts['fixes'] += correct and not baseline
        counts['regressions'] += baseline and not correct
        counts['abstentions'] += predicted is None
        counts['inventory_matches'] += predicted in inventory
    return counts


def score(args):
    review_path = args.output / 'review.csv'
    labels = {row['source_id']: row for row in read_csv(review_path)}
    if args.draft_labels:
        draft = {row['source_id']: row for row in read_csv(args.draft_labels)}
        if draft.keys() != labels.keys():
            raise ValueError('Draft label IDs differ from the prepared sample.')
        labels = draft
    with args.mccarthy.open(encoding='utf-8-sig', newline='') as file:
        reader = csv.DictReader(file)
        key, = [key for key in reader.fieldnames if key.strip() == 'pv']
        inventory = {normalize(row[key].replace('+', ' ')) for row in reader}
    data = json.loads((args.output / 'predictions.json').read_text(encoding='utf-8'))
    data['inputs'].update({str(path): hash_file(path) for path in (review_path, args.mccarthy)})
    if args.draft_labels:
        data['inputs'][str(args.draft_labels)] = hash_file(args.draft_labels)
    for row in data['items']:
        if row['cohort'] == 'ordinary':
            label = labels[row['source_id']]
            row['gold'] = normalize(label['gold'])
            row['review_note'] = label['note']
    lines = ['# ParaPV lemmatization pilot', '', f"Stanza device `{data['device']}`.",
             'Ordinary labels are provisional. Repairs form an error challenge set.',
             'Accuracy includes abstentions in its denominator. Inventory matches use that same denominator.', '']
    for cohort in ('ordinary', 'repairs'):
        items = [row for row in data['items'] if row['cohort'] == cohort]
        scored = scorable(items)
        for row in scored:
            row['predictions']['saved_lemma'] = row['saved_lemma']
        alignment = Counter(row['alignment'] for row in items)
        lines.extend([f'## {cohort.title()}', '',
                      f'{len(items)} sampled, {len(scored)} scored. Alignment counts '
                      + ', '.join(f'`{key}` {value}' for key, value in sorted(alignment.items()))
                      + f". Aligned without a label: {alignment['aligned'] - len(scored)}.", '',
                      '| Method | Correct | Accuracy | Fixes | Regressions | Abstentions | Inventory matches |',
                      '| --- | ---: | ---: | ---: | ---: | ---: | ---: |'])
        for method in (*METHODS, 'stanza_original', 'saved_lemma'):
            counts = tally(scored, method, inventory)
            accuracy = f"{counts['correct'] / len(scored):.1%}" if scored else '—'
            lines.append(f"| {method} | {counts['correct']} | {accuracy} | {counts['fixes']} | "
                         f"{counts['regressions']} | {counts['abstentions']} | {counts['inventory_matches']} |")
        lines.append('')
    write_json(args.output / 'audit.json', data)
    (args.output / 'report.md').write_text('\n'.join(lines), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('prepare', 'predict', 'score'))
    parser.add_argument('--output', type=Path, default=HERE / 'output')
    parser.add_argument('--references', type=Path, default=ROOT / 'parapv/output/exports/references.jsonl')
    parser.add_argument('--repairs', type=Path,
                        default=ROOT / 'parapv/data/analysis/mccarthy-lemma-replacements.csv')
    parser.add_argument('--mccarthy', type=Path, default=ROOT / 'sources/mccarthy2003/mccarthy_gs.csv')
    parser.add_argument('--cpu', action='store_true', help='Use CPU for Stanza preparation')
    parser.add_argument('--draft-labels', type=Path, help='Score using a saved draft label CSV')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.command == 'prepare' and (args.output / 'review.csv').exists():
        parser.error('review.csv already exists. Use another --output directory to prepare again.')
    {'prepare': prepare, 'predict': predict, 'score': score}[args.command](args)


if __name__ == '__main__':
    main()
