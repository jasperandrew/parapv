"""Per-paraphrase measurements independent of model loading."""

import unicodedata

from parapv.sources.pv_parsing import extract_sentence_vpc_parse, is_pv_only_paraphrase
from parapv.tools.meaning import CORE, FULL

FULL_FORM = 'full_sentence'
FRAGMENT = 'fragment'
FORMS = (FULL_FORM, FRAGMENT)
TRANSITIONS = tuple(f'{a}_to_{b}' for a in FORMS for b in FORMS)
MEANING_THRESHOLD = 0.70
PROBABILITY_KEYS = {'basic': 'basic_probabilities', 'pv-span': 'pv_probabilities'}
APOSTROPHES = str.maketrans(dict.fromkeys('‘’ʼ＇', "'"))


def words(text):
    text = unicodedata.normalize('NFC', text.translate(APOSTROPHES).casefold())
    tokens = []
    start = None
    for index, char in enumerate(text):
        if char.isalnum():
            if start is None:
                start = index
        elif start is not None:
            if unicodedata.category(char).startswith('M'):
                continue
            if char == "'" and index + 1 < len(text) and text[index + 1].isalnum():
                continue
            tokens.append(text[start:index])
            start = None
    if start is not None:
        tokens.append(text[start:])
    return tokens


def edit_distance(left, right):
    if len(left) < len(right):
        left, right = right, left
    previous = list(range(len(right) + 1))
    for i, a in enumerate(left, 1):
        current = [i]
        for j, b in enumerate(right, 1):
            current.append(min(previous[j] + 1, current[-1] + 1, previous[j - 1] + (a != b)))
        previous = current
    return previous[-1]


def features(word):
    return set((word.feats or '').split('|'))


def full_clause(root, dependents):
    if 'Mood=Imp' in features(root):
        return True
    has_subject = any(word.deprel.split(':')[0] in {'nsubj', 'csubj'} for word in dependents)
    auxiliaries = [word for word in dependents if word.deprel.split(':')[0] in {'aux', 'cop'}]
    finite = any('VerbForm=Fin' in features(word) for word in [root, *auxiliaries])
    if has_subject:
        return finite
    # English imperatives can be tagged as bare infinitives by Stanza.
    return (root.upos == 'VERB' and root.xpos == 'VB'
            and not any(word.deprel == 'mark' or (word.deprel == 'aux' and word.lemma != 'do')
                        for word in dependents))


def parse_metrics(doc):
    if not doc.sentences:
        return None
    clauses = []
    for sentence in doc.sentences:
        tokens = sentence.words
        roots = [word for word in tokens if word.head == 0 and word.deprel == 'root']
        if (len(roots) != 1 or any(word.id != index or type(word.head) is not int
                                   or not 0 <= word.head <= len(tokens) or not word.deprel
                                   for index, word in enumerate(tokens, 1))):
            return None
        root, = roots
        clauses.append(full_clause(root, [word for word in tokens if word.head == root.id]))
    return {**extract_sentence_vpc_parse(doc), 'form': FULL_FORM if all(clauses) else FRAGMENT}


def meaning_scores(row, mode):
    annotation = row['metadata'].get('jev_annotation') or {}
    scores = (annotation.get('meaning_retainment') or {}).get(PROBABILITY_KEYS[mode]) or {}
    return {name: value if type(value := scores.get(name)) in (int, float) and 0 <= value <= 1
            else None for name in (FULL, CORE)}


def target_measurements(lemma, source_parse, paraphrase_parse, full_meaning):
    reasons = {}
    if paraphrase_parse is None:
        reasons['target_pv_retained'] = 'unusable_paraphrase_parse'
    retained = (any(vpc['lemma'] == lemma for vpc in paraphrase_parse['vpcs'])
                if paraphrase_parse else None)
    only_edit = None
    if source_parse is None or paraphrase_parse is None:
        reasons['target_only_edit'] = 'unusable_parse'
    elif sum(vpc['lemma'] == lemma for vpc in source_parse['vpcs']) != 1:
        reasons['target_only_edit'] = 'source_target_missing_or_ambiguous'
    else:
        only_edit = not retained and is_pv_only_paraphrase(source_parse, paraphrase_parse, lemma)

    joint = None
    if full_meaning is None or retained is None:
        reasons['meaning_preserved_and_target_replaced'] = (
            'missing_jev_probability' if full_meaning is None else 'unusable_paraphrase_parse')
    else:
        joint = full_meaning >= MEANING_THRESHOLD and not retained
    return {
        'target_pv_retained': retained, 'target_only_edit': only_edit,
        'meaning_preserved_and_target_replaced': joint,
    }, reasons


def measure(row, mode, parsed, bertscore, cola):
    source = row['source_sentence']
    paraphrase = row['references'][mode]['selected_reference_sentence']
    lemma = row['target_pv_lemma']
    source_words, paraphrase_words = words(source), words(paraphrase)
    longest = max(len(source_words), len(paraphrase_words))
    source_parse, paraphrase_parse = parsed[source], parsed[paraphrase]
    source_form = source_parse['form'] if source_parse else None
    form = paraphrase_parse['form'] if paraphrase_parse else None
    transition = f'{source_form}_to_{form}' if source_form and form else None

    scores = meaning_scores(row, mode)
    target, reasons = target_measurements(lemma, source_parse, paraphrase_parse, scores[FULL])
    if source_form is None:
        reasons['source_sentence_form'] = 'unusable_source_parse'
    if form is None:
        reasons['sentence_form'] = 'unusable_paraphrase_parse'
    if transition is None:
        reasons['sentence_form_transition'] = 'unusable_parse'
    for name, value in scores.items():
        if value is None:
            reasons[f'jev_meaning.{name}'] = 'missing_jev_probability'

    for name, score in [('bertscore', bertscore), ('cola', cola)]:
        if score is None:
            reasons[name] = 'model_token_limit'

    return {
        'id': row['id'], 'source_id': row['source_id'], 'mode': mode,
        'datasets': row['datasets'], 'target_pv_lemma': lemma,
        'bertscore': bertscore, 'cola': cola, 'jev_meaning': scores,
        'source_length_words': len(source_words), 'paraphrase_length_words': len(paraphrase_words),
        'length_difference_words': len(paraphrase_words) - len(source_words),
        'percent_modified': 100 * edit_distance(source_words, paraphrase_words) / longest if longest else 0,
        'exact_source_copy': source == paraphrase, 'source_sentence_form': source_form,
        'sentence_form': form, 'sentence_form_transition': transition,
        **target, 'missing_reasons': reasons,
    }
