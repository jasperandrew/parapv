"""Paired release validation, metric definitions, and resumable publication."""

import csv
import io
from types import SimpleNamespace

import pytest

from parapv.dataset import jev_meaning, metrics
from parapv.dataset.dataset_export import DATASET_FILES
from parapv.dataset.metrics_frequency import frequency_table
from parapv.dataset.metrics_report import paired_joint
from parapv.dataset.metrics_values import edit_distance, measure, parse_metrics, words
from parapv.dataset.paired_export import load_release
from parapv.dataset.prepare import source_id
from parapv.pipeline.prompts import MODES
from parapv.tools.io import digest, events, file_hash, read_json, write_json, write_jsonl
from parapv.tools.meaning import CORE, FULL


def release(work):
    exports = work / 'exports'
    exports.mkdir()
    sources = sorted(('They sat down.', 'We sat down.', 'I sat down.'), key=source_id)
    comparison, metadata = [], []
    with (exports / 'parapv.csv').open('w', encoding='utf-8', newline='') as output:
        writer = csv.writer(output)
        writer.writerow(('id', 'target_pv', 'source', 'basic_rephrase', 'pv_rephrase'))
        for number, source in enumerate(sources, 1):
            paraphrase = source.replace('sat down', 'seated themselves')
            record_ids = [f'paws:train:{number}']
            writer.writerow((number, 'sat down', source, paraphrase, source))
            comparison.append({
                'source_sentence': source, 'source_id': source_id(source), 'datasets': ['paws'],
                'target_pv_lemma': 'sit down', 'target_pv': 'sat down', 'record_ids': record_ids,
                'references': {mode: {'selected_reference_sentence': text}
                               for mode, text in zip(MODES, (paraphrase, source))},
            })
            metadata.append({'id': number, 'record_ids': record_ids, 'jev_annotation': {
                'meaning_retainment': {'basic_probabilities': {FULL: .70, CORE: .89},
                                       'pv_probabilities': {FULL: .69, CORE: .91}},
            }})
    write_jsonl(exports / 'prompt-comparison.jsonl', reversed(comparison))
    write_jsonl(exports / 'parapv-metadata.jsonl', reversed(metadata))
    (exports / 'parapv-factsheet.md').touch()
    write_json(exports / 'comparison-report.json', {'final_dataset': {
        'status': 'complete', 'rows': len(sources), 'selected_sources': len(sources),
        'missing_references': dict.fromkeys(MODES, 0), 'missing_annotations': 0,
        'output_sha256': {name: file_hash(exports / name) for name in DATASET_FILES},
    }})
    return comparison


def doc(*segments):
    return SimpleNamespace(sentences=[SimpleNamespace(words=[
        SimpleNamespace(id=i, text=text, upos=pos, xpos=xpos, lemma=lemma,
                        feats=features, head=head, deprel=relation)
        for i, (text, pos, xpos, lemma, features, head, relation) in enumerate(words, 1)
    ]) for words in segments])


SUBJECT = ('They', 'PRON', 'PRP', 'they', None, 2, 'nsubj')
SAT = ('sat', 'VERB', 'VBD', 'sit', 'VerbForm=Fin', 0, 'root')
DOWN = ('down', 'ADP', 'RP', 'down', None, 2, 'compound:prt')
NOUN = ('Chairs', 'NOUN', 'NNS', 'chair', None, 0, 'root')
IMPERATIVE = ('Sit', 'VERB', 'VB', 'sit', 'VerbForm=Inf', 0, 'root')


def test_release_alignment_and_legacy_jev_payload(tmp_path):
    comparison = release(tmp_path)
    rows, hashes = load_release(tmp_path)
    pairs, pair_hashes = jev_meaning.load_export(tmp_path)
    legacy = [{'id': i, 'source_id': row['source_id'], 'corpus': 'paws', 'prompt_mode': mode,
               'source_sentence': row['source_sentence'],
               'reference_sentence': row['references'][mode]['selected_reference_sentence']}
              for i, row in enumerate(comparison, 1) for mode in MODES]
    assert digest(pairs) == digest(legacy)
    assert hashes == pair_hashes
    assert [row['id'] for row in rows] == [1, 2, 3]

    path = tmp_path / 'exports/prompt-comparison.jsonl'
    comparison[0]['references']['basic']['selected_reference_sentence'] = 'different'
    write_jsonl(path, comparison)
    with pytest.raises(ValueError, match='basic reference mismatch'):
        load_release(tmp_path)
    comparison[0]['references']['basic']['selected_reference_sentence'] = legacy[0]['reference_sentence']
    comparison[0]['record_ids'] = ['paws:wrong']
    write_jsonl(path, comparison)
    with pytest.raises(ValueError, match='original record mismatch'):
        load_release(tmp_path)
    report_path = tmp_path / 'exports/comparison-report.json'
    report = read_json(report_path)
    report['prompt_comparison_sha256'] = hashes['prompt-comparison.jsonl']
    write_json(report_path, report)
    with pytest.raises(ValueError, match='prompt comparison differs'):
        load_release(tmp_path)


def test_older_lemma_uses_validated_prepared_snapshot(tmp_path):
    rows = release(tmp_path)
    prepared = tmp_path / 'prepared'
    write_jsonl(prepared / 'sources.jsonl', rows)
    write_json(prepared / 'manifest.json', {'files': {
        'sources.jsonl': file_hash(prepared / 'sources.jsonl')}, 'snapshots': {}})
    for row in rows:
        del row['target_pv_lemma']
    write_jsonl(tmp_path / 'exports/prompt-comparison.jsonl', rows)
    result = metrics.execute(tmp_path)
    assert result['frequency']['parapv_lemmas'] == 1
    assert 'prepared/manifest.json' in result['input_sha256']
    write_jsonl(prepared / 'sources.jsonl', rows)
    with pytest.raises(ValueError, match='prepared data changed'):
        metrics.execute(tmp_path)


def test_word_math():
    assert words(" L’ÉTÉ, cafe\u0301, donʼt! _cat-dog_ ") == ["l'été", 'café', "don't", 'cat', 'dog']
    assert edit_distance(['we', 'sat', 'down'], ['we', 'rested']) == 2
    assert edit_distance([], []) == 0
    assert words('हिन्दी, ಕನ್ನಡ') == ['हिन्दी', 'ಕನ್ನಡ']


def test_sentence_form_and_joint_measurement(tmp_path):
    release(tmp_path)
    row = load_release(tmp_path)[0][0]
    source = row['source_sentence']
    paraphrase = row['references']['basic']['selected_reference_sentence']
    original = parse_metrics(doc([SUBJECT, SAT, DOWN]))
    fragment = parse_metrics(doc([NOUN]))
    assert parse_metrics(doc([SUBJECT, SAT, DOWN], [NOUN]))['form'] == 'fragment'
    assert parse_metrics(doc([IMPERATIVE]))['form'] == 'full_sentence'
    assert parse_metrics(doc()) is None
    parsed = {source: original, paraphrase: {'tokens': [original['tokens'][0], 'rested'], 'vpcs': [], 'form': 'fragment'}}
    result = measure(row, 'basic', parsed, None, None)
    assert result['sentence_form_transition'] == 'full_sentence_to_fragment'
    assert result['percent_modified'] == pytest.approx(200 / 3)
    assert result['length_difference_words'] == 0
    assert result['target_pv_retained'] is False
    assert result['target_only_edit'] is True
    assert result['meaning_preserved_and_target_replaced'] is True
    assert result['missing_reasons']['cola'] == 'model_token_limit'
    attachment = row['metadata']['jev_annotation']['meaning_retainment']['basic_probabilities']
    attachment[FULL] = .699
    assert measure(row, 'basic', parsed, None, None)['meaning_preserved_and_target_replaced'] is False
    del attachment[FULL]
    missing = measure(row, 'basic', parsed, None, None)
    assert missing['meaning_preserved_and_target_replaced'] is None
    assert missing['missing_reasons'][f'jev_meaning.{FULL}'] == 'missing_jev_probability'
    attachment[FULL] = .70
    copied = measure(row, 'pv-span', parsed, None, None)
    assert copied['exact_source_copy'] is True
    assert copied['target_pv_retained'] is True
    assert copied['target_only_edit'] is False
    assert copied['meaning_preserved_and_target_replaced'] is False
    orig_vpcs = original['vpcs']
    original['vpcs'] = orig_vpcs * 2
    assert measure(row, 'basic', parsed, None, None)['target_only_edit'] is None
    original['vpcs'] = orig_vpcs
    parsed[paraphrase] = None
    assert measure(row, 'basic', parsed, None, None)['meaning_preserved_and_target_replaced'] is None
    parsed[source], parsed[paraphrase] = fragment, original
    assert measure(row, 'basic', parsed, None, None)['sentence_form_transition'] == 'fragment_to_full_sentence'
    parsed[paraphrase] = fragment
    assert measure(row, 'basic', parsed, None, None)['sentence_form_transition'] == 'fragment_to_fragment'


def test_paired_outcomes():
    def outcome(value):
        return {'meaning_preserved_and_target_replaced': value}

    result = paired_joint([(outcome(a), outcome(b)) for a, b in
                           [(True, True), (True, False), (False, True), (False, True),
                            (False, False), (None, True)]])
    assert result['valid'] == 5
    assert result['excluded'] == 1
    assert result['pv_span_minus_basic_pp'] == 20
    assert {key: stats['count'] for key, stats in result['outcomes'].items()} == {
        'both': 1, 'basic_only': 1, 'pv_span_only': 2, 'neither': 1}


def test_frequency_ties_use_full_table_and_keep_unmatched():
    rows = [{'target_pv_lemma': lemma} for lemma in ('sit down', 'stand up', 'stay in', 'stay in', 'go out')]
    table, report = frequency_table(rows, b'pv , freq\n SIT+Down , 3\nstand+up, 8\ngo+out, 8\na, 1\nb, 3\nc, 100\n')
    assert report['cutoffs'] == {'parapv_band': [1, 1], 'mccarthy_band': [3, 8]}
    assert report['matched_lemmas'] == report['matched_sources'] == 3
    assert table['sit down']['mccarthy_band'] == 'low'
    assert table['stand up']['mccarthy_band'] == 'middle'
    assert table['stay in']['parapv_band'] == 'high'
    assert table['stay in']['mccarthy_count'] is None
    assert table['stay in']['mccarthy_band'] == 'unmatched'


def test_interrupted_run_resumes_and_publishes(tmp_path):
    release(tmp_path)
    root = tmp_path / 'exports/metrics'
    assert metrics.execute(tmp_path, limit=2)['status'] == 'preview'
    assert not root.exists()

    class Engine:
        fingerprint = {'test': 1}

        def __init__(self, interrupted=False):
            self.interrupted = interrupted
            self.calls = []

        def score(self, pairs, batch_size):
            self.calls.append(pairs[0][0])
            if self.interrupted and len(self.calls) == 2:
                raise RuntimeError('interrupted')
            return {text: None for pair in pairs for text in pair}, [None] * len(pairs), [None] * len(pairs)

    interrupted = Engine(True)
    options = {'run': True, 'batch_size': 1, 'limit': 2}
    with pytest.raises(RuntimeError, match='interrupted'):
        metrics.execute(tmp_path, model_factory=lambda _: interrupted, **options)
    checkpoint, = root.glob('.checkpoints/*/batches.jsonl')
    with checkpoint.open('ab') as handle:
        handle.write(b'{"torn":')
    assert list(root.glob('smoke-*')) == []
    resumed = Engine()
    report = metrics.execute(tmp_path, model_factory=lambda _: resumed, **options)
    assert resumed.calls == interrupted.calls[1:]
    directory = root / report['run_id']
    assert {p.name for p in directory.iterdir()} == {*metrics.REPORTS, 'summary.json'}
    assert read_json(directory / 'summary.json') == report
    assert len(events(directory / 'per-paraphrase.jsonl')) == 4
    assert report['overall']['paired_joint']['excluded'] == 2
    frequency = list(csv.DictReader(io.StringIO((directory / 'pv-frequency.csv').read_text())))
    assert frequency[0]['parapv_count'] == '3'
    assert metrics.execute(tmp_path, model_factory=lambda _: resumed, **options) == report
    assert len(resumed.calls) == 1
