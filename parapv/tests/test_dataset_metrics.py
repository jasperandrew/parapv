"""Paired release validation, metric definitions, and resumable publication."""

import csv
import io
from types import SimpleNamespace

import pytest

from parapv.dataset import jev_meaning, mccarthy_frequency, metrics
from parapv.dataset.dataset_export import DATASET_FILES
from parapv.dataset.metrics_frequency import compare_mccarthy_counts, frequency_table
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


def test_mccarthy_count_comparison_uses_matched_positive_parapv_counts():
    counts = {'sit down': 4, 'get up': 1, 'turn out': 1, 'look up': 20, 'keep up': 100}
    repaired = {lemma: {'parapv_count': count} for lemma, count in counts.items()}
    external = {'sit down': 40, 'get up': 80, 'turn out': 100, 'look up': 20, 'lie down': 60}
    rows, comparison = compare_mccarthy_counts(repaired, external, [40, 80])
    assert set(rows) == external.keys()
    assert comparison['matched_parapv_cutoffs'] == [1, 4]
    assert comparison['by_mccarthy_band'] == {
        'low': {'lemma_counts': {'low': 0, 'middle': 1, 'high': 1, 'absent': 0}, 'parapv_sources': 24},
        'middle': {'lemma_counts': {'low': 1, 'middle': 0, 'high': 0, 'absent': 1}, 'parapv_sources': 1},
        'high': {'lemma_counts': {'low': 1, 'middle': 0, 'high': 0, 'absent': 0}, 'parapv_sources': 1},
    }
    assert rows['lie down']['parapv_count'] == 0


def test_frequency_replacements_apply_once_and_respect_source_rules():
    sources = [{'source_id': str(i), 'target_pv_lemma': lemma} for i, lemma in enumerate(
        ['sat down', 'sat down', 'sat down', 'sit down', 'keep up'])]
    data = (b'old_lemma,new_lemma,source_id,reason\n'
            b' Sat Down ,Sit Down,,Normalize past tense\n'
            b'sit down,settle down,,Other test rule\n'
            b'sat down,sat down,1,Use the original on this source\n'
            b'sat down,lie down,2,Use the contextual reading\n')
    repaired, changed = mccarthy_frequency.apply_replacements(
        sources, *mccarthy_frequency.load_replacements(data, sources))
    assert [row['target_pv_lemma'] for row in repaired] == [
        'sit down', 'sat down', 'lie down', 'settle down', 'keep up']
    assert sources[0]['target_pv_lemma'] == 'sat down'
    assert set(changed) == {'0', '2', '3'}
    for invalid in (
        b'sat down,step down,,Duplicate normalized rule\n',
        b'missing lemma,step down,,Unknown old lemma\n',
        b'sat down,step down,9,Unknown ID\n',
        b'sat down,step down,3,Original lemma mismatch\n',
        b'sat down,step down,2,Duplicate source\n',
    ):
        with pytest.raises(ValueError):
            mccarthy_frequency.load_replacements(data + invalid, sources)


def test_meaning_preserving_target_only_edit_weights_sources_and_lemmas():
    joint = mccarthy_frequency.JOINT
    matched = mccarthy_frequency.MATCHED_BAND
    pairs = [
        ({}, {'target_pv_lemma': 'sit down', joint: meaning, 'target_only_edit': edit})
        for meaning, edit in ((True, True), (True, False), (False, True), (None, True), (True, None))
    ]
    pairs.extend([
        ({}, {'target_pv_lemma': 'go out', joint: True, 'target_only_edit': True}),
        ({}, {'target_pv_lemma': 'keep up', joint: None, 'target_only_edit': True}),
        ({}, {'target_pv_lemma': 'lie down', joint: True, 'target_only_edit': True}),
    ])
    table = {
        'sit down': {'mccarthy_band': 'high', 'parapv_band': 'high'},
        'go out': {'mccarthy_band': 'high', 'parapv_band': 'high'},
        'keep up': {'mccarthy_band': 'high', 'parapv_band': 'high'},
        'lie down': {'mccarthy_band': 'unmatched', 'parapv_band': 'low'},
    }
    matched_counts = {lemma: {matched: 'low'} for lemma in ('sit down', 'go out', 'keep up')}
    results = mccarthy_frequency.joint_target_only_by_band(pairs, table, matched_counts)
    stats = results['mccarthy_band']['high']
    assert stats['valid'] == 4 and stats['missing'] == 3
    assert stats['categories']['true'] == {'count': 2, 'rate': .5}
    assert stats['equal_lemma']['valid'] == 2 and stats['equal_lemma']['missing'] == 1
    assert stats['equal_lemma']['mean'] == pytest.approx(2 / 3)
    assert results['mccarthy_band']['unmatched']['categories']['true']['count'] == 1
    assert results[matched]['low'] == stats
    assert results[matched]['high']['valid'] == 0


@pytest.mark.parametrize('scope', ('global', 'source'))
def test_frequency_analysis_reuses_metrics_and_only_reparses_repairs(tmp_path, monkeypatch, scope):
    comparison = release(tmp_path)
    external = tmp_path / 'external.csv'
    external.write_text('pv,freq\nsettle+down,20\nlie+down,30\ntake+off,100\n', encoding='utf-8')
    replacements = tmp_path / 'replacements.csv'
    sid = comparison[0]['source_id']
    rule_sid = sid if scope == 'source' else ''
    expected_ids = [sid] if scope == 'source' else [row['source_id'] for row in comparison]
    replacements.write_text('old_lemma,new_lemma,source_id,reason\n'
                            f'sit down,settle down,{rule_sid},Lemma correction\n', encoding='utf-8')

    class SavedScores:
        fingerprint = {'test': True}

        def score(self, pairs, batch_size):
            parsed = {text: None for pair in pairs for text in pair}
            bert = dict.fromkeys(('precision', 'recall', 'f1'), .9)
            return parsed, [bert] * len(pairs), [None] * len(pairs)

    saved = metrics.execute(tmp_path, mccarthy_csv=external, run=True, model_factory=lambda _: SavedScores())
    metrics_dir = tmp_path / 'exports/metrics' / saved['run_id']
    options = {'replacements': replacements, 'mccarthy_csv': external, 'metrics_run': metrics_dir}
    input_paths = [*filter(lambda path: path.is_file(), (tmp_path / 'exports').iterdir()),
                   *metrics_dir.iterdir()]
    before = {path: file_hash(path) for path in input_paths}
    preview = mccarthy_frequency.execute(tmp_path, **options)
    assert preview['frequency']['original']['matched_sources'] == 0
    assert preview['frequency']['repaired']['matched_sources'] == len(expected_ids)
    assert not (tmp_path / 'frequency-analysis').exists()
    calls = []

    def parse(sources, use_gpu):
        calls.append([row['source_id'] for row in sources])
        parsed_source = {'tokens': ['they', 'sat', 'down'], 'vpcs': [
            {'lemma': 'sit down', 'surface': 'sat down', 'head_token_index': 1, 'particle_token_index': 2}]}
        parsed = {}
        for source in sources:
            parsed[source['source_sentence']] = parsed_source
            reference = source['references']['basic']['selected_reference_sentence']
            parsed[reference] = {'tokens': ['they', 'sat'], 'vpcs': []}
        return parsed

    monkeypatch.setattr(mccarthy_frequency, 'parser_configuration', lambda: {'use_gpu': False})
    monkeypatch.setattr(mccarthy_frequency, 'reparse', parse)
    result = mccarthy_frequency.execute(tmp_path, run=True, **options)
    matched = result['frequency_views']['repaired']['mccarthy_band']['low']
    assert matched['source_weighted']['sources'] == len(expected_ids)
    assert matched['equal_lemma']['lemmas'] == 1
    assert matched['source_weighted']['paired_joint']['outcomes']['basic_only']['count'] == len(expected_ids)
    assert matched['source_weighted']['modes']['basic']['numeric']['bertscore.f1']['mean'] == .9
    directory = tmp_path / 'frequency-analysis' / result['analysis_id']
    with (directory / 'applied-replacements.csv').open(newline='', encoding='utf-8') as handle:
        audit = list(csv.DictReader(handle))
    assert [row['source_id'] for row in audit] == expected_ids
    assert all(row['old_lemma'] == 'sit down' and row['rule_scope'] == scope for row in audit)
    with (directory / 'pv-frequency.csv').open(newline='', encoding='utf-8') as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames == [
            'target_pv_lemma', 'parapv_count', 'mccarthy_count', 'parapv_band', 'mccarthy_band']
        counts = {row['target_pv_lemma']: int(row['parapv_count']) for row in reader}
    expected_counts = {'settle down': len(expected_ids)}
    if scope == 'source':
        expected_counts['sit down'] = 2
    assert counts == expected_counts
    summary_path = directory / 'frequency-summary.md'
    concise_report = summary_path.read_text(encoding='utf-8')
    valid = len(expected_ids)
    assert 'Low ≤20, middle 21–30, high ≥31.' in concise_report
    assert f'Low ≤{valid}, middle empty, high ≥{valid + 1}.' in concise_report
    assert '| Middle | 0 | 0 | 0 | 1 | 0 |' in concise_report
    assert '## What the measures mean' in concise_report
    assert 'then average those values' in concise_report
    assert 'both criteria above' in concise_report
    assert [line for line in concise_report.splitlines() if line.startswith('### ')] == [
        '### ParaPV source counts across the full cohort',
        '### ParaPV source counts for shared McCarthy lemmas',
        '### External McCarthy frequencies for shared lemmas',
    ]
    assert 'Every rate and probability in this table comes from ParaPV.' in concise_report
    header = '| Measure | Weighting | Low frequency | High frequency | High minus low |'
    assert concise_report.count(header) == 3
    rates = ('Meaning-preserving PV replacement', 'Target-only edit', 'Meaning-preserving target-only edit')
    measures = (*rates, 'Mean Jev full-meaning probability')
    for section in concise_report.split(header)[1:]:
        rows = section.strip().split('\n\n', 1)[0].splitlines()[1:]
        assert [tuple(cell.strip() for cell in row.split('|')[1:3]) for row in rows] == [
            (measure, weighting) for measure in measures for weighting in ('Source-weighted', 'Equal-lemma')]
    for measure in rates:
        assert concise_report.count(f'| {measure} | Source-weighted | 0.0% (0/{valid}) | — (0/0) | — |') >= 2
        assert concise_report.count(f'| {measure} | Equal-lemma | 0.0% (1 lemma) | — (0 lemmas) | — |') >= 2
    unit = 'paraphrase' if valid == 1 else 'paraphrases'
    assert (f'| Mean Jev full-meaning probability | Source-weighted | 0.6900 ({valid} {unit}) '
            '| — (0 paraphrases) | — |') in concise_report
    assert '| Mean Jev full-meaning probability | Equal-lemma | 0.6900 (1 lemma) | — (0 lemmas) | — |' in concise_report
    assert 'joint success' not in concise_report.lower()
    assert '(report.md)' not in concise_report and '(mccarthy-lemma-counts.csv)' not in concise_report
    detailed = (directory / 'report.md').read_text(encoding='utf-8')
    assert 'Meaning-preserving PV replacement outcomes for paired paraphrases' in detailed
    assert 'Full-sentence rate' not in concise_report
    assert result['output_sha256']['frequency-summary.md'] == file_hash(summary_path)
    counts_path = directory / 'mccarthy-lemma-counts.csv'
    with counts_path.open(newline='', encoding='utf-8') as handle:
        lemma_counts = {row['target_pv_lemma']: row for row in csv.DictReader(handle)}
    assert lemma_counts['settle down']['parapv_count'] == str(valid)
    assert lemma_counts['lie down']['parapv_count'] == '0'
    assert result['output_sha256']['mccarthy-lemma-counts.csv'] == file_hash(counts_path)
    assert read_json(directory / 'summary.json')['repairs']['paraphrases_with_unavailable_target_metrics'] == 0
    assert mccarthy_frequency.execute(tmp_path, run=True, **options) == result
    summary_path.write_text('corrupt', encoding='utf-8')
    with pytest.raises(ValueError, match='invalid completed frequency analysis'):
        mccarthy_frequency.execute(tmp_path, run=True, **options)
    assert calls == [expected_ids]
    assert {path: file_hash(path) for path in input_paths} == before


def test_frequency_target_resolution_rejects_ambiguous_source_and_paraphrase():
    source = {'target_pv': 'lay down', 'source_sentence': 'They lay down.',
              'references': {'basic': {'selected_reference_sentence': 'They lay back down.'}}}
    rule = mccarthy_frequency.Replacement('lay down', 'lie down', 'source', 'Contextual correction')
    vpc = {'lemma': 'lay down', 'surface': 'lay down', 'head_token_index': 1, 'particle_token_index': 2}
    saved = {'mode': 'basic', 'jev_meaning': {FULL: .9}, 'missing_reasons': {}}
    parsed = {source['source_sentence']: {'vpcs': [vpc]},
              'They lay back down.': {'vpcs': [vpc]}}
    _, audit = mccarthy_frequency.repair_target_metrics(saved, source, rule, parsed)
    assert audit['target_pv_retained'] is None
    assert audit['missing_reasons']['target_pv_retained'] == 'paraphrase_parse_uses_original_lemma'
    parsed[source['source_sentence']]['vpcs'].append(dict(vpc))
    _, audit = mccarthy_frequency.repair_target_metrics(saved, source, rule, parsed)
    assert audit['missing_reasons']['target_pv_retained'] == 'corrected_source_target_missing_or_ambiguous'
    assert vpc['lemma'] == 'lay down'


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


def test_release_stats_count_revised_pv_types(tmp_path, monkeypatch):
    from parapv.dataset import metrics_attachment
    from parapv.dataset.dataset_export import dataset_statistics
    from parapv.dataset.final_archive import FinalReplay
    from parapv.dataset.release_revision import revise

    sources = [
        {'source_id': f'source-{i}', 'target_pv_lemma': lemma, 'datasets': corpora,
         'contributions': [{'dataset': corpus} for corpus in corpora]}
        for i, (lemma, corpora) in enumerate([
            ('sit down', ['paws', 'magpie']),
            ('sit down', ['paws']),
            ('press on', ['paws']),
            ('move on', ['paws']),
            ('carry on', ['magpie']),
        ])
    ]
    rows = [{'id': i} for i in range(1, len(sources) + 1)]
    archive = FinalReplay(sources, ({}, rows, rows), {}, {}, {}, {}, [], {}, {})
    corrections = tmp_path / 'corrections.csv'
    corrections.write_text('source_id,old_lemma,new_lemma,reason\nsource-2,press on,sit down,reviewed\n')
    exclusions = tmp_path / 'exclusions.csv'
    exclusions.write_text('source_id,reason\nsource-3,no valid target\n')
    revised, _, _, _ = revise(archive, corrections, exclusions)
    statistics = dataset_statistics(revised.sources, sources)
    report = {'overall': {'sources': 4}, 'by_corpus': {'paws': {'sources': 3}, 'magpie': {'sources': 2}}}
    monkeypatch.setattr(metrics_attachment, 'headline_metrics', lambda _: {'basic': {}, 'pv_span': {}})

    stats = metrics_attachment.release_stats(statistics, report, revised.sources)

    assert 'pv_types' not in stats['dataset']
    expected = {'overall': {'pv_types': 2, 'basic': {}, 'pv_span': {}}, 'by_corpus': {
        'paws': {'pv_types': 1, 'basic': {}, 'pv_span': {}},
        'magpie': {'pv_types': 2, 'basic': {}, 'pv_span': {}},
    }}
    assert stats['metrics'] == expected


def test_project_full_archive_metrics(tmp_path, monkeypatch):
    from parapv.dataset import final_archive
    from parapv.dataset.dataset_export import write_dataset
    from parapv.dataset.metrics_attachment import load_metrics, project_details, release_stats
    from parapv.dataset.paired_export import REFERENCES

    release(tmp_path)
    sources, _ = load_release(tmp_path)
    data = [{'id': row['id'], 'source': row['source_sentence'], 'target_pv': row['target_pv'],
             **{REFERENCES[mode]: row['references'][mode]['selected_reference_sentence']
                for mode in MODES}} for row in sources]
    metadata = [row['metadata'] for row in sources]
    for row in metadata:
        row['jev_annotation']['verb_construction'] = {'confidence': None, 'probabilities': None}
    root = tmp_path / 'archive'
    original = read_json(tmp_path / 'exports/comparison-report.json')['final_dataset']
    replay = SimpleNamespace(dataset=(original, data, metadata), scoring_rows=lambda: sources)
    monkeypatch.setattr(metrics, 'load_prepared', lambda _: None)
    monkeypatch.setattr(final_archive, 'replay_final', lambda _: replay)

    class Engine:
        fingerprint = {'test': 1}

        def score(self, pairs, batch_size):
            return {text: None for pair in pairs for text in pair}, [None] * len(pairs), [None] * len(pairs)

    options = {'from_original_archive': True, 'run': True, 'model_factory': lambda _: Engine()}
    report = metrics.execute(root, **options)
    path = root / 'metrics' / report['run_id']
    assert not (root / 'exports').exists()
    dataset, provenance, metrics_report = load_metrics(path, replay)
    assert provenance['run_id'] == report['run_id']
    assert provenance['configuration'] == report['configuration']
    assert set(dataset[1][0]) == {'id', 'target_pv', 'source', 'basic', 'pv_span'}
    details = dataset[2][0]
    assert details['jev_annotation']['meaning_retainment']['pv_span'][FULL] == .69
    assert details['metrics'].keys() == {'source_sentence_form', 'basic', 'pv_span'}
    assert details['metrics']['source_sentence_form'] is None
    expected_mode = {
        'bertscore': None, 'cola_class_1_probability': None,
        'percent_modified': details['metrics']['basic']['percent_modified'],
        'target_pv_retained': None, 'target_only_edit': None, 'sentence_form': None,
    }
    assert details['metrics']['basic'] == expected_mode
    assert details['metrics']['pv_span'].keys() == expected_mode.keys()
    assert events(path / 'per-paraphrase.jsonl')[0]['missing_reasons']['cola'] == 'model_token_limit'
    exports = tmp_path / 'exports'
    release_manifest = write_dataset(exports, *dataset, facts=b'archive facts', metrics=provenance)
    (exports / 'parapv-description.md').rename(exports / 'parapv-factsheet.md')
    hashes = release_manifest['output_sha256']
    hashes['parapv-factsheet.md'] = hashes.pop('parapv-description.md')
    write_json(exports / 'comparison-report.json', {'final_dataset': release_manifest})
    normalized, _ = load_release(tmp_path)
    assert [row['metadata']['jev_annotation'] for row in normalized] == [row['jev_annotation'] for row in metadata]

    statistics = {'prepared_sources': 4, 'selected_sources': 3, 'original_records': 3,
                  'corpora': {'paws': {'selected_sources': 3}}}
    stats = release_stats(statistics, metrics_report, sources)
    expected = {'mean_percent_modified': 0, 'mean_full_meaning_preserved': .69,
                'target_pv_retained_rate': None, 'target_only_edit_rate': None,
                'target_only_edit_missing': 3, 'meaning_preserved_and_target_replaced_rate': None}
    assert stats['metrics']['overall']['pv_span'] == expected
    assert stats['metrics']['by_corpus']['paws']['pv_span'] == expected
    assert stats['metrics']['overall']['pv_types'] == stats['metrics']['by_corpus']['paws']['pv_types'] == 1
    assert stats['dataset'] == {'prepared_sources': 4, 'selected_sources': 3, 'original_records': 3,
                                'selected_sources_by_corpus': {'paws': 3}}
    manifest = write_dataset(exports, *dataset, facts=b'archive facts', metrics=provenance, stats=stats)
    write_json(exports / 'comparison-report.json', {'final_dataset': manifest})
    assert manifest['dataset_directory'] == 'final'
    assert read_json(exports / 'final/parapv-stats.json') == stats
    assert load_release(tmp_path)[0] == normalized
    write_json(exports / 'final/parapv-stats.json', {})
    with pytest.raises(ValueError, match='differs from its recorded hashes'):
        load_release(tmp_path)
    statistics['corpora']['paws']['selected_sources'] = 2
    with pytest.raises(ValueError, match='source counts differ'):
        release_stats(statistics, metrics_report, sources)

    from parapv.dataset import prepare
    from parapv.dataset.final_archive import FinalReplay
    from parapv.dataset.release_revision import revise

    monkeypatch.setattr(prepare, 'load_prepared', lambda _: None)

    archive = FinalReplay(sources, (original, data, metadata), {}, {}, {}, {}, [], {}, {})
    monkeypatch.setattr(final_archive, 'replay_final', lambda _: archive)
    correction_path = tmp_path / 'corrections.csv'
    correction_path.write_text('source_id,old_lemma,new_lemma,reason\n'
                               f"{sources[2]['source_id']},sit down,settle down,reviewed\n")
    exclusions_path = tmp_path / 'exclusions.csv'
    exclusions_path.write_text(f"source_id,reason\n{sources[1]['source_id']},no valid target\n")
    revised, binding, _, mapping = revise(archive, correction_path, exclusions_path)
    assert mapping == [{'pre_exclusion_id': old, 'post_exclusion_id': new}
                       for old, new in [(1, 1), (2, None), (3, 2)]]
    assert sources[2]['target_pv_lemma'] == 'sit down'
    downloads = []
    def configure_parser(*, download_models):
        downloads.append(download_models)
        return {'use_gpu': False}

    monkeypatch.setattr(mccarthy_frequency, 'parser_configuration', configure_parser)
    monkeypatch.setattr(mccarthy_frequency, 'reparse', lambda rows, _: {
        text: None for row in rows for text in [row['source_sentence'], *(
            pair['selected_reference_sentence'] for pair in row['references'].values())]
    })
    revised_options = dict(from_final=True, lemma_corrections=correction_path,
                           exclusions=exclusions_path, reuse_metrics_run=path)
    assert metrics.execute(root, **revised_options)['cohort']['full_sources'] == 2
    revision_report = metrics.execute(root, run=True, download_models=True, **revised_options)
    assert downloads == [True]
    revision_path = path.parent / revision_report['run_id']
    projected, revised_provenance, _ = load_metrics(revision_path, revised, revision=binding)
    assert [row['target_pv_lemma'] for row in projected[2]] == ['sit down', 'settle down']
    revised_rows = events(revision_path / 'per-paraphrase.jsonl')
    assert [(r['id'], r['source_id'], r['mode']) for r in revised_rows] == [
        (i, sources[old]['source_id'], mode) for i, old in [(1, 0), (2, 2)] for mode in MODES
    ]
    assert revised_rows[2]['missing_reasons']['target_pv_retained'] == 'unusable_source_parse'
    from parapv.tools.jev import csv_bytes

    revised_exports = root / 'exports'
    manifest = write_dataset(revised_exports, *projected, facts=b'revised',
                             metrics=revised_provenance, stats={})
    map_path = revised_exports / 'parapv-id-map.csv'
    map_path.write_bytes(csv_bytes(mapping))
    comparison_fields = ('source_id', 'source_sentence', 'target_pv', 'target_pv_lemma',
                         'datasets', 'record_ids', 'references')
    write_jsonl(revised_exports / 'prompt-comparison.jsonl',
                [{key: row[key] for key in comparison_fields} for row in revised.scoring_rows()])
    manifest['release_revision'] = {**binding, 'id_map_sha256': file_hash(map_path)}
    write_json(revised_exports / 'comparison-report.json', {'final_dataset': manifest})
    result, _ = load_release(root)
    assert [(row['id'], row['target_pv_lemma']) for row in result] == [(1, 'sit down'), (2, 'settle down')]
    assert mccarthy_frequency.execute(root)['repairs']['changed_sources'] == 0
    manifest['release_revision']['id_map_directory'] = 'final'
    write_json(revised_exports / 'comparison-report.json', {'final_dataset': manifest})
    with pytest.raises(FileNotFoundError, match='final/parapv-id-map.csv'):
        load_release(root)
    final_map = map_path.rename(revised_exports / 'final' / map_path.name)
    assert load_release(root)[0] == result
    assert mccarthy_frequency.execute(root)['repairs']['changed_sources'] == 0
    final_map.write_text('corrupt')
    with pytest.raises(ValueError, match='ID map differs'):
        load_release(root)

    with pytest.raises(ValueError, match='release decisions differ'):
        load_metrics(revision_path, revised)
    exclusions_path.write_text(f"source_id,reason\n{sources[2]['source_id']},overlap\n")
    with pytest.raises(ValueError, match='both corrected and excluded'):
        revise(archive, correction_path, exclusions_path)
    exclusions_path.write_text(f"source_id,reason\n{sources[1]['source_id']},duplicate\n"
                               f"{sources[1]['source_id']},duplicate\n")
    with pytest.raises(ValueError, match='duplicate release decision'):
        revise(archive, correction_path, exclusions_path)
    exclusions_path.write_text('source_id,reason\n')
    correction_path.write_text('source_id,old_lemma,new_lemma,reason\n'
                               f"{sources[2]['source_id']},wrong lemma,settle down,stale\n")
    with pytest.raises(ValueError, match='stale or invalid'):
        revise(archive, correction_path, exclusions_path)
    monkeypatch.setattr(final_archive, 'replay_final', lambda _: replay)

    probabilities = metadata[0]['jev_annotation']['meaning_retainment']['basic_probabilities']
    probabilities[FULL] = .1
    with pytest.raises(ValueError, match='scoring inputs'):
        load_metrics(path, replay)
    probabilities[FULL] = .70
    smoke = metrics.execute(root, limit=1, **options)
    with pytest.raises(ValueError, match='completed full metrics run'):
        load_metrics(path.parent / smoke['run_id'], replay)

    rows = events(path / 'per-paraphrase.jsonl')
    by_key = {(row['id'], row['mode']): row for row in rows}
    rows[1]['missing_reasons']['source_sentence_form'] = 'different'
    with pytest.raises(ValueError, match='disagree on source sentence form or missing reason'):
        project_details(sources, by_key)
    write_jsonl(path / 'per-paraphrase.jsonl', rows[:-1])
    report['output_sha256']['per-paraphrase.jsonl'] = file_hash(path / 'per-paraphrase.jsonl')
    write_json(path / 'summary.json', report)
    with pytest.raises(ValueError, match='ID and mode coverage'):
        load_metrics(path, replay)
    (path / 'report.md').write_text('corrupt', encoding='utf-8')
    with pytest.raises(ValueError, match='invalid completed metrics publication'):
        load_metrics(path, replay)
