"""Small synthetic Tu & Roth fixtures; no corpus scan, parser, or paid calls."""
import copy
import io
import json
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from contribution_merge import bnc_identifiers, merge_contributions
from integration_io import write_jsonl
from paws_judge import JevJudge, read_jsonl, source_file_sha256
from source_references import execute_generation, materialize_run, read_sources
from tu_roth_prepare import ANNOTATION_FILES, fetch_annotations, prepare_tu_roth


def source(identifier='positive', label='m', sentence='  They did good.  ', target='did good', lemma='do good'):
    start = sentence.index(target)
    return {'ref_id': 'PVC', 'dataset_id': 'PVC', 'id': identifier, 'label': label,
            'context': sentence, 'pme': target, 'position': [start, start + len(target)],
            'additional_information': json.dumps({
                'lemma': lemma, 'BNC': f'A/AB/ABC.xml/{1 if label == "m" else 2}',
                'confidence': .1, 'confidenceScore': .2, 'mscore': .3,
                'context': {'previousSentence': 'Private context.', 'nextSentence': 'More context.'},
                'five_folds': ['test', 'train'], 'extra': {'preserve': True}})}


def fixtures(tmp_path, rows=None):
    rows = rows if rows is not None else [source(), source('negative', 'l')]
    input_path, annotations = tmp_path / 'input.jsonl', tmp_path / 'annotations'
    write_jsonl(input_path, rows)
    annotations.mkdir()
    for name in ANNOTATION_FILES:
        write_jsonl(annotations / name, [])
    ann = []
    for row in rows:
        info = json.loads(row['additional_information'])
        ann.append({'bnc_id': info['BNC'], 'span_text': info['lemma'],
                    'label': 'true' if row['label'] == 'm' else 'false'})
    write_jsonl(annotations / ANNOTATION_FILES[0], ann)
    expected = {'total': len(rows), 'positive': sum(row['label'] == 'm' for row in rows),
                'negative': sum(row['label'] == 'l' for row in rows),
                'expression_types': len({json.loads(row['additional_information'])['lemma'] for row in rows})}
    return input_path, annotations, tmp_path / 'prepared', expected


def prepare(paths):
    return prepare_tu_roth(*paths[:3], expected_counts=paths[3])


def test_prepare_preserves_exact_targets_text_metadata_and_negative_ids(tmp_path):
    paths = fixtures(tmp_path)
    before = source_file_sha256(paths[0])
    report = prepare(paths)
    rows = read_sources(paths[2] / 'sources.jsonl')
    assert len(rows) == 1 and report['positive'] == report['negative'] == 1
    row = rows[0]
    assert row['record_id'] == 'tu_roth_2012:all:positive'
    assert row['dataset_source'] == 'tu_roth_2012'
    assert (row['source_sentence'], row['target_pv'], row['target_pv_lemma']) == (
        '  They did good.  ', 'did good', 'do good')
    assert row['provenance']['annotation'] == source()
    assert row['provenance']['additional_information'] == json.loads(source()['additional_information'])
    assert row['provenance']['lexcomp']['file'] == 'ids_train.jsonl'
    assert bnc_identifiers(row) == {('ABC', '1')}
    assert 'split' not in row and ':all:' in row['record_id']
    excluded = read_jsonl(paths[2] / 'excluded-negatives.jsonl')
    assert [r['ubmi_id'] for r in excluded] == ['negative']
    assert excluded[0]['provenance']['annotation']['label'] == 'l'
    manifest = json.loads((paths[2] / 'manifest.json').read_text())
    assert manifest['configuration']['input_sha256'] == before == source_file_sha256(paths[0])
    for name, sha256 in manifest['outputs_sha256'].items():
        assert source_file_sha256(paths[2] / name) == sha256
    old = (paths[2] / 'sources.jsonl').read_bytes()
    prepare(paths)
    assert old == (paths[2] / 'sources.jsonl').read_bytes()


@pytest.mark.parametrize('sentence,target,lemma', [
    ('They get it on.', 'get it on', 'get it on'),
    ('They put up with it.', 'put up with', 'put up with'),
    ('Café workers did good.', 'did good', 'do good'),
])
def test_broader_expressions_and_unicode_need_no_parser(tmp_path, sentence, target, lemma):
    paths = fixtures(tmp_path, [source(sentence=sentence, target=target, lemma=lemma)])
    prepare(paths)
    row = read_sources(paths[2] / 'sources.jsonl')[0]
    assert row['target_pv'] == target and row['target_pv_lemma'] == lemma
    assert row['source_sentence'] == sentence


@pytest.mark.parametrize('field,value,error', [
    ('position', [-1, 2], 'bounds'), ('position', [0, 999], 'bounds'),
    ('position', [2, 2], 'bounds'), ('position', [False, 2], 'bounds'),
    ('position', [2], 'bounds'), ('position', [0, 3], '!= pme'),
    ('pme', '', 'pme'), ('label', 'unknown', 'label'), ('id', '', 'id'),
    ('context', None, 'context'), ('dataset_id', 'other', 'PVC'),
    ('additional_information', '{broken', 'additional_information'),
    ('additional_information', '[]', 'decode to an object'),
    ('additional_information', '{"BNC":"A/AB/ABC.xml/1"}', 'lemma'),
    ('additional_information', '{"lemma":"do good"}', 'BNC'),
])
def test_invalid_sources_stop_without_export(tmp_path, field, value, error):
    paths = fixtures(tmp_path)
    rows = read_jsonl(paths[0])
    # Validate every imported record, including excluded negatives.
    rows[1][field] = value
    write_jsonl(paths[0], rows)
    with pytest.raises(ValueError, match=error):
        prepare(paths)
    assert not (paths[2] / 'sources.jsonl').exists()


def test_duplicate_ids_rejected(tmp_path):
    paths = fixtures(tmp_path, [source(), source()])
    with pytest.raises(ValueError, match='duplicate UBMI ID'):
        prepare(paths)


@pytest.mark.parametrize('change', ['bnc', 'lemma', 'label', 'missing', 'extra'])
def test_annotation_mismatch_reported_and_no_sources_written(tmp_path, change):
    paths = fixtures(tmp_path)
    ann_path = paths[1] / ANNOTATION_FILES[0]
    rows = read_jsonl(ann_path)
    if change in {'bnc', 'lemma', 'label'}:
        field = {'bnc': 'bnc_id', 'lemma': 'span_text', 'label': 'label'}[change]
        rows[0][field] = 'false' if change == 'label' else 'different'
    elif change == 'missing':
        rows.pop()
    else:
        rows.append(copy.deepcopy(rows[0]))
    write_jsonl(ann_path, rows)
    with pytest.raises(ValueError, match='cross-check or release counts failed'):
        prepare(paths)
    report = json.loads((paths[2] / 'cross-check.json').read_text())
    assert not report['success']
    assert report['missing_or_mismatched_ubmi'] or report['unmatched_lexcomp']
    assert not (paths[2] / 'sources.jsonl').exists()
    assert not (paths[2] / 'manifest.json').exists()


def test_crosscheck_preserves_multiplicity_and_only_retains_splits_as_provenance(tmp_path):
    rows = [source('second'), source('first')]
    paths = fixtures(tmp_path, rows)
    ann_path = paths[1] / ANNOTATION_FILES[0]
    ann = read_jsonl(ann_path)
    write_jsonl(ann_path, ann[:1])
    write_jsonl(paths[1] / ANNOTATION_FILES[2], ann[1:])
    prepare(paths)
    prepared = read_sources(paths[2] / 'sources.jsonl')
    assert [r['record_id'] for r in prepared] == ['tu_roth_2012:all:first', 'tu_roth_2012:all:second']
    assert [r['provenance']['lexcomp']['file'] for r in prepared] == ['ids_train.jsonl', 'ids_test.jsonl']


def test_default_release_counts_reject_a_subset(tmp_path):
    paths = fixtures(tmp_path)
    with pytest.raises(ValueError, match='release counts failed'):
        prepare_tu_roth(*paths[:3])
    assert not (paths[2] / 'sources.jsonl').exists()
    assert not json.loads((paths[2] / 'coverage.json').read_text())['counts_match']


@pytest.mark.parametrize('which', ['source', 'annotation'])
def test_changed_inputs_reject_reusing_prepared_directory(tmp_path, which):
    paths = fixtures(tmp_path)
    prepare(paths)
    file = paths[0] if which == 'source' else paths[1] / ANNOTATION_FILES[0]
    file.write_text(file.read_text() + '\n')
    with pytest.raises(ValueError, match='incompatible resume'):
        prepare(paths)


def test_preparation_cannot_overwrite_input(tmp_path):
    paths = fixtures(tmp_path)
    input_path = tmp_path / 'sources.jsonl'
    input_path.write_bytes(paths[0].read_bytes())
    with pytest.raises(ValueError, match='overwrite inputs'):
        prepare_tu_roth(input_path, paths[1], tmp_path, expected_counts=paths[3])


def test_missing_or_malformed_annotations_stop_preparation(tmp_path):
    paths = fixtures(tmp_path)
    (paths[1] / ANNOTATION_FILES[2]).unlink()
    with pytest.raises(FileNotFoundError):
        prepare(paths)
    assert not paths[2].exists()
    write_jsonl(paths[1] / ANNOTATION_FILES[2], [{'bnc_id': 'B', 'span_text': 'do good', 'label': True}])
    with pytest.raises(ValueError, match='string true or false'):
        prepare(paths)


def test_fetch_is_explicit_cached_hashed_and_not_repeated(tmp_path):
    calls = []
    content = json.dumps({'bnc_id': 'A/AB/ABC.xml/1', 'span_text': 'do good', 'label': 'true'}) + '\n'
    def opener(url, **kwargs):
        calls.append(url)
        return io.BytesIO(content.encode())
    cache = tmp_path / 'cache'
    manifest = fetch_annotations(cache, opener=opener)
    assert len(calls) == 3
    assert fetch_annotations(cache, opener=lambda *_a, **_k: pytest.fail('cached')) == manifest
    for name in ANNOTATION_FILES:
        assert manifest['files'][name]['sha256'] == source_file_sha256(cache / name)
    (cache / ANNOTATION_FILES[0]).write_text('changed')
    with pytest.raises(ValueError, match='cache hash mismatch'):
        fetch_annotations(cache, opener=opener)
    assert len(calls) == 3


def test_failed_fetch_never_publishes_partial_annotations(tmp_path):
    def opener(url, **kwargs):
        if 'val' in url:
            raise OSError('offline')
        return io.BytesIO(b'{"bnc_id":"A","span_text":"give up","label":"true"}\n')
    cache = tmp_path / 'cache'
    with pytest.raises(OSError, match='offline'):
        fetch_annotations(cache, opener=opener)
    assert not any((cache / name).exists() for name in ANNOTATION_FILES)
    write_jsonl(cache / ANNOTATION_FILES[0], [])
    with pytest.raises(ValueError, match='incomplete/unmanifested'):
        fetch_annotations(cache, opener=lambda *_a, **_k: pytest.fail())


def test_prepared_sources_use_shared_generation_materialization_and_merge(tmp_path):
    paths = fixtures(tmp_path, [source('a'), source('b')])
    prepare(paths)
    path, run = paths[2] / 'sources.jsonl', tmp_path / 'run'
    preview = execute_generation(path, run, judge_factory=lambda: pytest.fail('preview'),
                                 generator=lambda *_: pytest.fail('preview'))
    assert preview['network_calls'] == 0 and not run.exists()
    calls = []
    class Judge:
        model, endpoint = JevJudge.model, JevJudge.endpoint
        def judge(self, row, **kwargs):
            calls.append(row)
            assert set(row) == {'record_id', 'source_sentence', 'reference_sentence', 'target_pv', 'target_pv_lemma'}
            return {'meaning_preserved': {'value': True}, 'reference_usable': {'value': True},
                    'pv_handling': {'value': 'head_only'}, 'uncalibrated_confidence': .6,
                    'derived_decision': {'task_eligible': False}}
    def generate(*args):
        assert args == ('gpt-6.1-terra', '  They did good.  ', 'none')
        return 'They helped.', 'response', {'tokens': 5}
    execute_generation(path, run, run=True, limit=1, judge_factory=Judge, generator=generate)
    final_path, unresolved = tmp_path / 'final.jsonl', tmp_path / 'unresolved.jsonl'
    materialize_run(path, run, final_path, unresolved)
    rows = read_jsonl(final_path)
    row = rows[0]
    assert row['final_source'] == 'generated_reference'
    assert row['original_reference_sentence'] is None and row['repair_attempt'] is None
    assert row['reference_generation_attempt'] == 1 and row['review_flag'] is True
    assert row['provenance'] == read_sources(path)[0]['provenance']
    assert len(read_jsonl(unresolved)) == 1 and len(calls) == 1
    other = {**row, 'parent_record_id': 'paws:1', 'dataset_source': 'paws'}
    merged, report = merge_contributions([('tu_roth_2012', rows), ('paws', [other])])
    assert len(merged) == 2 and report['overlap_pairs'][0]['bnc_identifiers'] == 1
    assert report['overlap_pairs'][0]['exact_source_sentences'] == 1


def test_cli_help_and_offline_fixture_validation(tmp_path):
    script = Path(__file__).resolve().parents[1] / '7-dataset-integration' / 'prepare-tu-roth.py'
    help_result = subprocess.run([sys.executable, str(script), '--help'], capture_output=True, text=True)
    assert help_result.returncode == 0 and '--fetch-annotations' in help_result.stdout
    paths = fixtures(tmp_path)
    result = subprocess.run([sys.executable, str(script), '--input', str(paths[0]),
                             '--annotations-dir', str(paths[1]), '--out-dir', str(paths[2])],
                            capture_output=True, text=True)
    assert result.returncode == 1 and 'release counts failed' in result.stderr
    assert not (paths[2] / 'sources.jsonl').exists()
