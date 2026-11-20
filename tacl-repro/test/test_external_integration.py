"""External integration fixtures; no original-corpus scan or real model calls."""
import copy
import json
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

REPRO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPRO / 'src'))
from contribution_merge import merge_contributions
from existing_references import execute_validation, materialize_validation_run
from external_prepare import prepare_external, read_candidates, record_id
from integration_io import write_jsonl
from paws_judge import JevJudge, read_jsonl, source_file_sha256
from source_references import read_sources


def candidate(corpus='paraamr', identifier=1, *, reverse=False, split=None):
    row = {'src_set': 'paraamr_small' if corpus == 'paraamr' else 'parasci_acl',
           'src_split': split or ('all' if corpus == 'paraamr' else 'train'),
           'src_id': identifier * 3, 'source_line': identifier,
           'sentence1': 'They gave it up .', 'sentence2': 'ORIGINAL corpus paraphrase.',
           'pv': 'give up', 'sentence1_vpcs': ['give up'], 'sentence2_vpcs': []}
    if corpus == 'paraamr':
        row.update(paraphrase_index=2, perplexity=12.5)
    if reverse:
        row['sentence1'], row['sentence2'] = row['sentence2'], row['sentence1']
        row['sentence1_vpcs'], row['sentence2_vpcs'] = row['sentence2_vpcs'], row['sentence1_vpcs']
    return row


def document(text, pairs=((1, 3, 'give'),)):
    matches = list(re.finditer(r'\S+', text))
    words = [NS(id=i + 1, text=m[0], lemma=m[0].lower(), upos='X', head=0, deprel='dep')
             for i, m in enumerate(matches)]
    for head, particle, lemma in pairs:
        words[head].upos = 'VERB'
        words[head].lemma = lemma
        words[particle].deprel = 'compound:prt'
        words[particle].head = head + 1
    tokens = [NS(start_char=m.start(), end_char=m.end(), words=[word]) for m, word in zip(matches, words)]
    return NS(sentences=[NS(words=words, tokens=tokens)])


class Parser:
    def __init__(self, documents):
        self.documents, self.calls = documents, []

    def bulk_process(self, texts):
        self.calls.append(list(texts))
        return [self.documents[text] for text in texts]


def fixture(tmp_path, corpus='paraamr', rows=None):
    path, output = tmp_path / 'candidates.jsonl', tmp_path / 'prepared'
    write_jsonl(path, rows if rows is not None else [candidate(corpus)])
    parser = Parser({'They gave it up .': document('They gave it up .')})
    return path, output, parser


def prepare(path, output, parser, corpus='paraamr', **kwargs):
    return prepare_external(path, output, corpus=corpus, parser_config={'model': 'fixture'},
                            pipeline_factory=lambda: parser, **kwargs)


def test_paraamr_keeps_chosen_pair_exact_text_surface_lemma_and_provenance(tmp_path):
    path, output, parser = fixture(tmp_path)
    evidence = tmp_path / 'paraamr-manifest.json'
    evidence.write_text(json.dumps({'lowest_perplexity_per_source': True, 'input_sha256': 'previous'}))
    before = source_file_sha256(path)
    report = prepare(path, output, parser, evidence_paths=[evidence])
    assert report['prepared_count'] == 1 and report['reversed_pairs'] == 0
    row = read_sources(output / 'sources.jsonl')[0]
    assert row['record_id'] == 'paraamr:paraamr_small:all:1'
    assert row['source_sentence'] == 'They gave it up .'
    assert (row['target_pv'], row['target_pv_lemma']) == ('gave up', 'give up')
    assert row['reference_sentence'] == candidate()['sentence2']
    assert row['provenance']['annotation'] == candidate()
    assert row['provenance']['curation_evidence'][0]['manifest']['lowest_perplexity_per_source']
    assert row['provenance']['selection']['head_span'] == [5, 9]
    assert row['provenance']['selection']['particle_span'] == [13, 15]
    assert row['provenance']['orientation'] == {'source': 'sentence1', 'reference': 'sentence2'}
    assert before == source_file_sha256(path)
    manifest = json.loads((output / 'manifest.json').read_text())
    for name, sha256 in manifest['outputs_sha256'].items():
        assert source_file_sha256(output / name) == sha256
    prepare(path, output, None, evidence_paths=[evidence])
    assert parser.calls == [['They gave it up .']]


def test_all_parasci_subsets_splits_and_both_directions_are_preserved(tmp_path):
    rows = []
    for subset in ('parasci_acl', 'parasci_arxiv'):
        for split in ('train', 'val', 'test'):
            rows.extend([{**candidate('parasci', i, reverse=i == 2, split=split), 'src_set': subset}
                         for i in (1, 2)])
    path, output, parser = fixture(tmp_path, 'parasci', rows)
    report = prepare(path, output, parser, 'parasci')
    assert report['prepared_count'] == 12 and report['reversed_pairs'] == 6
    prepared = read_sources(output / 'sources.jsonl')
    assert len({row['record_id'] for row in prepared}) == 12
    assert len(parser.calls) == 1 and len(parser.calls[0]) == 1
    assert all(row['source_sentence'] == 'They gave it up .' for row in prepared)
    assert all(row['reference_sentence'] == 'ORIGINAL corpus paraphrase.' for row in prepared)
    reversed_row = next(row for row in prepared if row['record_id'].endswith(':2'))
    assert reversed_row['provenance']['orientation'] == {'source': 'sentence2', 'reference': 'sentence1'}
    assert reversed_row['provenance']['annotation']['sentence1'] == 'ORIGINAL corpus paraphrase.'


@pytest.mark.parametrize('field,value,error', [
    ('src_set', 'parasci_acl', 'source set'), ('src_split', 'train', 'released split'),
    ('src_id', True, 'src_id'), ('source_line', 0, 'source_line'),
    ('paraphrase_index', None, 'paraphrase_index'), ('perplexity', float('nan'), 'perplexity'),
    ('perplexity', True, 'perplexity'), ('sentence1', '', 'sentence1'),
    ('sentence1_vpcs', 'give up', 'sentence1_vpcs'),
])
def test_malformed_candidates_rejected(tmp_path, field, value, error):
    row = candidate()
    row[field] = value
    path, _, _ = fixture(tmp_path, rows=[row])
    with pytest.raises(ValueError, match=error):
        read_candidates(path, 'paraamr')


def test_paraamr_reference_only_and_multiple_pairs_per_source_rejected(tmp_path):
    path, _, _ = fixture(tmp_path, rows=[candidate(reverse=True)])
    with pytest.raises(ValueError, match='original source'):
        read_candidates(path, 'paraamr')
    rows = [candidate(), {**candidate(), 'src_id': 99, 'perplexity': 8.0}]
    write_jsonl(path, rows)
    with pytest.raises(ValueError, match='duplicate source record'):
        read_candidates(path, 'paraamr')


def test_saved_target_must_exist_and_shared_pvs_are_rejected(tmp_path):
    path, _, _ = fixture(tmp_path, 'parasci')
    row = candidate('parasci')
    row['sentence1_vpcs'] = []
    write_jsonl(path, [row])
    with pytest.raises(ValueError, match='missing from both'):
        read_candidates(path, 'parasci')
    row['sentence1_vpcs'] = row['sentence2_vpcs'] = ['give up']
    write_jsonl(path, [row])
    with pytest.raises(ValueError, match='no-shared-PV'):
        read_candidates(path, 'parasci')


def test_duplicate_texts_remain_separate_records_and_first_matching_target_is_selected(tmp_path):
    text = 'They gave it up and gave it up .'
    rows = [{**candidate(identifier=i), 'sentence1': text} for i in (1, 2)]
    path, output, _ = fixture(tmp_path, rows=rows)
    parser = Parser({text: document(text, [(5, 7, 'give'), (1, 3, 'give')])})
    prepare(path, output, parser)
    prepared = read_sources(output / 'sources.jsonl')
    assert len(prepared) == 2 and len(parser.calls[0]) == 1
    assert all(row['provenance']['selection']['head_span'] == [5, 9] for row in prepared)


def test_missing_saved_target_stops_without_silently_dropping_records(tmp_path):
    path, output, _ = fixture(tmp_path)
    parser = Parser({'They gave it up .': document('They gave it up .', [])})
    with pytest.raises(ValueError, match='no sources published'):
        prepare(path, output, parser)
    assert not (output / 'sources.jsonl').exists()
    assert json.loads((output / 'coverage.json').read_text())['status_counts'] == {'saved_target_not_detected': 1}


def test_ambiguous_spans_stop_without_guessing(tmp_path):
    path, output, _ = fixture(tmp_path)
    doc = document('They gave it up .')
    doc.sentences[0].tokens[1].end_char = 8
    parser = Parser({'They gave it up .': doc})
    with pytest.raises(ValueError, match='no sources published'):
        prepare(path, output, parser)
    assert json.loads((output / 'coverage.json').read_text())['status_counts'] == {'ambiguous_span_mapping': 1}


def test_parser_errors_are_cached_and_explicitly_retryable(tmp_path):
    path, output, _ = fixture(tmp_path)
    class Broken:
        def bulk_process(self, texts):
            raise RuntimeError('offline fixture')
    with pytest.raises(ValueError, match='no sources published'):
        prepare(path, output, Broken())
    with pytest.raises(ValueError, match='no sources published'):
        prepare(path, output, None)
    parser = Parser({'They gave it up .': document('They gave it up .')})
    report = prepare(path, output, parser, retry_failures=True)
    assert report['prepared_count'] == 1 and len(parser.calls) == 1


def test_interrupted_preparation_resumes_committed_sentences(tmp_path):
    text = 'They gave it up again .'
    path, output, _ = fixture(tmp_path, rows=[candidate(), {**candidate(identifier=2), 'sentence1': text}])
    class Interrupted:
        def bulk_process(self, texts):
            if text in texts:
                raise KeyboardInterrupt()
            return [document(t) for t in texts]
    with pytest.raises(KeyboardInterrupt):
        prepare(path, output, Interrupted(), batch_size=1)
    parser = Parser({text: document(text)})
    report = prepare(path, output, parser, batch_size=1)
    assert report['prepared_count'] == 2 and parser.calls == [[text]]


@pytest.mark.parametrize('changed', ['input', 'evidence', 'parser'])
def test_configuration_bound_resume_rejects_changed_inputs_or_parser(tmp_path, changed):
    path, output, parser = fixture(tmp_path)
    evidence = tmp_path / 'manifest.json'
    evidence.write_text('{}')
    prepare(path, output, parser, evidence_paths=[evidence])
    if changed == 'input':
        path.write_text(path.read_text() + '\n')
    elif changed == 'evidence':
        evidence.write_text('{"changed": true}')
    config = {'model': 'different' if changed == 'parser' else 'fixture'}
    with pytest.raises(ValueError, match='incompatible resume'):
        prepare_external(path, output, corpus='paraamr', parser_config=config,
                          pipeline_factory=lambda: pytest.fail('must reject before parsing'), evidence_paths=[evidence])


def test_output_protection_and_empty_input(tmp_path):
    path = tmp_path / 'sources.jsonl'
    write_jsonl(path, [candidate()])
    with pytest.raises(ValueError, match='overwrite inputs'):
        prepare(path, tmp_path, None)
    write_jsonl(path, [])
    report = prepare(path, tmp_path / 'empty', None)
    assert report['prepared_count'] == 0
    assert read_sources(tmp_path / 'empty/sources.jsonl') == []


@pytest.mark.parametrize('corpus', ['paraamr', 'parasci'])
def test_existing_reference_validation_and_materialization_preserve_corpus_pairs(tmp_path, corpus):
    path, output, parser = fixture(tmp_path, corpus, [candidate(corpus, reverse=corpus == 'parasci')])
    prepare(path, output, parser, corpus)
    sources, run = output / 'sources.jsonl', tmp_path / 'run'
    result = execute_validation(sources, run, judge_factory=lambda: pytest.fail('preview'))
    assert result['network_calls'] == 0 and not run.exists()
    class Judge:
        model, endpoint = JevJudge.model, JevJudge.endpoint
        def judge(self, row, **kwargs):
            assert row['reference_sentence'] == 'ORIGINAL corpus paraphrase.'
            assert set(row) == {'record_id', 'source_sentence', 'reference_sentence', 'target_pv', 'target_pv_lemma'}
            return {'meaning_preserved': {'value': True}, 'reference_usable': {'value': True},
                    'pv_handling': {'value': 'retained'}, 'uncalibrated_confidence': .8}
    execute_validation(sources, run, run=True, judge_factory=Judge)
    final, unresolved = tmp_path / 'final.jsonl', tmp_path / 'unresolved.jsonl'
    materialize_validation_run(sources, run, final, unresolved)
    row = read_jsonl(final)[0]
    assert row['final_source'] == 'original'
    assert row['original_reference_sentence'] == row['selected_reference_sentence'] == 'ORIGINAL corpus paraphrase.'
    assert row['repair_attempt'] is None and row['reference_generation_attempt'] is None
    assert row['generation_model'] is None
    assert row['provenance']['annotation'] == candidate(corpus, reverse=corpus == 'parasci')
    assert not read_jsonl(unresolved)
    prior = {**copy.deepcopy(row), 'parent_record_id': 'paws:1', 'dataset_source': 'paws'}
    merged, report = merge_contributions([('paws', [prior]), (corpus, [row])])
    assert len(merged) == 2 and report['overlap_pairs'][0]['exact_source_sentences'] == 1
    assert next(r for r in merged if r['dataset_source'] == 'paws') == prior


def test_cli_preview_uses_paraamr_lowest_perplexity_and_all_parasci(tmp_path):
    scan = tmp_path / 'scan'
    amr = scan / 'source-only/lowest-perplexity/paraamr-pvs.jsonl'
    sci = scan / 'parasci-pvs.jsonl'
    write_jsonl(amr, [candidate()])
    write_jsonl(sci, [candidate('parasci'), candidate('parasci', 2, reverse=True)])
    # A source-only ParaSCI subset must not accidentally become the input.
    write_jsonl(scan / 'source-only/parasci-pvs.jsonl', [])
    out = tmp_path / 'out'
    script = REPRO / '7-dataset-integration/prepare-external.py'
    result = subprocess.run([sys.executable, str(script), '--preview', '--scan-dir', str(scan),
                             '--out-root', str(out)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert '"candidate_source_count": 1' in result.stdout
    assert '"candidate_source_count": 2' in result.stdout
    assert '"reversed_pairs": 1' in result.stdout
    assert '"parser_calls": 0' in result.stdout and not out.exists()
    result = subprocess.run([sys.executable, str(script), '--input', str(amr)], capture_output=True, text=True)
    assert result.returncode != 0 and 'single --corpus' in result.stderr
