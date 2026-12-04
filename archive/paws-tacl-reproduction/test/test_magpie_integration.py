from __future__ import annotations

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
from contribution_merge import bnc_identifiers, merge_contributions, merge_files
from integration_io import read_events, write_jsonl
from magpie_prepare import covered, prepare_magpie, read_annotations, select_annotation
from paws_judge import JevJudge, read_jsonl
from pv_parsing import extract_sentence_vpc_details, extract_sentence_vpc_spans
from source_references import (execute_generation, materialize_run, materialize_sources,
                               read_sources, run_configuration)


def annotation(text='They gave it up .', *, identifier=1, label='i', offsets=None):
    return {'id': identifier, 'context': ['before', 'other', text, 'after', 'last'],
            'idiom': 'give up the ghost', 'label': label,
            'offsets': offsets if offsets is not None else [[5, 9], [13, 15]],
            'split': 'training', 'confidence': .9, 'document_id': 'ABC', 'sentence_no': '42',
            'genre': 'fiction', 'variant_type': 'modified', 'judgment_count': 3,
            'label_distribution': {'i': .9, 'l': .1}, 'non_standard_usage_explanations': []}


def releases(tmp_path, rows):
    random, typebased = tmp_path / 'random.jsonl', tmp_path / 'typebased.jsonl'
    write_jsonl(random, rows)
    write_jsonl(typebased, [{**row, 'split': 'test'} for row in reversed(rows)])
    return random, typebased


def document(text, pairs):
    """pairs: (head index, particle index, head lemma); indices are zero-based."""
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


def test_releases_use_context_two_and_preserve_annotations_and_both_splits(tmp_path):
    row = annotation(offsets=[[13, 15], [5, 8], [7, 9]])
    random, typebased = releases(tmp_path, [row, annotation(identifier=2, label='l')])
    items = read_annotations(random, typebased)
    assert items[0]['annotation'] == row
    assert items[0]['released_splits'] == {'random': 'training', 'typebased': 'test'}
    parse = {'status': 'ok', 'candidates': extract_sentence_vpc_spans(
        document(row['context'][2], [(1, 3, 'give')]), row['context'][2])}
    source, diagnostic = select_annotation(items[0], parse)
    assert diagnostic['status'] == 'selected'
    assert source['source_sentence'] == row['context'][2]
    assert source['record_id'] == 'magpie:all:1'
    assert source['target_pv'] == 'gave up' and source['target_pv_lemma'] == 'give up'
    assert source['provenance']['annotation'] == row
    assert source['provenance']['sense_label_scope'] == 'whole_annotated_expression'
    assert 'label' not in source


@pytest.mark.parametrize('offsets', [[], [[-1, 3]], [[5, 100]], [[5, 5]], [[9, 5]],
                                    [[True, 5]], [[1.5, 3]], [[1, 2, 3]]])
def test_invalid_ranges(tmp_path, offsets):
    paths = releases(tmp_path, [annotation(offsets=offsets)])
    with pytest.raises(ValueError, match='offsets|range'):
        read_annotations(*paths)


def test_duplicate_mismatched_ids_content_and_empty_source(tmp_path):
    row = annotation()
    paths = releases(tmp_path, [row, row])
    with pytest.raises(ValueError, match='duplicate'):
        read_annotations(*paths)
    paths = releases(tmp_path, [row])
    write_jsonl(paths[1], [{**row, 'confidence': .8}])
    with pytest.raises(ValueError, match='content mismatch'):
        read_annotations(*paths)
    write_jsonl(paths[1], [{**row, 'id': 99}])
    with pytest.raises(ValueError, match='different annotation IDs'):
        read_annotations(*paths)
    row['context'][2] = ' '
    paths = releases(tmp_path, [row])
    with pytest.raises(ValueError, match=r'context\[2\]'):
        read_annotations(*paths)


def test_covered_union_does_not_use_outer_bounding_box():
    assert covered([2, 8], [[6, 9], [2, 5], [4, 7]])
    assert covered([2, 8], [[5, 8], [2, 5]])
    assert not covered([2, 8], [[2, 4], [5, 9]])
    assert not covered(None, [[0, 10]])


def test_select_get_down_excludes_brought_up_and_bounding_gap():
    text = 'They brought up how to get down to work .'
    doc = document(text, [(1, 2, 'bring'), (5, 6, 'get')])
    spans = extract_sentence_vpc_spans(doc, text)
    row = annotation(text, offsets=[spans[1]['head_span'], spans[1]['particle_span']])
    row['idiom'] = 'get down to work'
    source, diag = select_annotation({'annotation': row, 'released_splits': {}},
                                     {'status': 'ok', 'candidates': spans})
    assert source['target_pv_lemma'] == 'get down'
    assert len(diag['qualifying_candidates']) == 1
    row['offsets'] = [[0, 4], [len(text)-1, len(text)]]
    source, diag = select_annotation({'annotation': row, 'released_splits': {}},
                                     {'status': 'ok', 'candidates': spans})
    assert source is None and diag['status'] == 'detected_pv_outside_annotations'


def test_repeated_words_and_deterministic_first_head_not_dependency_order():
    text = 'gave gave up up'
    doc = document(text, [(0, 3, 'give'), (1, 2, 'give')])
    spans = extract_sentence_vpc_spans(doc, text)
    assert spans[0]['head_span'] == [5, 9]
    assert spans[1]['particle_span'] == [13, 15]
    row = annotation(text, offsets=[[0, len(text)]])
    source, diag = select_annotation({'annotation': row, 'released_splits': {}},
                                     {'status': 'ok', 'candidates': spans})
    assert len(diag['qualifying_candidates']) == 2
    assert source['provenance']['selection']['head_span'] == [0, 4]
    assert source['provenance']['selection']['particle_span'] == [13, 15]
    # The preexisting PAWS helper keeps its output and dependency ordering.
    assert extract_sentence_vpc_details(doc) == [
        {'lemma': 'give up', 'surface': 'gave up', 'head_token_index': 1, 'particle_token_index': 2},
        {'lemma': 'give up', 'surface': 'gave up', 'head_token_index': 0, 'particle_token_index': 3}]


def test_multi_sentence_and_multiword_token_mapping():
    text = 'They left . They gave up .'
    doc = document(text, [])
    first, second = copy.deepcopy(doc.sentences[0]), copy.deepcopy(doc.sentences[0])
    first.words, first.tokens = first.words[:3], first.tokens[:3]
    second.words, second.tokens = second.words[3:], second.tokens[3:]
    for index, word in enumerate(second.words):
        word.id = index + 1
    second.words[1].upos, second.words[1].lemma = 'AUX', 'give'
    second.words[2].deprel, second.words[2].head = 'compound:prt', 2
    doc.sentences = [first, second]
    pv = extract_sentence_vpc_spans(doc, text)[0]
    assert pv['sentence_index'] == 1 and pv['head_token_index'] == 4
    assert pv['head_span'] == [17, 21]
    # A fused token cannot lend its full span to each of its words.
    second.tokens[1:3] = [NS(start_char=17, end_char=24, words=second.words[1:3])]
    assert extract_sentence_vpc_spans(doc, text)[0]['span_mapping_error']
    for word, span in zip(second.words[1:3], ([17, 21], [22, 24])):
        word.start_char, word.end_char = span
    assert extract_sentence_vpc_spans(doc, text)[0]['span_mapping_error'] is None


def test_prepare_cache_unique_sentences_both_labels_diagnostics_and_changed_inputs(tmp_path):
    rows = [annotation(), annotation(identifier=2, label='l'),
            annotation('Nothing happens .', identifier=3, offsets=[[0, 7]])]
    paths = releases(tmp_path, rows)
    nlp = Parser({rows[0]['context'][2]: document(rows[0]['context'][2], [(1, 3, 'give')]),
                  rows[2]['context'][2]: document(rows[2]['context'][2], [])})
    progress = []
    out = tmp_path / 'out'
    report = prepare_magpie(*paths, out, parser_config={'version': 'fake'}, pipeline_factory=lambda: nlp,
                             batch_size=1, on_progress=lambda a, b: progress.append((a, b)))
    assert report['prepared_count'] == 2 and report['unique_sentence_count'] == 2
    assert report['sense_label_counts'] == {'i': 2, 'l': 1}
    assert report['status_counts'] == {'selected': 2, 'no_detected_pv': 1}
    assert len(nlp.calls) == 2 and progress[-1] == (2, 2)
    assert len(read_jsonl(out / 'sources.jsonl')) == 2
    prepare_magpie(*paths, out, parser_config={'version': 'fake'},
                    pipeline_factory=lambda: pytest.fail('cached parse should not construct pipeline'), batch_size=1)
    with pytest.raises(ValueError, match='incompatible resume'):
        prepare_magpie(*paths, out, parser_config={'version': 'changed'}, pipeline_factory=lambda: nlp, batch_size=1)
    rows[0]['confidence'] = .8
    releases(tmp_path, rows)
    with pytest.raises(ValueError, match='incompatible resume'):
        prepare_magpie(*paths, out, parser_config={'version': 'fake'}, pipeline_factory=lambda: nlp, batch_size=1)


def test_parser_failure_visible_and_retryable(tmp_path):
    row = annotation()
    paths = releases(tmp_path, [row])
    class Broken:
        def bulk_process(self, texts):
            raise RuntimeError('parse failed')
    out = tmp_path / 'out'
    kwargs = {'parser_config': {}, 'batch_size': 2}
    report = prepare_magpie(*paths, out, pipeline_factory=Broken, **kwargs)
    assert report['status_counts'] == {'parser_failure': 1}
    report = prepare_magpie(*paths, out, pipeline_factory=lambda: pytest.fail('failure cached'), **kwargs)
    nlp = Parser({row['context'][2]: document(row['context'][2], [(1, 3, 'give')])})
    report = prepare_magpie(*paths, out, pipeline_factory=lambda: nlp, retry_failures=True, **kwargs)
    assert report['prepared_count'] == 1


def test_ambiguous_mapping_diagnostic(tmp_path):
    row = annotation()
    doc = document(row['context'][2], [(1, 3, 'give')])
    doc.sentences[0].tokens[1].end_char = 8
    candidates = extract_sentence_vpc_spans(doc, row['context'][2])
    source, diag = select_annotation({'annotation': row, 'released_splits': {}},
                                     {'status': 'ok', 'candidates': candidates})
    assert source is None and diag['status'] == 'ambiguous_span_mapping'


def test_particle_position_breaks_same_head_ties():
    text = 'They gave up and up .'
    candidates = extract_sentence_vpc_spans(document(text, [(1, 2, 'give'), (1, 4, 'give')]), text)
    row = annotation(text, offsets=[[0, len(text)]])
    source, diag = select_annotation({'annotation': row, 'released_splits': {}},
                                     {'status': 'ok', 'candidates': list(reversed(candidates))})
    assert len(diag['qualifying_candidates']) == 2
    assert source['provenance']['selection']['particle_span'] == [10, 12]


def test_unmapped_incidental_pv_with_known_outside_head_does_not_block_target():
    text = 'They brought up how to get down to work .'
    candidates = extract_sentence_vpc_spans(document(text, [(1, 2, 'bring'), (5, 6, 'get')]), text)
    candidates[0]['particle_span'] = None
    candidates[0]['span_mapping_error'] = 'ambiguous_span_mapping'
    row = annotation(text, offsets=[candidates[1]['head_span'], candidates[1]['particle_span']])
    source, _ = select_annotation({'annotation': row, 'released_splits': {}},
                                  {'status': 'ok', 'candidates': candidates})
    assert source['target_pv_lemma'] == 'get down'


def test_interrupted_preparation_resumes_committed_sentences(tmp_path):
    rows = [annotation(), annotation('They went out .', identifier=2, offsets=[[5, 9], [10, 13]])]
    paths, out = releases(tmp_path, rows), tmp_path / 'out'
    documents = {row['context'][2]: document(row['context'][2], [(1, 3 if i == 0 else 2, 'give' if i == 0 else 'go')])
                 for i, row in enumerate(rows)}
    class Interrupt(Parser):
        def bulk_process(self, texts):
            if self.calls:
                raise KeyboardInterrupt()
            return super().bulk_process(texts)
    with pytest.raises(KeyboardInterrupt):
        prepare_magpie(*paths, out, parser_config={}, pipeline_factory=lambda: Interrupt(documents), batch_size=1)
    resumed = Parser(documents)
    report = prepare_magpie(*paths, out, parser_config={}, pipeline_factory=lambda: resumed, batch_size=1)
    assert report['prepared_count'] == 2
    assert resumed.calls == [[rows[1]['context'][2]]]


def test_batch_failure_isolates_good_sentence(tmp_path):
    rows = [annotation(), annotation('Bad parse .', identifier=2, offsets=[[0, 3]])]
    paths, out = releases(tmp_path, rows), tmp_path / 'out'
    class PartlyBroken:
        def bulk_process(self, texts):
            if len(texts) > 1 or texts == ['Bad parse .']:
                raise RuntimeError('one bad document')
            return [document(texts[0], [(1, 3, 'give')])]
    report = prepare_magpie(*paths, out, parser_config={}, pipeline_factory=PartlyBroken)
    assert report['status_counts'] == {'selected': 1, 'parser_failure': 1}


def prepared(tmp_path, count=1):
    row = annotation()
    candidates = extract_sentence_vpc_spans(document(row['context'][2], [(1, 3, 'give')]), row['context'][2])
    source, _ = select_annotation({'annotation': row, 'released_splits': {'random': 'training', 'typebased': 'test'}},
                                  {'status': 'ok', 'candidates': candidates})
    path = tmp_path / 'sources.jsonl'
    write_jsonl(path, [{**source, 'record_id': f'magpie:all:{i}'} for i in range(count)])
    return path


def judgment(accepted=True, handling='retained'):
    return {'meaning_preserved': {'value': accepted}, 'reference_usable': {'value': True},
            'pv_handling': {'value': handling}, 'uncalibrated_confidence': .65,
            'task_eligible': False}


class Judge:
    model, endpoint = JevJudge.model, JevJudge.endpoint
    def __init__(self, outcomes):
        self.outcomes, self.calls, self.keys = iter(outcomes), [], []
    def judge(self, row, **kwargs):
        self.calls.append(row)
        self.keys.append(kwargs['idempotency_key'])
        outcome = next(self.outcomes)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


def test_preview_has_no_provider_calls_or_output_writes(tmp_path):
    path = prepared(tmp_path)
    result = execute_generation(path, tmp_path / 'run', judge_factory=lambda: pytest.fail(),
                                 generator=lambda *_: pytest.fail())
    assert result['preview'] and result['network_calls'] == 0
    assert not (tmp_path / 'run').exists()


@pytest.mark.parametrize('outcomes,expected_accepted,expected_exhausted,calls', [
    ([judgment()], 1, 0, 1),
    ([judgment(False), judgment(handling='head_only')], 1, 0, 2),
    ([judgment(False), judgment(False)], 0, 1, 2),
])
def test_acceptance_rejections_two_attempts_and_terminal_resume(tmp_path, outcomes, expected_accepted, expected_exhausted, calls):
    path, run = prepared(tmp_path), tmp_path / 'run'
    judge, generated = Judge(outcomes), []
    def generator(*args):
        generated.append(args)
        return 'They abandoned it.', 'response', {'tokens': 4}
    result = execute_generation(path, run, run=True, judge_factory=lambda: judge, generator=generator)
    assert (result['accepted'], result['exhausted']) == (expected_accepted, expected_exhausted)
    assert len(generated) == len(judge.calls) == calls
    assert generated[0] == ('gpt-6.1-terra', 'They gave it up .', 'none')
    assert set(judge.calls[0]) == {'record_id', 'source_sentence', 'reference_sentence', 'target_pv', 'target_pv_lemma'}
    execute_generation(path, run, run=True, judge_factory=lambda: pytest.fail('terminal source'),
                        generator=lambda *_: pytest.fail())


def test_generation_error_does_not_spend_attempt_and_limited_run_extends(tmp_path):
    path, run = prepared(tmp_path, 2), tmp_path / 'run'
    def error(*_):
        raise RuntimeError('unavailable')
    result = execute_generation(path, run, run=True, limit=1, judge_factory=lambda: Judge([]), generator=error)
    assert result['completed'] == 0 and result['unresolved_errors'] == 1
    judge = Judge([judgment(False), judgment(), judgment()])
    result = execute_generation(path, run, run=True, judge_factory=lambda: judge,
                                 generator=lambda *_: ('New.', None, None))
    assert result['accepted'] == 2
    events = read_events(run / 'attempts.jsonl')
    assert [e['attempt'] for e in events if e['status'] == 'ok'] == [1, 2, 1]
    assert [s['limit'] for s in read_events(run / 'scopes.jsonl')] == [1, None]


@pytest.mark.parametrize('error', [RuntimeError('judge offline'), KeyboardInterrupt()])
def test_saved_candidate_survives_judge_error_and_interruption(tmp_path, error):
    path, run = prepared(tmp_path), tmp_path / 'run'
    first = Judge([error])
    kwargs = dict(run=True, judge_factory=lambda: first, generator=lambda *_: ('Saved reference.', 'resp', {'x': 2}))
    if isinstance(error, KeyboardInterrupt):
        with pytest.raises(KeyboardInterrupt):
            execute_generation(path, run, **kwargs)
    else:
        report = execute_generation(path, run, **kwargs)
        assert report['unresolved_errors'] == 1
    second = Judge([judgment()])
    execute_generation(path, run, run=True, judge_factory=lambda: second,
                        generator=lambda *_: pytest.fail('must reuse saved candidate'))
    assert second.calls[0]['reference_sentence'] == 'Saved reference.'
    assert first.keys == second.keys
    assert read_events(run / 'attempts.jsonl')[-1]['response_id'] == 'resp'


def test_changed_generation_config_and_input_rejected_in_preview_and_materialization(tmp_path):
    path, run = prepared(tmp_path), tmp_path / 'run'
    execute_generation(path, run, run=True, judge_factory=lambda: Judge([judgment()]),
                        generator=lambda *_: ('New.', None, None))
    changed = run_configuration(path, reasoning_effort='low')
    with pytest.raises(ValueError, match='incompatible resume'):
        execute_generation(path, run, config=changed)
    rows = read_jsonl(path)
    rows[0]['source_sentence'] += ' Changed.'
    write_jsonl(path, rows)
    with pytest.raises(ValueError, match='incompatible resume'):
        execute_generation(path, run)
    with pytest.raises(ValueError, match='incompatible resume'):
        materialize_run(path, run, tmp_path / 'final.jsonl', tmp_path / 'unresolved.jsonl')


def test_materialize_preserves_magpie_provenance_and_common_final_schema(tmp_path):
    path, run = prepared(tmp_path, 2), tmp_path / 'run'
    execute_generation(path, run, run=True, limit=1, judge_factory=lambda: Judge([judgment()]),
                        generator=lambda *_: ('They abandoned it.', 'resp', {'tokens': 5}))
    output, unresolved = tmp_path / 'final.jsonl', tmp_path / 'unresolved.jsonl'
    materialize_run(path, run, output, unresolved)
    final = read_jsonl(output)[0]
    assert final['final_source'] == 'generated_reference'
    assert final['original_reference_sentence'] is None and final['repair_attempt'] is None
    assert final['reference_generation_attempt'] == 1 and final['review_flag'] is True
    assert final['provenance'] == read_jsonl(path)[0]['provenance']
    assert len(read_jsonl(unresolved)) == 1
    # Generic source schema supports another contribution without PAWS strata.
    source = {**read_sources(path)[0], 'dataset_source': 'tu_roth_2012'}
    events = read_events(run / 'attempts.jsonl')
    accepted = next(e for e in events if e['status'] == 'ok')
    late = {**accepted, 'attempt': 2, 'candidate_reference_sentence': 'Later.'}
    rows, _ = materialize_sources([source], [late, accepted])
    assert rows[0]['selected_reference_sentence'] == 'They abandoned it.'


def final_row(identifier, dataset, text='Same sentence.'):
    return {'parent_record_id': identifier, 'dataset_source': dataset, 'final_source': 'generated_reference',
            'source_sentence': text, 'target_pv': 'give up', 'target_pv_lemma': 'give up',
            'original_reference_sentence': None, 'selected_reference_sentence': 'Reference.',
            'repair_attempt': None, 'generation_model': 'gpt', 'generation_config': {},
            'generation_response_id': None, 'generation_usage': None, 'jev_judgment': judgment(),
            'uncalibrated_confidence': .65, 'review_flag': True}


def test_unified_merge_deterministic_preserves_rows_and_reports_bnc_sentence_overlaps(tmp_path):
    magpie = {**final_row('magpie:all:1', 'magpie'),
              'provenance': {'annotation': {'document_id': 'B0M', 'sentence_no': '372'}}}
    tu = {**final_row('tu_roth_2012:all:1', 'tu_roth_2012'),
          'provenance': {'annotation': {'additional_information': '{"BNC": "B/B0/B0M.xml/372"}'}}}
    paws = final_row('labeled_final:train:1', 'paws', text='Other sentence.')
    del paws['dataset_source']
    inputs = [('tu_roth_2012', [tu]), ('paws', [paws]), ('magpie', [magpie])]
    merged, report = merge_contributions(inputs)
    assert len(merged) == 3 and merged[0]['dataset_source'] == 'paws'
    assert merged[-1] == tu
    assert len(report['sentence_overlaps']) == len(report['bnc_identifier_overlaps']) == 1
    assert bnc_identifiers(tu) == {('B0M', '372')}
    assert merged == merge_contributions(list(reversed(inputs)))[0]
    paths = []
    for name, rows in inputs:
        path = tmp_path / f'{name}.jsonl'
        write_jsonl(path, rows)
        paths.append((name, path))
    originals = [p.read_bytes() for _, p in paths]
    merge_files(paths, tmp_path / 'unified.jsonl')
    assert [p.read_bytes() for _, p in paths] == originals
    with pytest.raises(ValueError, match='overwrite'):
        merge_files(paths, paths[0][1])


def test_merge_rejects_duplicate_ids_and_incomplete_rows():
    row = final_row('one', 'magpie')
    with pytest.raises(ValueError, match='duplicate parent'):
        merge_contributions([('magpie', [row, row])])
    with pytest.raises(ValueError, match='incomplete final row'):
        merge_contributions([('magpie', [{'parent_record_id': 'one'}])])
    with pytest.raises(ValueError, match='disagrees'):
        merge_contributions([('paws', [row])])
    with pytest.raises(ValueError, match='incomplete final Jev'):
        merge_contributions([('magpie', [{**row, 'jev_judgment': {}}])])


def test_torn_event_tail_recovery_is_explicit_and_archived(tmp_path):
    path = tmp_path / 'attempts.jsonl'
    path.write_bytes(b'{"status":"generated"}\n{"status":')
    assert read_events(path, recover=True) == [{'status': 'generated'}]
    assert path.with_suffix('.interrupted-tail').read_bytes() == b'{"status":'
    assert path.read_bytes().endswith(b'\n')


def test_empty_contribution_materializes_and_merges(tmp_path):
    source, run = tmp_path / 'empty.jsonl', tmp_path / 'run'
    write_jsonl(source, [])
    result = execute_generation(source, run, run=True, judge_factory=lambda: pytest.fail('empty source'))
    assert result['total'] == 0
    report = materialize_run(source, run, tmp_path / 'final.jsonl', tmp_path / 'pending.jsonl')
    assert report['accepted'] == 0 and report['attempts_sha256'] is None
    rows, report = merge_contributions([('magpie', [])])
    assert rows == [] and report['per_source_counts'] == {'magpie': 0}


def test_output_protection_and_configuration_bound_event_log(tmp_path):
    path, run = prepared(tmp_path), tmp_path / 'run'
    execute_generation(path, run, run=True, judge_factory=lambda: Judge([judgment()]),
                        generator=lambda *_: ('New.', None, None))
    with pytest.raises(ValueError, match='must not overwrite'):
        materialize_run(path, run, path, tmp_path / 'pending.jsonl')
    with pytest.raises(ValueError, match='must be distinct'):
        materialize_run(path, run, tmp_path / 'same.jsonl', tmp_path / 'same.jsonl')
    events = read_events(run / 'attempts.jsonl')
    events[0]['configuration_sha256'] = 'different'
    write_jsonl(run / 'attempts.jsonl', events)
    with pytest.raises(ValueError, match='incompatible or malformed attempt log'):
        execute_generation(path, run)


def test_cli_help_and_generation_preview_without_provider_calls(tmp_path):
    path, run = prepared(tmp_path), tmp_path / 'preview-run'
    folder = REPRO / '7-dataset-integration'
    for name in ('prepare-magpie.py', 'generate-references.py', 'materialize-references.py', 'merge-contributions.py'):
        result = subprocess.run([sys.executable, str(folder / name), '--help'],
                                capture_output=True, text=True, check=True)
        assert 'usage:' in result.stdout
    result = subprocess.run([sys.executable, str(folder / 'generate-references.py'), str(path),
                             '--run-dir', str(run), '--limit', '1'],
                            capture_output=True, text=True, check=True)
    report = json.loads(result.stdout)
    assert report['preview'] and report['network_calls'] == 0 and not run.exists()


def test_malformed_judgment_keeps_candidate_retryable(tmp_path):
    path, run = prepared(tmp_path), tmp_path / 'run'
    execute_generation(path, run, run=True, judge_factory=lambda: Judge([{}]),
                        generator=lambda *_: ('Saved.', None, None))
    events = read_events(run / 'attempts.jsonl')
    assert events[-1]['status'] == 'jev_error'
    execute_generation(path, run, run=True, judge_factory=lambda: Judge([judgment()]),
                        generator=lambda *_: pytest.fail('candidate already saved'))
    assert read_events(run / 'attempts.jsonl')[-1]['attempt'] == 1
