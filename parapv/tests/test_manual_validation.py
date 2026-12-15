"""Offline checks for assignment selection, terminal review, and CSV resumption."""

from contextlib import redirect_stderr, redirect_stdout
import csv
import io
import json
import os
import pty
import random
import select
import subprocess
import sys
import time
from unittest.mock import patch

import pytest

from parapv.__main__ import main
from parapv.dataset import manual_review, manual_validation as validation
from parapv.dataset.dataset_export import FINAL_CSV_FIELDS, dataset_csv_bytes
from parapv.tools.io import write_jsonl


@pytest.fixture
def release(tmp_path, monkeypatch):
    inputs = [
        ('You got to put the holy spirit on!', 'put on', ('unlabeled_final:1',)),
        ('How did they get on yesterday?', 'get on', ('labeled_final:2', 'magpie:2')),
        ('They got on early and got on again.', 'got on', ('paraamr:3', 'tu_roth_2012:3')),
        ('They carried out a review.', 'carried out', ('parasci:4',)),
        ('Carry out the plan.', 'carry out', ('labeled_swap:5',)),
    ]
    sources = []
    details = []
    for number, (source, target, records) in enumerate(inputs, 1):
        sources.append({'id': number, 'source': source, 'target_pv': target,
                        'basic': f'First wording, source {number}.', 'pv_span': f'Second wording, source {number}.'})
        lemma = target.replace('carried', 'carry').replace('got', 'get')
        details.append({'id': number, 'record_ids': list(records), 'target_pv_lemma': lemma,
                        'jev_annotation': {'sentinel': 'hidden machine score'}})
    (tmp_path / 'parapv.csv').write_bytes(dataset_csv_bytes(sources, FINAL_CSV_FIELDS))
    write_jsonl(tmp_path / 'parapv-details.jsonl', details)
    monkeypatch.setattr(validation, 'default_pools', lambda: {})
    return tmp_path


def run_review(release, work, keys, *options, annotator='reviewer-a'):
    out, err = io.StringIO(), io.StringIO()
    args = ['validate', '--annotator', annotator, '--release-dir', str(release), '--out-dir', str(work), *options]
    with patch('sys.stdin', io.StringIO(keys)), redirect_stdout(out), redirect_stderr(err):
        code = main(args)
    return code, out.getvalue(), err.getvalue()


def read_annotations(work):
    with (work / 'annotations.csv').open(newline='', encoding='utf-8') as handle:
        return list(csv.DictReader(handle))


def write_config(directory, **settings):
    path = directory / 'validation.json'
    path.write_text(json.dumps({'version': 1, **settings}), encoding='utf-8')
    return path


def test_configured_queue_is_shared_and_groups_draw_without_replacement(release):
    config = write_config(release, seed=3, include_ids=[2], samples=[
        {'name': 'paws and carry out', 'count': 1, 'corpora': ['paws'], 'pv_lemmas': ['Carry Out']},
        {'name': 'remaining paws', 'count': 1, 'corpora': ['paws']},
        {'name': 'science', 'count': 1, 'corpora': ['parasci']},
    ])
    paths = [release / 'alice', release / 'bob']
    for path in paths:
        code, out, _ = run_review(release, path, 'q\n', '--config', str(config), annotator=path.name)
        assert code == 0
        assert 'Pair 1 of 8' in out
        assert 'remaining paws' not in out and 'hidden machine score' not in out
    alice, bob = map(read_annotations, paths)
    assert [{**row, 'annotator': 'bob'} for row in alice] == bob
    assert {(row['id'], row['mode']) for row in alice} == {
        (number, mode) for number in ('1', '2', '4', '5') for mode in ('basic', 'pv-span')
    }
    assert len({row['assignment_sha256'] for row in alice}) == 1
    assert all(not row['full_meaning_preserved'] for row in alice)


@pytest.mark.parametrize(('settings', 'message'), [
    ({'include_ids': [20]}, 'unknown release IDs'),
    ({'include_ids': [1, 1]}, 'distinct positive release IDs'),
    ({'include_ids': [1], 'typo': 0}, 'known fields'),
    ({'samples': [{'name': 'narrow', 'count': 1, 'corpora': ['bad']}]}, 'unknown corpus'),
    ({'samples': [{'name': 'first', 'count': 1}, {'name': 'first', 'count': 1}]}, 'distinct nonempty names'),
    ({'include_ids': [1, 2], 'samples': [{'name': 'narrow', 'count': 2, 'corpora': ['paws']}]},
     "sample 'narrow' requested 2 sources with 1 available"),
])
def test_invalid_assignments_fail_before_writing(release, settings, message):
    config = write_config(release, **settings)
    work = release / 'reviews'
    code, _, err = run_review(release, work, '', '--config', str(config))
    assert code == 2 and message in err
    assert not work.exists()


def test_default_settings_and_deterministic_random_draw(release):
    settings = validation.selection_settings(None, None, None)
    assert settings['seed'] == 42
    assert settings['samples'][0]['count'] == 50
    settings = validation.selection_settings(None, 3, 11)
    sources, _ = validation.load_release(release)
    assert validation.select_sources(sources, settings, random.Random(11)) == sorted(random.Random(11).sample(range(1, 6), 3))
    with pytest.raises(ValueError, match='Omit --sample-size and --seed'):
        validation.selection_settings(release / 'missing.json', 3, None)


def test_target_highlights_prefer_offsets_and_leave_ambiguity_unmarked(capsys):
    ambiguous = 'Pick it up, then pick it up again.'
    row = {'source': ambiguous, 'target_pv': 'pick up', 'record_ids': ['magpie:1', 'paraamr:1']}
    first = ((0, 4), (8, 10))
    second = ((17, 21), (25, 27))
    assert validation.target_spans(row, {}) == ()
    assert validation.target_spans(row, {'magpie:1': (ambiguous, first)}) == first
    assert validation.target_spans(row, {'magpie:1': (ambiguous, first), 'paraamr:1': (ambiguous, second)}) == ()
    assert validation.target_spans(row, {'magpie:1': ('Different source.', first)}) == ()
    assert not validation.surface_spans('They put things away. On the shelf we left a note.', ['put', 'on'])
    assert not validation.surface_spans('Input went on.', ['put', 'on'])

    source = 'You got to put the holy spirit on!'
    manual_review.show_text('SRC', source, 23, spans=validation.surface_spans(source, ['put', 'on']))
    output = capsys.readouterr().out
    assert '[put]' in output and '[on]' in output and '[the holy spirit]' not in output
    assert all(len(line) <= 23 for line in output.splitlines())
    manual_review.show_text('SRC', 'How did they get on yesterday?', 80, spans=((13, 16), (17, 19)), styled=True)
    assert '\033[7mget on\033[0m' in capsys.readouterr().out
    manual_review.show_text('SRC', 'They picked up.', 13, spans=((5, 11), (12, 14)))
    assert '     [picked]\n     [up].' in capsys.readouterr().out


def test_tu_roth_position_disambiguates_repeated_targets(release, monkeypatch):
    config = write_config(release, include_ids=[3])
    prepared = release / 'tu-roth.jsonl'
    monkeypatch.setattr(validation, 'default_pools', lambda: {'tu_roth_2012': prepared})
    write_jsonl(prepared, [{'record_id': 'tu_roth_2012:3', 'target_pv': 'got on',
                            'source_sentence': 'They got on early and got on again.',
                            'provenance': {'annotation': {'position': [22, 28]}}}])
    code, out, err = run_review(release, release / 'reviewer', 'q\n', '--config', str(config))
    assert (code, err) == (0, '')
    assert 'SRC: They got on early and [got on] again.' in out


def test_changed_prepared_highlight_cannot_resume_the_assignment(release, monkeypatch):
    config = write_config(release, include_ids=[3])
    prepared = release / 'prepared.jsonl'
    monkeypatch.setattr(validation, 'default_pools', lambda: {'paraamr': prepared})
    source = 'They got on early and got on again.'
    candidate = {'record_id': 'paraamr:3', 'source_sentence': source, 'provenance': {'selection': {}}}
    selection = candidate['provenance']['selection']
    selection.update(head_span=[5, 8], particle_span=[9, 11])
    write_jsonl(prepared, [candidate])

    work = release / 'reviewer'
    code, out, _ = run_review(release, work, 'q\n', '--config', str(config))
    assert code == 0 and 'SRC: They [got on] early and got on again.' in out
    saved = (work / 'annotations.csv').read_bytes()

    selection.update(head_span=[22, 25], particle_span=[26, 28])
    write_jsonl(prepared, [candidate])
    code, _, err = run_review(release, work, '', '--config', str(config))
    assert code == 2 and 'do not match' in err and (work / 'annotations.csv').read_bytes() == saved


def test_defer_revisit_and_numeric_aliases_preserve_text(release):
    config = write_config(release, include_ids=[1])
    work = release / 'reviewer'
    keys = '?\n9\n1\n5\n1\n3\ns\ny\ny\nu\ny\nu\nn\nfirst note\nr\n1\n5\n1\n3\n2\n\n'
    code, out, err = run_review(release, work, keys, '--config', str(config))
    assert (code, err) == (0, '')
    assert manual_review.REVIEW_HELP in out.split('Pair 1 of 2', 1)[0]
    assert out.count(manual_review.REVIEW_HELP) == 2
    assert 'Choose one of the displayed keys' in out
    assert 'Discard unsaved answers?' in out and '1 deferred pair remaining' in out
    assert '2 of 2 pairs complete' in out
    assert '1 of 5  ·  Is the target construction a phrasal verb? [y/n/u] \n' in out
    assert '2 of 5  ·  How does the paraphrase handle the target construction? [1–5/u] \n' in out
    assert '3 of 5  ·  Is the paraphrase grammatical and intelligible on its own? [y/n/u] \n' in out
    assert '4 of 5  ·  Does the paraphrase preserve the core message? [y/n/u] \n' in out
    assert '5 of 5  ·  Does the paraphrase preserve the full meaning? [y/n/u] \n' in out
    assert 'retained /' not in out
    assert 'SRC: You got to [put] the holy spirit [on]!' in out
    first, second = read_annotations(work)
    fields = validation.JUDGMENT_FIELDS
    assert [first[field] for field in fields] == [second[field] for field in fields] == [
        'yes', 'unclear', 'no', 'unclear', 'yes',
    ]
    assert first['source_sentence'] == 'You got to put the holy spirit on!'
    assert first['notes'] == '' and second['notes'] == 'first note'


def test_revising_a_saved_pair_keeps_values_and_can_clear_note(release):
    work = release / 'reviewer'
    keys = 'y\n1\ny\ny\ny\nold note\np\n2\nb\n3\n5\n\n\n3\n:clear\nq\n'
    code, out, _ = run_review(release, work, keys, '--sample-size', '1')
    assert code == 0 and 'Current answer Yes' in out
    assert 'Optional note (Enter to save, b to go back, :clear to remove) \nPair 2 of 2' in out
    first, second = read_annotations(work)
    assert first['target_is_phrasal_verb'] == 'unclear'
    assert first['full_meaning_preserved'] == 'unclear'
    assert first['core_message_preserved'] == 'yes'
    assert first['pv_handling'] == 'unclear' and first['notes'] == ''
    assert not second['full_meaning_preserved']


def test_pv_handling_key_order_and_saved_labels(release):
    work = release / 'reviewer'
    keys = ''.join(f'y\n{key}\ny\ny\ny\n\n' for key in '1234')
    code, out, err = run_review(release, work, keys, '--sample-size', '2')
    assert (code, err) == (0, '')
    assert [row['pv_handling'] for row in read_annotations(work)] == [
        'other_equivalent', 'head_only', 'retained', 'changed_non_equivalently',
    ]
    assert 'Optional note (Enter to save, b to go back) \nPair 2 of 4' in out
    assert 'Head-only. The original head verb alone preserves the target meaning.' in out
    assert 'Lost. The target meaning changes or disappears, even if the head verb remains.' in out


def test_note_back_reopens_the_last_question_on_the_final_pair(release):
    work = release / 'reviewer'
    keys = 'y\n1\ny\ny\ny\n\ny\n1\ny\ny\ny\nb\nn\nCorrected before saving.\n'
    code, out, err = run_review(release, work, keys, '--sample-size', '1')
    assert (code, err) == (0, '')
    assert '2 of 2 pairs complete' in out
    first, second = read_annotations(work)
    assert first['full_meaning_preserved'] == 'yes' and first['notes'] == ''
    assert second['full_meaning_preserved'] == 'no' and second['notes'] == 'Corrected before saving.'


def test_terminal_escape_sequences_do_not_become_answers():
    master, slave = pty.openpty()
    try:
        with subprocess.Popen([sys.executable, '-B', '-c',
                               'from parapv.dataset.manual_review import read_key; '
                               'print("Answer=" + read_key("Ready> "), flush=True)'],
                              stdin=slave, stdout=slave, stderr=slave) as child:
            def read_until(marker):
                data = b''
                deadline = time.monotonic() + 5
                while marker not in data:
                    assert select.select([master], [], [], max(0, deadline - time.monotonic()))[0], data
                    data += os.read(master, 4096)
                return data

            try:
                read_until(b'Ready> ')
                os.write(master, b'\x1b[3~\x1b[1;5D\x1bOP\x1b[[A\x1b\x1b[3~\x1b3n')
                read_until(b'Answer=n')
                assert child.wait(timeout=5) == 0
            finally:
                if child.poll() is None:
                    child.kill()
    finally:
        os.close(slave)
        os.close(master)


def test_interruption_and_resume_reject_changed_assignments_and_labels(release):
    config = write_config(release, include_ids=[3])
    work = release / 'reviewer'
    args = ('--config', str(config))
    with patch.object(manual_review, 'read_key', side_effect=['y', '4', 'u', 'u', 'n', 'n', KeyboardInterrupt]):
        code, out, _ = run_review(release, work, 'first note\n', *args)
    assert code == 130 and 'span unresolved' in out and '1 of 2 pairs complete' in out
    path = work / 'annotations.csv'
    previous = path.read_bytes()
    first, second = read_annotations(work)
    assert first['pv_handling'] == 'changed_non_equivalently' and not second['full_meaning_preserved']

    write_config(release, include_ids=[3], seed=43)
    code, _, err = run_review(release, work, '', *args)
    assert code == 2 and 'do not match' in err and path.read_bytes() == previous
    write_config(release, include_ids=[3])
    code, out, _ = run_review(release, work, '1\n1\n1\n1\n1\n\n', *args)
    assert code == 0 and 'Pair 2 of 2' in out and '2 of 2 pairs complete' in out
    edited = read_annotations(work)
    assert edited[0] == first and edited[1]['pv_handling'] == 'other_equivalent'

    edited[1]['core_message_preserved'] = 'maybe'
    invalid = dataset_csv_bytes(edited, validation.FIELDS)
    path.write_bytes(invalid)
    code, _, err = run_review(release, work, '', *args)
    assert code == 2 and 'invalid saved labels' in err and path.read_bytes() == invalid

    path.write_bytes(previous)
    details = release / 'parapv-details.jsonl'
    details.write_text(details.read_text(encoding='utf-8') + '\n', encoding='utf-8')
    code, _, err = run_review(release, work, '', *args)
    assert code == 2 and 'do not match' in err and path.read_bytes() == previous


def test_old_annotations_keep_answers_and_resume_at_new_question(release):
    work = release / 'reviewer'
    args = ('--sample-size', '1')
    assert run_review(release, work, 'q\n', *args)[0] == 0
    legacy_fields = (*validation.ITEM_FIELDS, 'full_meaning_preserved', 'core_message_preserved',
                     'reference_usable', 'pv_handling', 'notes')
    old_rows = [{field: row[field] for field in legacy_fields} for row in read_annotations(work)]
    for row in old_rows:
        row.update(full_meaning_preserved='yes', core_message_preserved='yes', reference_usable='no',
                   pv_handling='other_equivalent', notes='Keep this note.')
    path = work / 'annotations.csv'
    old_file = dataset_csv_bytes(old_rows, legacy_fields)
    path.write_bytes(old_file)

    code, out, err = run_review(release, work, 'q\n', *args)
    assert (code, err) == (0, '') and '0 of 2 pairs complete' in out
    assert path.read_bytes() == old_file

    code, out, err = run_review(release, work, '2\n\n\n\n\n\nq\n', *args)
    assert (code, err) == (0, '') and '1 of 2 pairs complete' in out
    first, second = read_annotations(work)
    assert first == {**old_rows[0], 'target_is_phrasal_verb': 'no'}
    assert second == {**old_rows[1], 'target_is_phrasal_verb': ''}

    code, out, err = run_review(release, work, 'u\n\n\n\n\n\n', *args)
    assert (code, err) == (0, '') and 'Pair 2 of 2' in out and '2 of 2 pairs complete' in out
    assert read_annotations(work) == [first, {**old_rows[1], 'target_is_phrasal_verb': 'unclear'}]
