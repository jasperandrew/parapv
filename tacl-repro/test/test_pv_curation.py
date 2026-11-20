from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys

import pytest

REPRO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPRO / 'src'))
from pv_parsing import select_pair_pv


def load_script(filename):
    spec = importlib.util.spec_from_file_location(filename.replace('-', '_'),
                                                  REPRO / '1-paws-pv-curate' / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize('first,second,expected', [
    ([], [], None), (['give up'], [], 'give up'), ([], ['take off'], 'take off'),
    (['give up'], ['give up'], None),
    (['give up', 'take off'], ['take off', 'go out'], None),
    (['give up', 'take off'], ['go out'], 'give up'),
])
def test_paws_selection_rule_unchanged(first, second, expected):
    assert select_pair_pv(first, second) == expected
    paws = load_script('1-paws-pv-curate.py')
    paws._VPC_CACHE.update({'first': first, 'second': second})
    assert paws.identify_pv('first', 'second') == expected


def write_amr(root, rows):
    root.mkdir(parents=True, exist_ok=True)
    (root / 'ParaAMR_small.json').write_text(
        ''.join(json.dumps(row) + '\n' for row in rows), encoding='utf-8')


def test_paraamr_preserves_all_references_and_provenance(tmp_path):
    scanner = load_script('curate-external-pvs.py')
    write_amr(tmp_path, [
        {'text': 'She gave up.', 'paraphrases': [
            {'para_text': 'She quit.', 'perplexity': 12.5}, {'para_text': 'She stopped.'}]},
        {'text': 'No alternatives.', 'paraphrases': []},
        {'text': 'He left.', 'paraphrases': [{'para_text': 'He went out.'}]},
    ])
    pairs = list(scanner.iter_pairs(tmp_path, 'paraamr'))
    assert [p['src_id'] for p in pairs] == [1, 2, 3]
    assert [p['source_line'] for p in pairs] == [1, 1, 3]
    assert [p['paraphrase_index'] for p in pairs] == [1, 2, 1]
    assert pairs[0]['perplexity'] == 12.5
    assert pairs[1]['perplexity'] is None
    assert pairs[2]['sentence1'] == 'He left.'
    assert 'label' not in pairs[0]  # The release does not supply human labels.


def write_sci(root):
    for subset in ('ParaSCI-ACL', 'ParaSCI-arXiv'):
        for split in ('train', 'val', 'test'):
            folder = root / 'ParaSCI' / 'Data' / subset / split
            folder.mkdir(parents=True)
            (folder / f'{split}.src').write_text('Source one.\nSource two.\n', encoding='utf-8')
            (folder / f'{split}.tgt').write_text('Target one.\nTarget two.\n', encoding='utf-8')


def test_parasci_aligns_six_splits_and_rejects_truncated_target(tmp_path):
    scanner = load_script('curate-external-pvs.py')
    write_sci(tmp_path)
    pairs = list(scanner.iter_pairs(tmp_path, 'parasci'))
    assert len(pairs) == 12
    assert len({(p['src_set'], p['src_split'], p['src_id']) for p in pairs}) == 12
    assert pairs[1]['sentence2'] == 'Target two.'
    target = tmp_path / 'ParaSCI/Data/ParaSCI-ACL/train/train.tgt'
    target.write_text('Target one.\n', encoding='utf-8')
    with pytest.raises(ValueError, match='Unequal line counts'):
        list(scanner.iter_pairs(tmp_path, 'parasci'))


def test_external_scan_reuses_parser_and_resumes_without_duplicates(tmp_path, monkeypatch, capsys):
    scanner = load_script('curate-external-pvs.py')
    data, out = tmp_path / 'data', tmp_path / 'out'
    write_amr(data, [
        {'text': 'She gave up.', 'paraphrases': [
            {'para_text': 'She quit.'}, {'para_text': 'She gave up too.'}]},
        {'text': 'He left.', 'paraphrases': [{'para_text': 'He went out.'}]},
    ])
    parsed = {
        'She gave up.': ['give up'], 'She quit.': [], 'She gave up too.': ['give up'],
        'He left.': [], 'He went out.': ['go out'],
    }
    calls = []
    class Pipeline:
        device = 'fake'
    monkeypatch.setattr(scanner, 'build_stanza_pipeline', lambda **_: Pipeline())
    def parse(nlp, texts, batch_size, *, cache):
        calls.extend(texts)
        cache.update({s: parsed[s] for s in texts})
        return cache
    monkeypatch.setattr(scanner, 'parse_unique_texts', parse)
    summary = scanner.scan(data, 'paraamr', out, 2)
    progress_output = capsys.readouterr().out
    assert '2/3 (66.67%)' in progress_output
    assert '3/3 (100.00%)' in progress_output
    output = out / 'paraamr-pvs.jsonl'
    before = output.read_bytes()
    rows = [json.loads(line) for line in before.splitlines()]
    assert [r['src_id'] for r in rows] == [1, 3]
    assert rows[1]['pv'] == 'go out'  # Preserve PAWS's either-side selection.
    assert summary['input_pairs'] == 3
    assert summary['candidate_pairs'] == 2
    assert summary['source_records_with_candidates'] == 2
    assert summary['distinct_selected_pvs'] == 2
    calls.clear()
    assert scanner.scan(data, 'paraamr', out, 1) == summary
    assert '3/3 (100.00%)' in capsys.readouterr().out
    assert calls == []
    assert output.read_bytes() == before
    # A partial output resumes from its last saved candidate, not the file end.
    output.write_bytes(before.splitlines(keepends=True)[0])
    assert scanner.scan(data, 'paraamr', out, 2) == summary
    assert output.read_bytes() == before
    write_amr(data, [{'text': 'Changed.', 'paraphrases': []}])
    with pytest.raises(ValueError, match='Inputs or scanner changed'):
        scanner.scan(data, 'paraamr', out, 2)
    assert output.read_bytes() == before


def test_original_paws_parquet_workflow_still_filters_labels_and_resumes(tmp_path, monkeypatch):
    import pandas as pd
    paws = load_script('1-paws-pv-curate.py')
    folder = tmp_path / 'paws' / 'labeled_final'
    folder.mkdir(parents=True)
    pd.DataFrame([
        {'id': 1, 'sentence1': 'She gave up.', 'sentence2': 'She quit.', 'label': 1},
        {'id': 2, 'sentence1': 'Negative.', 'sentence2': 'Not equivalent.', 'label': 0},
        {'id': 3, 'sentence1': 'He went out.', 'sentence2': 'He went out again.', 'label': 1},
    ]).to_parquet(folder / 'train-00000.parquet')
    mapping = {'She gave up.': ['give up'], 'She quit.': [],
               'He went out.': ['go out'], 'He went out again.': ['go out']}
    def parse(texts, batch_size):
        assert 'Negative.' not in texts
        paws._VPC_CACHE.update({s: mapping[s] for s in texts})
    monkeypatch.setattr(paws, 'parse_sentence_batch', parse)
    output = tmp_path / 'paws-pvs.jsonl'
    root = paws.resolve_paws_root(tmp_path / 'paws')
    paws.process_paws(root, output, 'all', 2)
    before = output.read_bytes()
    assert json.loads(before)['pv'] == 'give up'
    assert json.loads(before)['label'] == 1
    paws.process_paws(root, output, 'all', 2)
    assert output.read_bytes() == before
