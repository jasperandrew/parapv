import importlib.util
import json
from pathlib import Path

import pytest


def test_minimum_perplexity_source_identity_ties_and_source_requirement(tmp_path):
    path = Path(__file__).resolve().parents[1] / '1-paws-pv-curate' / 'filter-source-pvs.py'
    spec = importlib.util.spec_from_file_location('filter_source_pvs', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    base = dict(src_set='paraamr_small', src_split='all', source_line=1,
                sentence1='She gave up.', sentence2='She quit.', pv='give up',
                sentence1_vpcs=['give up'])
    rows = [dict(base, src_id=1, perplexity=10), dict(base, src_id=2, perplexity=5),
            dict(base, src_id=3, perplexity=5),
            dict(base, src_id=4, perplexity=1, sentence1_vpcs=[]),
            dict(base, src_id=5, perplexity=20, source_line=2)]
    source = tmp_path / 'paraamr-pvs.jsonl'
    source.write_text(''.join(json.dumps(row) + '\n' for row in rows))
    before = source.read_bytes()
    out = tmp_path / 'out'
    summary = module.filter_results(tmp_path, out, 'paraamr', lowest_perplexity=True)
    selected = [json.loads(line) for line in (out / source.name).read_text().splitlines()]
    assert [row['src_id'] for row in selected] == [2, 5]
    assert summary['removed_reference_only_pairs'] == 1
    assert summary['removed_extra_source_pairs'] == 2
    assert summary['candidate_pairs'] == summary['source_records_with_candidates'] == 2
    assert source.read_bytes() == before
    module.filter_results(tmp_path, out, 'paraamr')
    assert len((out / source.name).read_text().splitlines()) == 4
    rows[0]['perplexity'] = None
    source.write_text(''.join(json.dumps(row) + '\n' for row in rows))
    with pytest.raises(ValueError, match='Invalid perplexity'):
        module.filter_results(tmp_path, out, 'paraamr', lowest_perplexity=True)
