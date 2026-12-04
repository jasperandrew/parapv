import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from corpus_exclusions import exclude_records, read_exclusions


def test_exclusions_remove_every_configuration_and_preserve_inputs(tmp_path):
    path = tmp_path / 'exclusions.csv'
    path.write_text('parent_record_id,reason\nbad,Invalid target\n')
    exclusions = read_exclusions(path)
    outputs = [{'record_id': rid, 'prompt_variant': variant, 'shots': shots}
               for rid in ('bad', 'good') for variant in ('a', 'b', 'c') for shots in (0, 5)]
    kept, removed = exclude_records(outputs, exclusions)
    assert len(kept) == len(removed) == 6
    assert all(row['record_id'] == 'good' for row in kept)
    assert len(outputs) == 12
    kept, removed = exclude_records([{'parent_record_id': 'bad'}, {'parent_record_id': 'good'}], exclusions)
    assert kept == [{'parent_record_id': 'good'}]
    assert removed == [{'parent_record_id': 'bad'}]


def test_exclusions_require_reasons_and_unique_ids(tmp_path):
    path = tmp_path / 'exclusions.csv'
    path.write_text('parent_record_id,reason\nbad,\n')
    with pytest.raises(ValueError, match='reason'):
        read_exclusions(path)
    path.write_text('parent_record_id,reason\nbad,One\nbad,Two\n')
    with pytest.raises(ValueError, match='Duplicate'):
        read_exclusions(path)
    path.write_text('parent_record_id,reason\n')
    assert read_exclusions(path) == read_exclusions(None) == {}
