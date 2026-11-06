import importlib.util
import itertools
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('outcome_stability', ROOT / '6-paraphrase-analysis/prompt-outcome-stability.py')
report = importlib.util.module_from_spec(spec)
spec.loader.exec_module(report)


def test_exact_paired_change_and_bootstrap_resample_instances():
    result = report.paired_change([True] * 6, [False] * 6, samples=100)
    assert result['stabilized_n'] == 6 and result['destabilized_n'] == 0
    assert result['disagreement_change'] == result['ci95_low'] == result['ci95_high'] == -1
    assert result['exact_mcnemar_p'] == .03125
    assert report.paired_change([False], [False], samples=100)['exact_mcnemar_p'] == 1
    assert report.paired_change([], [], samples=100)['disagreement_change'] is None


def test_unresolved_parser_labels_are_not_treated_as_task_outcomes():
    variants = ('p1', 'p2', 'p3')
    keys = list(itertools.product(('a', 'b'), ('target_specified',), ('complex_only',), (0, 5), variants))
    rows = []
    for rid, mode, policy, shots, variant in keys:
        label = 'other_expression'
        if rid == 'a' and shots == 0 and variant == 'p2':
            label = 'unmodified'
        if rid == 'b' and shots == 5 and variant == 'p2':
            label = 'ambiguous_target_head_in_other_vpc'
        rows.append(dict(record_id=rid, prompt_mode=mode, demo_policy=policy, shots=shots,
                         prompt_variant=variant, status='ok', **{'class': label}))
    profiles, stability, changes, pairs, review = report.summarize(rows, variants, keys, samples=100)
    assert stability[0]['eligible_items_n'] == 2 and stability[0]['disagreeing_items_n'] == 1
    assert stability[1]['eligible_items_n'] == 1 and stability[1]['unresolved_items_n'] == 1
    assert changes[0]['paired_items_n'] == 1 and changes[0]['stabilized_n'] == 1
    p2 = next(r for r in profiles if r['shots'] == 5 and r['prompt_variant'] == 'p2')
    assert p2['eligible_items_n'] == 1 and p2['unresolved_items_n'] == 1
    p1p3 = next(r for r in pairs if r['shots'] == 5 and r['left'] == 'p1' and r['right'] == 'p3')
    assert p1p3['eligible_items_n'] == 2 and p1p3['disagreeing_items_n'] == 0
    assert len(review) == 4


def test_missing_outputs_remain_visible_and_bootstrap_is_deterministic():
    keys = [('missing', 'mode', 'policy', 0, v) for v in ('a', 'b', 'c')]
    _, stability, _, pairs, review = report.summarize([], ('a', 'b', 'c'), keys, samples=100)
    assert stability[0]['eligible_items_n'] == 0 and stability[0]['unresolved_items_n'] == 1
    assert not review[0]['eligible'] and all(p['disagreement_ratio'] is None for p in pairs)
    args = ([True, False, True, False], [False, True, False, False])
    assert report.paired_change(*args, samples=500) == report.paired_change(*args, samples=500)
