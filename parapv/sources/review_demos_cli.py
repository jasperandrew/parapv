#!/usr/bin/env python3
"""Review PAWS demonstration candidates for meaning preservation and target handling."""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import termios
import textwrap
import tty
from pathlib import Path


LABEL_COLUMNS = (
    'meaning_preserved',
    'paraphrase_type',
    'reviewer',
    'notes',
)
LEGACY_KEEP_COLUMN = 'keep_complex_only_0_1'
OBSOLETE_COLUMNS = {'candidate_id', 'source_vpcs', 'reference_vpcs'}
LEGACY_LABEL_COLUMNS = {
    'meaning_preserved_0_1': 'meaning_preserved',
    'pv_paraphrase_0_retained_1_head_2_complex': 'paraphrase_type',
}
QUESTIONS = (
    (
        'paraphrase_type',
        'What kind of PV paraphrase is it? Head-only means the target PV head verb alone.',
        '[a/r=retained, s/h=target-head-only, d/c=other-equivalent, w/u=unclear, b/q=previous, f/e=skip, x=exit]: ',
        {'a': '0', 'r': '0', 's': '1', 'h': '1', 'd': '2', 'c': '2'},
    ),
    (
        'meaning_preserved',
        'Is the source meaning preserved?',
        '[y/a=yes, n/d=no, w/u=unclear, b/q=previous, f/e=skip, x=exit]: ',
        {'y': '1', 'a': '1', 'n': '0', 'd': '0'},
    ),
)


def write_rows(path: Path, columns: list[str], rows: list[dict[str, str]]) -> None:
    with path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def emphasize(text: str, phrase: str) -> str:
    if not phrase:
        return text
    pattern = re.compile(re.escape(phrase), re.IGNORECASE)
    return pattern.sub(lambda match: f'\033[1;36m{match.group()}\033[0m', text, count=1)


def show_row(
    row: dict[str, str], position: int, total: int, question: tuple[str, str, str, dict[str, str]],
) -> None:
    width = 100
    print('\n' + '=' * width)
    print(f'{position}/{total}  {row["record_id"]}  Target PV: \033[1;33m{row["target_pv"]}\033[0m')
    for label, field in (('SOURCE   ', 'source_sentence'), ('REFERENCE', 'reference_sentence')):
        text = emphasize(row[field], row['target_pv'])
        lines = textwrap.wrap(text, width=width - len(label) - 2) or ['']
        print(f'{label}: {lines[0]}')
        for line in lines[1:]:
            print(' ' * (len(label) + 2) + line)
    meaning = row.get('meaning_preserved', '') or '—'
    pv_type = row.get('paraphrase_type', '') or '—'
    print(f'Current: paraphrase_type={pv_type}, meaning_preserved={meaning}')
    if row.get('notes'):
        print(f'Notes: {row["notes"]}')
    print(question[1])


def read_key(prompt: str) -> str:
    if not sys.stdin.isatty():
        return input(prompt).strip().lower()[:1]
    print(prompt, end='', flush=True)
    descriptor = sys.stdin.fileno()
    previous = termios.tcgetattr(descriptor)
    try:
        tty.setcbreak(descriptor)
        value = sys.stdin.read(1).lower()
    finally:
        termios.tcsetattr(descriptor, termios.TCSADRAIN, previous)
    print(value)
    return value


def load_state(path: Path) -> tuple[str, str] | None:
    if not path.exists():
        return None
    try:
        state = json.loads(path.read_text(encoding='utf-8'))
        return str(state['record_id']), str(state['field'])
    except (json.JSONDecodeError, KeyError, TypeError):
        return None


def save_state(path: Path, row: dict[str, str], field: str) -> None:
    path.write_text(json.dumps({'record_id': row['record_id'], 'field': field}) + '\n', encoding='utf-8')


def complete(row: dict[str, str]) -> bool:
    pv_type = row.get('paraphrase_type')
    return pv_type in {'0', '1', '2'} and (
        pv_type == '0' or row.get('meaning_preserved') in {'0', '1'}
    )


def needs_answer(row: dict[str, str], question) -> bool:
    field = question[0]
    # Retaining the target PV is necessarily meaning-preserving for this task.
    if field == 'meaning_preserved' and row.get('paraphrase_type') == '0':
        return False
    return row.get(field, '') not in question[3].values()


def apply_label(row: dict[str, str], question, value: str, reviewer: str) -> bool:
    field, _label, _prompt, choices = question
    if value not in choices:
        return False
    row[field] = choices[value]
    if field == 'paraphrase_type':
        # A retained target construction preserves the target by definition. For
        # other expression types, ask the reviewer to judge preservation explicitly.
        row['meaning_preserved'] = '1' if row[field] == '0' else ''
    row['reviewer'] = reviewer
    return True


def append_note(row: dict[str, str], note: str) -> None:
    existing = row.get('notes', '').strip()
    row['notes'] = f'{existing}; {note}' if existing else note


def review(input_path: Path, output_path: Path, reviewer: str) -> None:
    source_path = output_path if output_path.exists() else input_path
    with source_path.open(newline='', encoding='utf-8') as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        columns = list(reader.fieldnames or [])
    required = {'record_id', 'target_pv', 'source_sentence', 'reference_sentence'}
    missing = required - set(columns)
    if missing:
        raise SystemExit(f'{source_path} is missing required columns: {", ".join(sorted(missing))}')
    for legacy, current in LEGACY_LABEL_COLUMNS.items():
        if legacy in columns:
            if current not in columns:
                columns[columns.index(legacy)] = current
                for row in rows:
                    row[current] = row.pop(legacy, '')
            else:
                columns.remove(legacy)
                for row in rows:
                    row.pop(legacy, None)
    if LEGACY_KEEP_COLUMN in columns:
        columns.remove(LEGACY_KEEP_COLUMN)
        for row in rows:
            row.pop(LEGACY_KEEP_COLUMN, None)
    for column in OBSOLETE_COLUMNS & set(columns):
        columns.remove(column)
        for row in rows:
            row.pop(column, None)
    for column in LABEL_COLUMNS:
        if column not in columns:
            columns.append(column)
            for row in rows:
                row[column] = ''
    if not rows:
        raise SystemExit('The review CSV is empty.')

    targets = [(row_index, question_index) for row_index in range(len(rows)) for question_index in range(len(QUESTIONS))]
    target_ids = [(rows[row_index]['record_id'], QUESTIONS[question_index][0]) for row_index, question_index in targets]

    state_path = output_path.with_suffix('.state.json')
    state = load_state(state_path)
    position = next((i for i, target in enumerate(target_ids) if target == state), None)
    if position is None:
        position = next(
            (i for i, (row_index, question_index) in enumerate(targets)
             if needs_answer(rows[row_index], QUESTIONS[question_index])),
            0,
        )

    while True:
        row_index, question_index = targets[position]
        row, question = rows[row_index], QUESTIONS[question_index]
        save_state(state_path, row, question[0])
        show_row(row, row_index + 1, len(rows), question)
        value = read_key(question[2])
        if value in {'b', 'q'}:
            position = max(0, position - 1)
            continue
        if value in {'f', 'e'}:
            position = min(len(targets) - 1, position + 1)
            continue
        if value == 'x':
            print(f'Position saved to {state_path}.')
            return
        if value in {'u', 'w'}:
            append_note(row, 'review later')
            write_rows(output_path, columns, rows)
        elif not apply_label(row, question, value, reviewer):
            print('Use one of the displayed response keys, or u, b, f, or x.')
            continue
        else:
            write_rows(output_path, columns, rows)

        if all(complete(candidate) for candidate in rows):
            state_path.unlink(missing_ok=True)
            print(f'All candidates are labeled. Saved {output_path}.')
            return
        remaining = [*range(position + 1, len(targets)), *range(0, position + 1)]
        position = next(
            i for i in remaining
            if needs_answer(rows[targets[i][0]], QUESTIONS[targets[i][1]])
        )


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog='python -m parapv.sources review-demos', description=__doc__,
        epilog='Use an interactive terminal. Judgments are saved as you enter them. '
               'Repeat the command to resume the same sheet.',
    )
    parser.add_argument('review_csv', type=Path, metavar='CSV',
                        help='General or target-specified review sheet from prepare-paws.')
    parser.add_argument('--output', type=Path, metavar='CSV',
                        help='Save to a separate review CSV. The default updates the input sheet in place.')
    parser.add_argument('--reviewer', required=True, help='Name or opaque reviewer ID stored with each judgment.')
    args = parser.parse_args(argv)
    try:
        review(args.review_csv, args.output or args.review_csv, args.reviewer)
    except KeyboardInterrupt:
        print('\nStopped. The CSV contains the last submitted judgment only.')
        sys.exit(130)


if __name__ == '__main__':
    main()
