#!/usr/bin/env python3
"""Blind, resumable terminal annotation of a PAWS validation-audit CSV."""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import termios
import tty
from pathlib import Path


COMMON_LABEL_COLUMNS = ('meaning_preserved', 'reference_usable', 'reviewer', 'notes')
LEGACY_QUESTIONS = (
    ('paraphrase_type', 'How is the target PV handled?',
     '[r/a=retained, h/s=head-only, d=other-equivalent, c/f=changed/non-equivalent, '
     'u/w=unclear, b/q=previous, n=skip, x=exit]: ',
     {'r': '0', 'a': '0', 'h': '1', 's': '1', 'd': '2', 'c': '3', 'f': '3'}),
    ('meaning_preserved', 'Does the reference preserve the full source meaning?',
     '[y/a=yes, n/d=no, u/w=unclear, b/q=previous, f/e=skip, x=exit]: ',
     {'y': '1', 'a': '1', 'n': '0', 'd': '0'}),
    ('reference_usable', 'Is the reference grammatical, intelligible English usable on its own?',
     '[y/a=yes, n/d=no, u/w=unclear, b/q=previous, f/e=skip, x=exit]: ',
     {'y': '1', 'a': '1', 'n': '0', 'd': '0'}),
)

THRESHOLD_QUESTIONS = (
    ('pv_handling', 'How is the target PV handled?',
     '[r=retained, h=head-only, d=other-equivalent, c=changed/non-equivalent, '
     'i=invalid target PV, u=unclear, b=previous, n=skip, x=exit]: ',
     {'r': 'retained', 'h': 'head_only', 'd': 'other_equivalent', 'c': 'changed_non_equivalently',
      'i': 'invalid_target_pv'}),
    *LEGACY_QUESTIONS[1:],
)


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


def show(row: dict[str, str], position: int, total: int, question: tuple) -> None:
    print('\n' + '=' * 100)
    print(f'{position}/{total}  {row["opaque_id"]}  Target PV: \033[1;33m{row["target_pv"]}\033[0m')
    print()
    for label, field in (('SOURCE   ', 'source_sentence'), ('REFERENCE', 'reference_sentence')):
        print(f'{label}: {emphasize(row[field], row["target_pv"])}')
    print()
    if row.get('notes'):
        print(f'Notes: {row["notes"]}')
    print(question[1])


def complete(row: dict[str, str], questions: tuple) -> bool:
    pv_field = questions[0][0]
    valid_pv = (row.get(pv_field) in {'retained', 'head_only', 'other_equivalent', 'changed_non_equivalently',
                                       'invalid_target_pv'}
                if pv_field == 'pv_handling' else row.get(pv_field) in {'0', '1', '2', '3'})
    return (row.get('meaning_preserved') in {'0', '1'}
            and row.get('reference_usable') in {'0', '1'}
            and valid_pv)


def needs_answer(row: dict[str, str], question: tuple) -> bool:
    return row.get(question[0], '') not in question[3].values()


def append_note(row: dict[str, str], note: str) -> None:
    row['notes'] = '; '.join(filter(None, (row.get('notes', '').strip(), note)))


def load_state(path: Path) -> tuple[str, str] | None:
    if not path.exists():
        return None
    try:
        saved = json.loads(path.read_text(encoding='utf-8'))
        return str(saved['opaque_id']), str(saved['field'])
    except (json.JSONDecodeError, KeyError, TypeError):
        return None


def save_state(path: Path, row: dict[str, str], field: str) -> None:
    path.write_text(json.dumps({'opaque_id': row['opaque_id'], 'field': field}) + '\n', encoding='utf-8')


def annotate(input_path: Path, output_path: Path, reviewer: str) -> None:
    source_path = output_path if output_path.exists() else input_path
    with source_path.open(newline='', encoding='utf-8') as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        columns = list(reader.fieldnames or [])
    required = {'opaque_id', 'target_pv', 'source_sentence', 'reference_sentence'}
    if missing := required - set(columns):
        raise SystemExit(f'{source_path} is missing: {", ".join(sorted(missing))}')
    questions = THRESHOLD_QUESTIONS if 'pv_handling' in columns else LEGACY_QUESTIONS
    for column in (*COMMON_LABEL_COLUMNS, questions[0][0]):
        if column not in columns:
            columns.append(column)
            for row in rows:
                row[column] = ''
    if not rows:
        raise SystemExit('The audit CSV is empty.')

    targets = [(row_index, question_index) for row_index in range(len(rows)) for question_index in range(len(questions))]
    state_path = output_path.with_suffix('.state.json')
    saved = load_state(state_path)
    position = next((index for index, (row_index, question_index) in enumerate(targets)
                     if (rows[row_index]['opaque_id'], questions[question_index][0]) == saved), None)
    if position is not None and not needs_answer(rows[targets[position][0]], questions[targets[position][1]]):
        position = None
    if position is None:
        position = next((index for index, (row_index, question_index) in enumerate(targets)
                         if needs_answer(rows[row_index], questions[question_index])), 0)

    while True:
        row_index, question_index = targets[position]
        row, question = rows[row_index], questions[question_index]
        save_state(state_path, row, question[0])
        show(row, row_index + 1, len(rows), question)
        value = read_key(question[2])
        if value == 'x':
            print(f'Position saved to {state_path}.')
            return
        if value in {'b', 'q'}:
            position = max(0, position - 1)
            continue
        if value in {'n'} and question[0] in {'paraphrase_type', 'pv_handling'}:
            position = min(len(targets) - 1, position + 1)
            continue
        if value in {'f', 'e'} and question[0] != 'paraphrase_type':
            position = min(len(targets) - 1, position + 1)
            continue
        if value in {'u', 'w'}:
            append_note(row, f'unclear: {question[0]}')
            write_rows(output_path, columns, rows)
        elif value in question[3]:
            row[question[0]] = question[3][value]
            row['reviewer'] = reviewer
            write_rows(output_path, columns, rows)
        else:
            print('Use one of the displayed keys.')
            continue
        if all(complete(candidate, questions) for candidate in rows):
            state_path.unlink(missing_ok=True)
            print(f'All audit rows labeled. Saved {output_path}.')
            return
        position = next(
            index for index in [*range(position + 1, len(targets)), *range(0, position + 1)]
            if needs_answer(rows[targets[index][0]], questions[targets[index][1]])
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('audit_csv', type=Path, help='Public blind audit CSV')
    parser.add_argument('--output', type=Path, help='Annotated CSV (default: update audit_csv)')
    parser.add_argument('--reviewer', required=True, help='Reviewer name or opaque ID')
    args = parser.parse_args()
    annotate(args.audit_csv, args.output or args.audit_csv, args.reviewer)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print('\nStopped. Submitted labels are already saved.')
        sys.exit(130)
