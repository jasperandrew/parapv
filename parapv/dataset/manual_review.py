"""Terminal interaction for manual ParaPV judgments."""

from __future__ import annotations

import os
import select
import shutil
import sys
import termios
import tty

YES_NO = dict(zip('ynu123', ('yes', 'no', 'unclear') * 2))
QUESTIONS = {
    'target_is_phrasal_verb': ('Is the target construction a phrasal verb? [y/n/u]', YES_NO),
    'pv_handling': ('How does the paraphrase handle the target construction? [1–5/u]',
                    {'1': 'other_equivalent', '2': 'head_only', '3': 'retained',
                     '4': 'changed_non_equivalently', '5': 'unclear', 'u': 'unclear'}),
    'reference_usable': ('Is the paraphrase grammatical and intelligible on its own? [y/n/u]', YES_NO),
    'core_message_preserved': ('Does the paraphrase preserve the core message? [y/n/u]', YES_NO),
    'full_meaning_preserved': ('Does the paraphrase preserve the full meaning? [y/n/u]', YES_NO),
}
LABELS = {'other_equivalent': 'Complex', 'head_only': 'Head-only', 'retained': 'Same-PV',
          'changed_non_equivalently': 'Lost', 'yes': 'Yes', 'no': 'No', 'unclear': 'Unclear'}
REVIEW_HELP = (
    'Rubric\n'
    '  Yes/no questions: y or 1 means yes, n or 2 means no, and u or 3 means unclear.\n'
    '  Target construction: judge the designated target as used in the source. Answer yes\n'
    '  for a verb–particle construction, including one with a following preposition.\n'
    '  An object split is evidence when possible.\n'
    '  Intransitive examples like “The car broke down” can also be phrasal verbs.\n'
    '  Target PV handling:\n'
    '    1  Complex. Another word or expression preserves the target meaning in context.\n'
    '    2  Head-only. The original head verb alone preserves the target meaning.\n'
    '    3  Same-PV. The same phrasal verb is retained in the same sense.\n'
    '    4  Lost. The target meaning changes or disappears, even if the head verb remains.\n'
    '       “Peter escorts Marcus out” → “Peter escorts Marcus” is Lost.\n'
    '    5 or u  The target handling is unclear or the PV categories do not apply.\n'
    '  Usability: judge grammar and intelligibility on their own. A natural fragment can be usable.\n'
    '  Core message: preserve the central claim or event. Minor shifts in detail can be acceptable.\n'
    '  Full meaning: preserve meaningful details, participants and roles, negation, and modality.\n\n'
    'Review keys\n'
    '  ? rubric/help   b previous question   p previous pair   s defer   q quit\n'
    '  Enter keeps a displayed answer. At the optional note, Enter saves the pair.\n'
    '  At the note, type b and press Enter to go back to the last question.\n'
    '  Leave the note blank to keep it as-is, or type :clear to remove it.\n'
    '  Rerun the same command to resume the first unfinished pair.'
)


def discard_escape_sequence(descriptor):
    # Allow a standalone Escape key. Once a sequence starts, read through its final byte.
    while select.select([descriptor], [], [], 0.05)[0]:
        introducer = os.read(descriptor, 1)
        if introducer == b'\x1b':
            continue
        if introducer not in (b'[', b'O'):
            return
        byte = os.read(descriptor, 1)
        if introducer == b'[' and byte == b'[':
            # Linux console function keys can begin with ESC [[.
            byte = os.read(descriptor, 1)
        while byte and byte != b'\x1b' and not b'@' <= byte <= b'~':
            byte = os.read(descriptor, 1)
        if byte != b'\x1b':
            return


def read_key(prompt):
    if not sys.stdin.isatty():
        key = input(prompt).strip().lower()
        print()
        return key
    descriptor = sys.stdin.fileno()
    previous = termios.tcgetattr(descriptor)
    try:
        tty.setcbreak(descriptor, termios.TCSANOW)
        print(prompt, end='', flush=True)
        while True:
            key = os.read(descriptor, 1)
            if key == b'\x1b':
                discard_escape_sequence(descriptor)
            elif key.isascii():
                break
    finally:
        termios.tcsetattr(descriptor, termios.TCSADRAIN, previous)
    if key in (b'', b'\x04'):
        raise EOFError
    key = key.decode('ascii')
    print(key if key.isprintable() else '', flush=True)
    return '' if key in ('\r', '\n') else key.lower()


def display_text(text):
    return ''.join(char if char.isprintable() else ' ' for char in text)


def show_text(label, text, width, *, spans=(), styled=False):
    text = display_text(text)
    merged = []
    for left, right in spans:
        if merged and text[merged[-1][1]:left].isspace():
            merged[-1] = merged[-1][0], right
        else:
            merged.append((left, right))

    prefix = label + ': '
    available = max(1, width - len(prefix) - (0 if styled else 2 * len(merged)))
    start = 0
    while start < len(text):
        end = min(start + available, len(text))
        if end < len(text) and text[end] != ' ':
            gap = text.rfind(' ', start + 1, end)
            if gap != -1:
                end = gap
        cursor = start
        pieces = []
        for left, right in merged:
            clip_left, clip_right = max(left, start), min(right, end)
            if clip_left < clip_right:
                pieces.append(text[cursor:clip_left])
                word = text[clip_left:clip_right]
                pieces.append(f'\033[7m{word}\033[0m' if styled else f'[{word}]')
                cursor = clip_right
        pieces.append(text[cursor:end])
        print(prefix + ''.join(pieces))
        prefix = ' ' * len(prefix)
        start = end
        while start < len(text) and text[start] == ' ':
            start += 1


def show_pair(row, spans, position, total, complete, deferred):
    print(f'\nPair {position} of {total}  ·  {complete} complete  ·  {deferred} deferred\n')
    target = row['target_pv']
    if target.casefold() != row['target_pv_lemma'].casefold():
        target += f' (lemma {row["target_pv_lemma"]})'
    if not spans:
        target += ' (span unresolved)'
    width = shutil.get_terminal_size().columns
    styled = sys.stdout.isatty() and os.environ.get('TERM') != 'dumb' and 'NO_COLOR' not in os.environ
    show_text('TGT', target, width)
    show_text('SRC', row['source_sentence'], width, spans=spans, styled=styled)
    show_text('PRP', row['paraphrase_sentence'], width)
    print()


def review_pair(row, has_previous):
    saved = {field: row[field] for field in (*QUESTIONS, 'notes')}
    draft = saved.copy()
    questions = list(QUESTIONS.items())
    step = 0
    while True:
        if step == len(questions):
            hint = 'Enter to save, b to go back'
            if draft['notes']:
                hint += ', :clear to remove'
            note = input(f'Optional note ({hint}) ').strip()
            if note == 'b':
                step -= 1
                continue
            if note:
                draft['notes'] = '' if note == ':clear' else note
            return 'save', {**row, **draft}

        field, (question, choices) = questions[step]
        if draft[field]:
            print(f'Current answer {LABELS[draft[field]]}  ·  Enter to keep')
        key = read_key(f'{step + 1} of {len(questions)}  ·  {question} ')
        if key == '?':
            print(f'\n{REVIEW_HELP}\n')
        elif key == 'b':
            step = max(0, step - 1)
        elif key in ('p', 's', 'q'):
            if key == 'p' and not has_previous:
                print('This is the first pair.')
            elif draft == saved or read_key('Discard unsaved answers? [y/n] ') in ('y', '1'):
                return key, None
        elif key in choices:
            draft[field] = choices[key]
            step += 1
        elif key == '' and draft[field]:
            step += 1
        else:
            print('Choose one of the displayed keys or press ? for help.')


def review(rows, spans, path, save):
    print(f'Reviewer {rows[0]["annotator"]}\nSaving to {path}\n\n'
          f'{REVIEW_HELP}\n\nPress ? to show this help again.')
    pending = {index for index, row in enumerate(rows) if not all(row[field] for field in QUESTIONS)}
    deferred = set()
    position = min(pending, default=None)
    exit_code = 0
    try:
        while pending:
            if position is None:
                noun = 'pair' if len(pending) == 1 else 'pairs'
                print(f'\n{len(pending)} deferred {noun} remaining.')
                key = read_key('r revisit deferred pairs    q quit\n> ')
                if key == 'q':
                    break
                if key == '?':
                    print(f'\n{REVIEW_HELP}\n')
                if key == 'r':
                    deferred.clear()
                    position = min(pending)
                continue

            show_pair(rows[position], spans[position], position + 1, len(rows), len(rows) - len(pending), len(deferred))
            action, updated = review_pair(rows[position], position > 0)
            if action == 'q':
                break
            if action == 'p':
                position -= 1
                continue
            if action == 's' and position in pending:
                deferred.add(position)
            if action == 'save':
                replacement = [*rows[:position], updated, *rows[position + 1:]]
                save(replacement)
                rows = replacement
                pending.discard(position)
                deferred.discard(position)
            position = min(pending - deferred, default=None)
    except EOFError:
        print('\nInput ended.')
    except KeyboardInterrupt:
        print('\nReview interrupted.')
        exit_code = 130
    print(f'\n{len(rows) - len(pending)} of {len(rows)} pairs complete. Saved to {path}')
    return exit_code
