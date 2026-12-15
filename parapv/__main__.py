"""Prepare, annotate, generate, export, and manually validate ParaPV."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from parapv.pipeline.annotation import ANNOTATION_MODES, DEFAULT_ANNOTATION_MODE
from parapv.pipeline.clients import JEV_MODEL, load_env
from parapv.pipeline.batch import execute as execute_batch
from parapv.dataset.batch_materialize import materialize
from parapv.dataset.manual_validation import configure_parser as configure_validation, validate
from parapv.pipeline.prompts import STYLES
from parapv.dataset.prepare import prepare
from parapv.tools.paths import OUTPUT, default_path_help
from parapv.tools.progress import ProgressLogger
from parapv.pipeline.workflow import execute as execute_annotation


def execute(work, stage, **options):
    return (execute_annotation if stage == 'annotation' else execute_batch)(work, stage, **options)


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog='python -m parapv', description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            'Run python -m parapv COMMAND --help for command options.\n\n'
            'Other command groups\n'
            '  python -m parapv.sources --help                   Build or review source pools.\n'
            '  python -m parapv.dataset.metrics --help           Score a dataset or archive.\n'
            '  python -m parapv.dataset.jev_meaning --help       Judge meaning preservation.\n'
            '  python -m parapv.dataset.lemmatization --help     Generate target lemmas.\n'
            '  python -m parapv.dataset.mccarthy_frequency --help  Compare lemma frequencies.\n\n'
            'See parapv/README.md for experiment commands.'
        ),
    )
    sub = parser.add_subparsers(dest='command', required=True, title='commands', metavar='COMMAND')
    commands = {
        'prepare': ('Build a local source snapshot.',
                    'Validate the five pools in parapv/data/prepared and deduplicate sources by exact sentence. '
                    'Write the snapshot, audit, and pilot selection under WORK_DIR/prepared.'),
        'annotate': ('Preview or annotate source constructions with Jev.',
                     'Preview the annotation inputs in a prepared workspace. Add --run to make paid Jev calls. '
                     'Repeat the same command to resume saved work.'),
        'generate': ('Preview or generate GPT paraphrases.',
                     'Preview the selected sources and prompts in a prepared workspace. Add --run to make '
                     'paid OpenAI calls. Repeat the same command to resume saved work.'),
        'materialize': ('Export saved runs or rebuild the final release.',
                        'Write references, annotations, and audit reports under WORK_DIR/exports. '
                        'A complete paired run produces the dataset files. Use --from-final with --metrics-run '
                        'to rebuild the revised release from committed runs. This command uses local files only.'),
    }
    for name, (summary, description) in commands.items():
        command = sub.add_parser(name, help=summary, description=description)
        command.add_argument('--work-dir', type=Path, default=OUTPUT,
                             help='Workspace for the prepared snapshot, saved runs, and exports '
                                  f'{default_path_help(OUTPUT)}')
        if name in ('generate', 'materialize'):
            command.add_argument('--prompt-mode', choices=('basic', 'pv-span', 'both'),
                                 default='both', help='Use sentence-level paraphrasing, target-span '
                                                      'paraphrasing, or both (default: %(default)s).')
        if name == 'generate':
            command.add_argument('--prompt-style', choices=STYLES, default=None,
                                 help='Prompt wording style. Defaults to naturalistic for a new run or the '
                                      'saved style when resuming.')
            command.add_argument('--limit', type=int, default=None,
                                 metavar='N', help='Use the first N eligible sources in scope, including '
                                                   'sources with saved results. By default, use the full scope.')
        if name in ('annotate', 'materialize'):
            command.add_argument('--annotation-mode', choices=ANNOTATION_MODES, default=DEFAULT_ANNOTATION_MODE,
                                 help='Select full-expression classification or particle-relative-to-head '
                                      'classification (default: %(default)s).')
        if name == 'materialize':
            command.add_argument('--from-final', action='store_true',
                                 help='Replay committed annotation, generation, and meaning scores and apply '
                                      'release decisions. Requires --metrics-run and the default modes.')
            command.add_argument('--lemma-corrections', type=Path, metavar='CSV',
                                 help='Approved lemma corrections for --from-final '
                                      '(default: parapv/data/release/lemma-corrections.csv).')
            command.add_argument('--exclusions', type=Path, metavar='CSV',
                                 help='Approved source exclusions for --from-final '
                                      '(default: parapv/data/release/exclusions.csv).')
            command.add_argument('--metrics-run', type=Path, metavar='DIR',
                                 help='Completed full revised archive metrics directory. Required with --from-final.')
            command.add_argument('--meaning-run', metavar='NAME',
                                 help='Attach a completed run from WORK_DIR/meaning-runs to a regular paired '
                                      'export. Requires --prompt-mode both.')
        if name == 'annotate':
            command.add_argument('--limit', type=int, default=None, metavar='N',
                                 help='Use the first N sources in scope, including sources with saved results. '
                                      'By default, use the full scope.')
            command.add_argument('--jev-model', default=JEV_MODEL,
                                 help='Jev model for source annotation (default: %(default)s).')
            command.add_argument('--jev-endpoint', default=None, metavar='URL',
                                 help='Jev annotation URL. Defaults to JEV_API_URL or the built-in Jev endpoint.')
        if name in ('generate', 'annotate'):
            key = 'JEV_API_KEY or JEVMODEL_API_KEY' if name == 'annotate' else 'OPENAI_API_KEY'
            command.add_argument('--scope', choices=('pilot', 'all'), default='pilot',
                                 help='Use the saved pilot selection or the full eligible source pool '
                                      '(default: %(default)s).')
            command.add_argument('--run', action='store_true',
                                 help=f'Make paid calls and save results. Requires {key}. The default is a preview.')
    configure_validation(sub.add_parser('validate', help='Review released paraphrases and save human judgments.'))
    args = parser.parse_args(argv)
    try:
        if args.command == 'validate':
            return validate(args)
        if args.command == 'prepare':
            result = prepare(args.work_dir)
        elif args.command == 'materialize':
            if args.from_final:
                from parapv.dataset.release_revision import DEFAULT_CORRECTIONS, DEFAULT_EXCLUSIONS

                args.lemma_corrections = args.lemma_corrections or DEFAULT_CORRECTIONS
                args.exclusions = args.exclusions or DEFAULT_EXCLUSIONS
            result = materialize(args.work_dir, prompt_mode=args.prompt_mode, annotation_mode=args.annotation_mode,
                                 meaning_run=args.meaning_run, from_final=args.from_final, metrics_run=args.metrics_run,
                                 lemma_corrections=args.lemma_corrections, exclusions=args.exclusions)
        else:
            load_env()
            stage = {'generate': 'generation', 'annotate': 'annotation'}[args.command]
            options = dict(scope=args.scope, limit=args.limit,
                           prompt_mode=getattr(args, 'prompt_mode', 'basic'))
            if args.command == 'generate':
                options['prompt_style'] = args.prompt_style
            else:
                options.update(jev_model=args.jev_model, jev_endpoint=args.jev_endpoint,
                               annotation_mode=args.annotation_mode)
            if args.run:
                preview = execute(args.work_dir, stage, run=False, **options)
                progress = ProgressLogger(preview)
                progress.start()
                result = execute(args.work_dir, stage, run=True, on_progress=progress, **options)
                progress.finish(result)
            else:
                result = execute(args.work_dir, stage, run=False, **options)
        print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
        # A service failure remains resumable but should be visible to shell automation.
        return 2 if result.get('unresolved_errors') else 0
    except (ValueError, OSError, KeyError, RuntimeError) as exc:
        print(f'parapv: {exc}', file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print('parapv: interrupted; repeat the command to resume saved progress.', file=sys.stderr, flush=True)
        return 130


if __name__ == '__main__':
    raise SystemExit(main())
