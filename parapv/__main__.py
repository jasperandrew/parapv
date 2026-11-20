"""Run with python -m parapv. Paid commands are previews unless --run is given."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .annotation import ANNOTATION_MODES, DEFAULT_ANNOTATION_MODE
from .clients import JEV_MODEL, load_env
from .batch import execute as execute_batch
from .batch_materialize import materialize
from .pilot import STYLES, execute_pilot
from .prepare import ROOT, prepare
from .progress import ProgressLogger
from .workflow import execute as execute_legacy


def execute(work, stage, **options):
    return (execute_legacy if stage == 'annotation' else execute_batch)(work, stage, **options)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    for name in ('prepare', 'generate', 'judge', 'repair', 'recover', 'annotate', 'materialize', 'pilot'):
        command = sub.add_parser(name)
        command.add_argument('--work-dir', type=Path, default=ROOT / 'parapv/data',
                             help='Independent snapshot, logs, and exports directory')
        if name in ('generate', 'judge', 'repair', 'recover', 'materialize', 'pilot'):
            command.add_argument('--prompt-mode', choices=('basic', 'pv-span', 'both'),
                                 default='both')
        if name in ('generate', 'judge', 'repair', 'recover'):
            command.add_argument('--prompt-style', choices=STYLES, default=None,
                                 help='Defaults to naturalistic for new runs; otherwise use the saved generation style')
            command.add_argument('--limit', type=int, default=None,
                                 help='Use the first N sources in scope; saved work still counts')
        if name in ('judge', 'repair', 'recover'):
            command.add_argument('--datasets', nargs='+', default=None,
                                 help='Restrict this optional pass, e.g. --datasets paws')
        if name in ('annotate', 'materialize'):
            command.add_argument('--annotation-mode', choices=ANNOTATION_MODES, default=DEFAULT_ANNOTATION_MODE,
                                 help='Classify the full expression or the target word relative to its head')
        if name == 'annotate':
            command.add_argument('--limit', type=int, default=None,
                                 help='Use the first N sources in the selected scope; saved work still counts')
        if name == 'pilot':
            command.add_argument('--pilot-name', default='prompt-grid', help='Separate experiment directory label')
            command.add_argument('--limit', type=int, default=50, help='Total paired sources across datasets')
            command.add_argument('--shots', nargs='+', type=int, default=[0, 1, 5])
            command.add_argument('--styles', nargs='+', choices=STYLES, default=list(STYLES))
            command.add_argument('--seed', type=int, default=42, help='Deterministic demonstration selection seed')
            action = command.add_mutually_exclusive_group()
            action.add_argument('--run', action='store_true', help='Execute paid pilot calls; otherwise preview')
            action.add_argument('--report-only', action='store_true', help='Rebuild reports from frozen saved pilot')
            command.add_argument('--jev-model', default=JEV_MODEL)
            command.add_argument('--jev-endpoint', default=None)
        if name in ('generate', 'judge', 'repair', 'recover', 'annotate'):
            command.add_argument('--scope', choices=('pilot', 'all'), default='pilot')
            command.add_argument('--run', action='store_true', help='Execute paid calls; otherwise preview')
            command.add_argument('--jev-model', default=JEV_MODEL)
            command.add_argument('--jev-endpoint', default=None)
    args = parser.parse_args(argv)
    try:
        if args.command == 'prepare':
            result = prepare(args.work_dir)
        elif args.command == 'materialize':
            result = materialize(args.work_dir, prompt_mode=args.prompt_mode, annotation_mode=args.annotation_mode)
        elif args.command == 'pilot':
            options = dict(name=args.pilot_name, limit=args.limit, shots=tuple(args.shots), styles=tuple(args.styles),
                           prompt_mode=args.prompt_mode, seed=args.seed,
                           jev_model=args.jev_model, jev_endpoint=args.jev_endpoint)
            if args.report_only:
                result = execute_pilot(args.work_dir, report_only=True, **options)
            elif args.run:
                preview = execute_pilot(args.work_dir, **options)
                progress = ProgressLogger(preview)
                progress.start()
                result = execute_pilot(args.work_dir, run=True, on_progress=progress, **options)
                progress.finish(result)
            else:
                result = execute_pilot(args.work_dir, **options)
        else:
            load_env()
            stage = {'generate': 'generation', 'judge': 'judgment', 'repair': 'repair',
                     'recover': 'repair', 'annotate': 'annotation'}[args.command]
            options = dict(scope=args.scope, jev_model=args.jev_model, jev_endpoint=args.jev_endpoint,
                           prompt_mode=getattr(args, 'prompt_mode', 'basic'))
            if args.command in ('generate', 'judge', 'repair', 'recover'):
                options['prompt_style'] = args.prompt_style
                options['limit'] = args.limit
            if args.command in ('judge', 'repair', 'recover'):
                options['datasets'] = args.datasets
            if args.command == 'annotate':
                options['annotation_mode'] = args.annotation_mode
                options['limit'] = args.limit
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
        return 2 if result.get('unresolved_errors') or result.get('blocked_variants') else 0
    except (ValueError, OSError, KeyError, RuntimeError) as exc:
        print(f'parapv: {exc}', file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print('parapv: interrupted; repeat the command to resume saved progress.', file=sys.stderr, flush=True)
        return 130


if __name__ == '__main__':
    raise SystemExit(main())
