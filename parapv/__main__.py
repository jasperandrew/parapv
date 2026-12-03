"""Run with python -m parapv. Paid commands are previews unless --run is given."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from parapv.pipeline.annotation import ANNOTATION_MODES, DEFAULT_ANNOTATION_MODE
from parapv.pipeline.clients import JEV_MODEL, load_env
from parapv.pipeline.batch import execute as execute_batch
from parapv.dataset.batch_materialize import materialize
from parapv.pipeline.prompts import STYLES
from parapv.dataset.prepare import ROOT, prepare
from parapv.tools.progress import ProgressLogger
from parapv.pipeline.workflow import execute as execute_annotation


def execute(work, stage, **options):
    return (execute_annotation if stage == 'annotation' else execute_batch)(work, stage, **options)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    for name in ('prepare', 'generate', 'annotate', 'materialize'):
        command = sub.add_parser(name)
        command.add_argument('--work-dir', type=Path, default=ROOT / 'parapv/output',
                             help='Independent snapshot, logs, and exports directory')
        if name in ('generate', 'materialize'):
            command.add_argument('--prompt-mode', choices=('basic', 'pv-span', 'both'),
                                 default='both')
        if name == 'generate':
            command.add_argument('--prompt-style', choices=STYLES, default=None,
                                 help='Defaults to naturalistic for new runs; otherwise use the saved generation style')
            command.add_argument('--limit', type=int, default=None,
                                 help='Use the first N sources in scope; saved work still counts')
        if name in ('annotate', 'materialize'):
            command.add_argument('--annotation-mode', choices=ANNOTATION_MODES, default=DEFAULT_ANNOTATION_MODE,
                                 help='Classify the full expression or the target word relative to its head')
        if name == 'materialize':
            command.add_argument('--from-final', action='store_true', help='Replay committed runs with the release corrections and exclusions')
            command.add_argument('--lemma-corrections', type=Path)
            command.add_argument('--exclusions', type=Path)
            command.add_argument('--metrics-run', type=Path, help='Use a completed full archive metrics run')
            command.add_argument('--meaning-run', help='Attach a completed full meaning run to the paired export')
        if name == 'annotate':
            command.add_argument('--limit', type=int, default=None,
                                 help='Use the first N sources in the selected scope; saved work still counts')
        if name in ('generate', 'annotate'):
            command.add_argument('--scope', choices=('pilot', 'all'), default='pilot')
            command.add_argument('--run', action='store_true', help='Execute paid calls; otherwise preview')
            command.add_argument('--jev-model', default=JEV_MODEL)
            command.add_argument('--jev-endpoint', default=None)
    args = parser.parse_args(argv)
    try:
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
            options = dict(scope=args.scope, jev_endpoint=args.jev_endpoint,
                           prompt_mode=getattr(args, 'prompt_mode', 'basic'))
            if args.command == 'generate':
                options['prompt_style'] = args.prompt_style
                options['limit'] = args.limit
            if args.command == 'annotate':
                options['jev_model'] = args.jev_model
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
        return 2 if result.get('unresolved_errors') else 0
    except (ValueError, OSError, KeyError, RuntimeError) as exc:
        print(f'parapv: {exc}', file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print('parapv: interrupted; repeat the command to resume saved progress.', file=sys.stderr, flush=True)
        return 130


if __name__ == '__main__':
    raise SystemExit(main())
