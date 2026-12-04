"""Build ParaPV source pools and review prompt-grid demonstrations."""
import argparse
from importlib import import_module
import sys

STAGES = ('prepare-paws', 'prepare-magpie', 'prepare-tu-roth', 'prepare-paraamr',
          'prepare-parasci', 'review-demos')

def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(
        prog='python -m parapv.sources', description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            'Commands\n'
            '  prepare-paws     Build an oriented PAWS pool or finalize reviewed demonstrations.\n'
            '  prepare-magpie   Build a pool from the two filtered MAGPIE releases.\n'
            '  prepare-tu-roth  Extract positive examples from the Tu & Roth PVC release.\n'
            '  prepare-paraamr  Scan and prepare the small ParaAMR release.\n'
            '  prepare-parasci  Scan and prepare the aligned ParaSCI splits.\n'
            '  review-demos     Label PAWS demonstration candidates in the terminal.\n\n'
            'Run python -m parapv.sources COMMAND --help for command options.'
        ),
    )
    parser.add_argument('stage', choices=STAGES, metavar='COMMAND', help='Source build or review command.')
    options = parser.parse_args(argv[:1])
    module = import_module("." + options.stage.replace("-", "_") + "_cli", __package__)
    return module.main(argv[1:])


if __name__ == "__main__":
    raise SystemExit(main())
