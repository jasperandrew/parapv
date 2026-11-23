"""Run one of the curated input build stages."""
import argparse
from importlib import import_module
import sys

STAGES = ('curate-paws', 'curate-external', 'filter-source-pvs', 'prepare-paws', 'review-demos', 'validate-paws', 'repair-paws', 'prepare-external', 'prepare-magpie', 'prepare-tu-roth', 'generate-references', 'materialize-references')

def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=STAGES)
    options = parser.parse_args(argv[:1])
    module = import_module("." + options.stage.replace("-", "_") + "_cli", __package__)
    return module.main(argv[1:])


if __name__ == "__main__":
    raise SystemExit(main())
