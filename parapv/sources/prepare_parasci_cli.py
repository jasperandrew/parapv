"""Build the parasci source pool."""
from . import external_cli


def main(argv=None):
    return external_cli.main('parasci', argv)
