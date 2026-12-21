"""Public command-line entry point."""

from collections.abc import Sequence

from .runtime import cli


def main(argv: Sequence[str] | None = None) -> None:
    cli.main(argv)
