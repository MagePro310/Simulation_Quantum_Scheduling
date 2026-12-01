"""Progress messages of the qsched package, through the standard `logging` module.

Library code reports what it is doing with a module logger instead of `print`:

    from qsched.log import get_logger
    logger = get_logger(__name__)
    logger.info("Cutting job4 ...")

so a caller can silence or filter it: `qsched.log.set_level("WARNING")`, the CLIs'
`--quiet`, or any `logging` configuration of the "qsched" logger. Output meant for the
user (the CLIs, the result report, the execution timeline) still uses `print`.

By default the "qsched" logger writes INFO and above to standard output with no prefix,
so messages look exactly as `print` wrote them. They go to whatever `sys.stdout` is
when they are logged: `SchedulePhase` holds an algorithm's output back while it times
the algorithm, and log messages are held back with it.
"""

from __future__ import annotations

import argparse
import logging
import sys
from typing import TextIO

PACKAGE_LOGGER = "qsched"


class _CurrentStdoutHandler(logging.StreamHandler):
    """A StreamHandler bound to the current `sys.stdout`, not the one at creation time."""

    def __init__(self) -> None:
        super().__init__()

    @property
    def stream(self) -> TextIO:
        return sys.stdout

    @stream.setter
    def stream(self, value: TextIO) -> None:
        pass  # always the current sys.stdout


def _configure() -> None:
    logger = logging.getLogger(PACKAGE_LOGGER)
    if any(isinstance(handler, _CurrentStdoutHandler) for handler in logger.handlers):
        return
    handler = _CurrentStdoutHandler()
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False


def get_logger(name: str) -> logging.Logger:
    """The logger for a qsched module (pass `__name__`)."""
    return logging.getLogger(name)


def banner(title: str) -> str:
    """A section title between two rules of `=`, for the start of a step in the log."""
    return "\n" + "=" * 65 + "\n  " + title + "\n" + "=" * 65


def add_quiet_option(parser: argparse.ArgumentParser) -> None:
    """Add -q / --quiet to a CLI's argparse parser; call `apply_quiet_option(args)` after parsing."""
    parser.add_argument(
        "-q",
        "--quiet",
        action="store_true",
        help="Hide progress messages (input, cutting, files written); results are still printed",
    )


def apply_quiet_option(args: argparse.Namespace) -> None:
    """Hide INFO messages if the CLI was run with --quiet."""
    if getattr(args, "quiet", False):
        set_level(logging.WARNING)


def set_level(level: int | str) -> None:
    """Show only messages of this level and above, e.g. "WARNING" to hide progress messages."""
    logging.getLogger(PACKAGE_LOGGER).setLevel(level)


_configure()
