"""How every control script starts and ends."""

from __future__ import annotations

import sys
from typing import Callable

SAFETY_REMINDER = "Keep one hand near power/USB disconnect while testing."
INTERRUPTED_EXIT_CODE = 130


def runScript(main: Callable[[], None]) -> None:
    """Report Ctrl+C and errors in one line, instead of a traceback, and with the exit code they call for."""
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrupted.")
        sys.exit(INTERRUPTED_EXIT_CODE)
    except Exception as error:
        print(f"Error: {error}", file=sys.stderr)
        sys.exit(1)


def awaitClearWorkspace() -> None:
    print(SAFETY_REMINDER)
    input("Press ENTER when the workspace is clear and you are ready...")
