"""Command-line entry point for the RAG application."""

from .cli import CLI
import fire
from fire.core import FireExit
import sys


if __name__ == "__main__":
    try:
        fire.Fire(CLI)
    except KeyboardInterrupt:
        pass
    except (SystemExit, OSError) as e:
        print(e, file=sys.stderr)
    except FireExit:
        pass
    """except BaseException as e:
        print(f"Caught {e.__class__}: {e.__str__()}")"""
