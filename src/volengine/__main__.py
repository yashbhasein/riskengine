import sys

from .cli import main

if __name__ == "__main__":   # guard needed on Windows, where worker processes re-import the main module
    sys.exit(main())
