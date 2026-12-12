"""Allow ``python -m ai_trader``."""

import sys

from ai_trader.cli.main import main

if __name__ == "__main__":
    sys.exit(main())
