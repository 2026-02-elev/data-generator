# Author: Yongho Ahn <nanhosoft@gmail.com>
"""Allows ``python -m cg_sim ...`` (same entry point as the ``cg-sim`` script)."""
import sys

from .cli import main

if __name__ == "__main__":
    sys.exit(main())
