#!/usr/bin/env python3
"""pp-conv entry point (the image's ENTRYPOINT): python3 pp-conv.py serve"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ppconv.__main__ import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
