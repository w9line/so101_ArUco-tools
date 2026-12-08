from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

import pytest


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the frozen 20-node ArUco test set.")
    parser.add_argument("--collect-only", action="store_true", help="validate node IDs without executing tests")
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[1]
    nodes = [line.strip() for line in (repo / "docs/20-tests.txt").read_text(encoding="utf-8").splitlines() if "::" in line]
    if len(nodes) != 20 or len(set(nodes)) != 20:
        print(f"expected 20 unique test node IDs, got {len(nodes)}", file=sys.stderr)
        return 2
    os.chdir(repo)
    options = ["-q", "--rootdir", str(repo)]
    if args.collect_only:
        options.insert(0, "--collect-only")
    return int(pytest.main([*options, *nodes]))


if __name__ == "__main__":
    raise SystemExit(main())
