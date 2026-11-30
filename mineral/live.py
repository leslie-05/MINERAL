"""Run live matcher requests outside the dashboard server process."""
import argparse
import json
from pathlib import Path
import sys

from mineral.matchers import METHODS
from mineral.simulate import SOURCES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=METHODS)
    parser.add_argument("source", choices=SOURCES)
    parser.add_argument("size", type=int)
    parser.add_argument("database_root", type=Path)
    args = parser.parse_args()
    with METHODS[args.method](args.database_root,args.source,args.size) as matcher:
        for line in sys.stdin:
            request = json.loads(line)
            result = matcher.step(request["image"], request["prior"])
            print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
