"""Minimal standalone Parquet reader invoked as a fallback when pyarrow is absent.

The ``cad_agent`` conda environment ships CadQuery/OCCT without ``pyarrow``,
while the base Python installation often has ``pyarrow``.  ``futurecad_browser``
spawns this script via subprocess only when ``import pyarrow.parquet`` fails
in-process.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass

import pyarrow.parquet as pq  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Read Parquet metadata or rows as JSON")
    parser.add_argument("--mode", choices=("metadata", "rows"), required=True)
    parser.add_argument("paths", nargs="+")
    args = parser.parse_args()

    if args.mode == "metadata":
        result = []
        for raw_path in args.paths:
            path = Path(raw_path)
            pf = pq.ParquetFile(path)
            result.append(
                {
                    "path": str(path),
                    "num_rows": int(pf.metadata.num_rows),
                    "columns": list(pf.schema_arrow.names),
                }
            )
        sys.stdout.write(json.dumps(result, ensure_ascii=False))
        return 0

    path = Path(args.paths[0])
    pf = pq.ParquetFile(path)
    table = pf.read()
    rows = table.to_pylist()
    sys.stdout.write(json.dumps(rows, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
