"""Verify the offline Stage 1 Python environment; no AWS calls are made."""
from __future__ import annotations

import importlib
import importlib.metadata
import sys

PACKAGES = ("pandas", "openpyxl")


def main() -> int:
    ok = sys.version_info >= (3, 11)
    print(f"[{'PASS' if ok else 'FAIL'}] Python {sys.version.split()[0]} (3.11+ required)")
    for name in PACKAGES:
        try:
            importlib.import_module(name)
            version = importlib.metadata.version(name)
            print(f"[PASS] {name} {version}")
        except (ImportError, OSError, importlib.metadata.PackageNotFoundError) as exc:
            print(f"[FAIL] {name}: {type(exc).__name__}")
            ok = False
    if not ok:
        print("Install requirements using the project virtual environment and retry.")
        return 1
    print("All requested setup checks passed. No cloud resources were accessed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
