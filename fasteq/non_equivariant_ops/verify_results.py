"""Reproduce the archived CSVs from JSON samples with the Python standard library."""

import csv
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent


def compare(generated, expected):
    def read(path):
        with path.open(encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))

    rows = read(generated)
    if not rows or rows != read(expected):
        raise ValueError(f"Failed to reproduce {expected}")
    return len(rows)


def check_kernels(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    for name, row in data["variants"].items():
        counts = row.get("by_name", row.get("kernels"))
        if not counts or sum(counts.values()) != row["total"]:
            raise ValueError(f"Inconsistent kernel count for {path} / {name}")


def verify(temp):
    chg, mat = ROOT / "chgnet", ROOT / "matris"
    for folder in (chg, mat):
        check_kernels(folder / "results" / "kernel_counts.json")

    target = temp / "results.csv"
    subprocess.run([sys.executable, chg / "summarize.py", "--output", target], check=True)
    total = compare(target, chg / "results" / target.name)
    for name in ("h100", "fusion", "fusion_full", "compile", "gate", "gate_tiles",
                 "cutlass", "cutlass64", "epi", "epi64", "epilogue", "epilogue_large",
                 "grad1", "speedtiles", "speed_final"):
        src = mat / "results" / f"{name}.json"
        local = temp / src.name
        shutil.copyfile(src, local)
        subprocess.run([sys.executable, mat / "summarize.py", local], check=True)
        total += compare(local.with_suffix(".csv"), src.with_suffix(".csv"))
    print(f"Verified {total} benchmark rows and both kernel profiles.")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        verify(Path(tmp))
