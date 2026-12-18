"""Scan and validate the dataset from the terminal.

    python -m dataset.check            # scan + print the report
    python -m dataset.check --split    # also (re)build the train/validation/test split
    python -m dataset.check --split --fresh   # re-split from scratch
"""
from __future__ import annotations

import argparse
import sys


def main() -> int:
    from dataset.scanner import scanner
    from dataset.splitter import make_split
    from utils.config import DATASET_DIR, ensure_dirs

    p = argparse.ArgumentParser()
    p.add_argument("--split", action="store_true")
    p.add_argument("--fresh", action="store_true")
    a = p.parse_args()
    ensure_dirs()
    print(f"Scanning {DATASET_DIR} ...")
    report = scanner.scan_blocking(lambda d, t: print(f"\r  analysed {d}/{t}", end="", flush=True))
    print()
    print(f"\n{'class':10s} {'usable':>7s} {'excluded':>9s} {'warnings':>9s} {'participants':>13s}")
    for c in report["classes"]:
        print(f"{c['key']:10s} {c['usable']:7d} {c['excluded']:9d} {c['warnings']:9d} {c['participants']:13d}")
    t = report["totals"]
    print(f"\nTotal usable: {t['usable']}  excluded: {t['excluded']}  participants: {t['participants']}")
    print(f"Balance: {report['balance']['status']} (smallest/largest = {report['balance']['min_max_ratio']:.0%})")
    print(f"Status: {report['status']}\n")
    icons = {"pass": "OK  ", "warn": "WARN", "fail": "FAIL"}
    for chk in report["checks"]:
        print(f"[{icons[chk['status']]}] {chk['label']}: {chk['detail']}")
    if a.split:
        s = make_split(report, fresh=a.fresh)
        print(f"\nSplit mode: {s['mode']}  train={s['totals']['train']} validation={s['totals']['validation']} test={s['totals']['test']}")
        for w in s["warnings"]:
            print("WARNING:", w)
    return 0


if __name__ == "__main__":
    sys.exit(main())
