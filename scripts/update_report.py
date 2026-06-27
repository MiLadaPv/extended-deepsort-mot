#!/usr/bin/env python3
"""Refresh report/REPORT.md section 5 from summary JSON files."""

from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from scripts.run_all_experiments import OFFICIAL_SEQUENCES, update_report


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", default=".")
    p.add_argument("--report", default="report/REPORT.md")
    args = p.parse_args()
    base = os.path.join(args.data_root, "results", "summary_baseline.json")
    ext = os.path.join(args.data_root, "results", "summary_extended.json")
    report = os.path.join(ROOT, args.report)
    update_report(base, ext, report)


if __name__ == "__main__":
    main()
