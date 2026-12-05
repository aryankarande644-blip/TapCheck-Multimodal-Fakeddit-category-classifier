"""Shared helpers for the Phase 2 inference verification tests (inference only, no training)."""

import csv
import json
import os
import sys

TAPCHECK_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(TAPCHECK_DIR)  # model.py uses paths relative to TapCheck/
if TAPCHECK_DIR not in sys.path:
    sys.path.insert(0, TAPCHECK_DIR)

RESULTS_DIR = os.path.join(TAPCHECK_DIR, "verification", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

DATA_DIR = os.path.join(TAPCHECK_DIR, "dataset", "multimodal_only_samples")
TEST_TSV = os.path.join(DATA_DIR, "multimodal_test_public.tsv")
VAL_TSV = os.path.join(DATA_DIR, "multimodal_validate.tsv")

csv.field_size_limit(10 ** 9)


def load_tsv(path):
    with open(path, encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def save_json(name, payload):
    path = os.path.join(RESULTS_DIR, name)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
    return path


def report(name, passed, details=""):
    status = "PASS" if passed else "FAIL"
    print(f"[{status}] {name}" + (f" - {details}" if details else ""))
    return {"test": name, "status": status, "details": details}
