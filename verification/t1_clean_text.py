"""T1 - clean_text reproduces Fakeddit clean_title (no model needed)."""

from common import TEST_TSV, VAL_TSV, load_tsv, report, save_json
from preprocessing import clean_text

MIN_EXACT_RATE = 0.945  # measured 94.51 % during the audit

FIXED_CASES = [
    ("PsBattle: Man being pulled from a tunnel.", "man being pulled from a tunnel"),
    ("Kicked off Match.com, Guantánamo lifer is worried about his weight",
     "kicked off matchcom guantanamo lifer is worried about his weight"),
    ('"Doenitz salute" (1945)', "doenitz salute"),
    ("Right-Wing Group Seeks Help Rewriting the Bible Because It's Not Conservative Enough",
     "rightwing group seeks help rewriting the bible because its not conservative enough"),
    ("  Multiple   spaces\tand\nlines ", "multiple spaces and lines"),
    ("2024!!!", ""),
]

results = []

rows = load_tsv(VAL_TSV) + load_tsv(TEST_TSV)
exact = sum(clean_text(r["title"]) == r["clean_title"].strip() for r in rows)
rate = exact / len(rows)
results.append(report(
    "T1a reproduction rate on Fakeddit validation + test titles",
    rate >= MIN_EXACT_RATE,
    f"{exact}/{len(rows)} = {rate:.4%} (threshold {MIN_EXACT_RATE:.1%})",
))

already_clean = sum(clean_text(r["clean_title"]) == r["clean_title"].strip() for r in rows)
results.append(report(
    "T1b clean_text leaves an existing clean_title unchanged (apart from edge whitespace)",
    already_clean == len(rows),
    f"{already_clean}/{len(rows)}",
))

failures = [(raw, exp, clean_text(raw)) for raw, exp in FIXED_CASES if clean_text(raw) != exp]
results.append(report(
    "T1c fixed cases", not failures,
    "all matched" if not failures else f"mismatches: {failures}",
))

deterministic = all(clean_text(r["title"]) == clean_text(r["title"]) for r in rows[:5000])
results.append(report("T1d deterministic", deterministic))

save_json("t1_clean_text.json", {"results": results, "rows_checked": len(rows)})
