"""T2 - the app tokenizer matches the tokenizer used in the official test.

Usage: python t2_tokenizer_equivalence.py <dir with tokenizer files extracted from
roberta_slang_experiment-20261028T160044Z-1-001.zip>
(the official test loaded its tokenizer from that model folder).
"""

import random
import sys

from transformers import AutoTokenizer

from common import TEST_TSV, load_tsv, report, save_json
from preprocessing import clean_text

reference_dir = sys.argv[1]
SAMPLE_SIZE = 2000

app_tok = AutoTokenizer.from_pretrained("models/roberta_tokenizer", local_files_only=True)
ref_tok = AutoTokenizer.from_pretrained(reference_dir, local_files_only=True)

rows = load_tsv(TEST_TSV)
random.Random(42).shuffle(rows)
texts = [r["clean_title"] for r in rows[:SAMPLE_SIZE]]
texts += [clean_text(r["title"]) for r in rows[:SAMPLE_SIZE]]


def encode(tok, text):
    e = tok(text, max_length=96, padding="max_length", truncation=True)
    return e["input_ids"], e["attention_mask"]


diffs = [t for t in texts if encode(app_tok, t) != encode(ref_tok, t)]

results = [
    report("T2a vocabulary size identical",
           len(app_tok) == len(ref_tok), f"app {len(app_tok)} vs reference {len(ref_tok)}"),
    report("T2b identical input_ids and attention_mask",
           not diffs, f"{len(texts) - len(diffs)}/{len(texts)} identical"),
]
save_json("t2_tokenizer_equivalence.json", {
    "results": results,
    "app_tokenizer_class": type(app_tok).__name__,
    "reference_tokenizer_class": type(ref_tok).__name__,
    "differing_examples": diffs[:20],
})
