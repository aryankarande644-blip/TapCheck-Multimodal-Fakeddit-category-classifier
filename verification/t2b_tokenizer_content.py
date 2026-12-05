"""T2b - tokenizer equivalence by content (fallback for T2).

T2 could not load the reference tokenizer.json because it was saved by a newer
`tokenizers` release than the one in TapCheck/venv (0.19.1). BPE tokenisation is
fully determined by the vocabulary, the merge list and the pipeline settings, so
this test compares those directly, then rebuilds a tokenizer from the reference
vocabulary + merges (format conversion only) and compares token ids.

Usage: python t2b_tokenizer_content.py <dir with the extracted reference tokenizer.json>
"""

import json
import os
import random
import sys

from transformers import AutoTokenizer, RobertaTokenizerFast

from common import TEST_TSV, load_tsv, report, save_json
from preprocessing import clean_text

reference_dir = sys.argv[1]
ref = json.load(open(os.path.join(reference_dir, "tokenizer.json"), encoding="utf-8"))
app_dir = "models/roberta_tokenizer"
app_vocab = json.load(open(os.path.join(app_dir, "vocab.json"), encoding="utf-8"))
app_merges = [
    tuple(line.split(" "))
    for line in open(os.path.join(app_dir, "merges.txt"), encoding="utf-8").read().splitlines()
    if line and not line.startswith("#version")
]

ref_vocab = ref["model"]["vocab"]
ref_merges = [tuple(m) if isinstance(m, list) else tuple(m.split(" ")) for m in ref["model"]["merges"]]

app_full = json.load(open(os.path.join(app_dir, "tokenizer.json"), encoding="utf-8"))
SETTINGS = ["normalizer", "pre_tokenizer", "post_processor", "decoder"]
settings_diff = [k for k in SETTINGS if app_full.get(k) != ref.get(k)]
added_app = sorted((t["id"], t["content"]) for t in app_full.get("added_tokens", []))
added_ref = sorted((t["id"], t["content"]) for t in ref.get("added_tokens", []))

results = [
    report("T2b-1 vocabulary identical", app_vocab == ref_vocab,
           f"app {len(app_vocab)} vs reference {len(ref_vocab)} entries"),
    report("T2b-2 merge list identical (same order)", app_merges == ref_merges,
           f"app {len(app_merges)} vs reference {len(ref_merges)} merges"),
    report("T2b-3 special/added tokens identical", added_app == added_ref, str(added_ref)),
    report("T2b-4 normalizer / pre-tokenizer / post-processor / decoder identical",
           not settings_diff, "differs: " + ", ".join(settings_diff) if settings_diff else "all identical"),
]

# Rebuild the reference tokenizer from its own vocab + merges and compare token ids.
rebuilt_dir = os.path.join(reference_dir, "rebuilt")
os.makedirs(rebuilt_dir, exist_ok=True)
json.dump(ref_vocab, open(os.path.join(rebuilt_dir, "vocab.json"), "w", encoding="utf-8"), ensure_ascii=False)
with open(os.path.join(rebuilt_dir, "merges.txt"), "w", encoding="utf-8") as handle:
    handle.write("#version: 0.2\n" + "\n".join(" ".join(m) for m in ref_merges) + "\n")
ref_tok = RobertaTokenizerFast(
    vocab_file=os.path.join(rebuilt_dir, "vocab.json"),
    merges_file=os.path.join(rebuilt_dir, "merges.txt"),
    add_prefix_space=False, trim_offsets=True,
)
app_tok = AutoTokenizer.from_pretrained(app_dir, local_files_only=True)

rows = load_tsv(TEST_TSV)
random.Random(42).shuffle(rows)
texts = [r["clean_title"] for r in rows[:2000]] + [clean_text(r["title"]) for r in rows[:2000]]


def encode(tok, text):
    e = tok(text, max_length=96, padding="max_length", truncation=True)
    return e["input_ids"], e["attention_mask"]


diffs = [t for t in texts if encode(app_tok, t) != encode(ref_tok, t)]
results.append(report("T2b-5 identical input_ids / attention_mask on 4,000 texts",
                      not diffs, f"{len(texts) - len(diffs)}/{len(texts)} identical"))

save_json("t2b_tokenizer_content.json", {
    "note": "T2 (direct load) could not run: reference tokenizer.json saved by a newer "
            "tokenizers release than TapCheck/venv (0.19.1) can parse.",
    "results": results, "settings_differing": settings_diff, "differing_examples": diffs[:20],
})
