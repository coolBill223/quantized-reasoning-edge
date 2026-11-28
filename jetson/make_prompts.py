"""Run on the workstation (repo venv): MATH-500 -> jetson/data/math500.jsonl + jetson/data/meta.json.

Each line: idx, id, question, gold (the solution text graded against, as generate.py), prompt_ids (the HF
chat template rendered and tokenized exactly as generate_gguf.py sends it). meta.json holds the forced-answer
strings and their token ids. The Jetson side then needs no tokenizer or datasets library, and llama-server
sees the same token ids as on the workstation. The 1.5B and 7B distills share tokenizer and template.
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
os.chdir(ROOT)

from datasets import load_dataset  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

from generate import DATASETS, PROMPT_SUFFIX, gold_text  # noqa: E402
from generate_gguf import FORCE, FORCE_AFTER_THINK  # noqa: E402

TOKENIZER = "modelzoo/DeepSeek-R1/DeepSeek-R1-Distill-Qwen-1.5B"


def main():
    tok = AutoTokenizer.from_pretrained(TOKENIZER)
    path, kwargs, qfield = DATASETS["MATH-500"]
    ds = load_dataset(path, **kwargs)
    os.makedirs("jetson/data", exist_ok=True)
    with open("jetson/data/math500.jsonl", "w") as f:
        for idx, row in enumerate(ds):
            text = tok.apply_chat_template([{"role": "user", "content": row[qfield] + PROMPT_SUFFIX}],
                                           tokenize=False, add_generation_prompt=True)
            f.write(json.dumps({"idx": idx, "id": row["unique_id"], "question": row[qfield],
                                "gold": gold_text("MATH-500", row),
                                "prompt_ids": tok(text, add_special_tokens=False).input_ids}, ensure_ascii=False) + "\n")
    meta = {"dataset": "MATH-500", "tokenizer": TOKENIZER, "n": len(ds),
            "force": FORCE, "force_ids": tok(FORCE, add_special_tokens=False).input_ids,
            "force_after_think": FORCE_AFTER_THINK,
            "force_after_think_ids": tok(FORCE_AFTER_THINK, add_special_tokens=False).input_ids}
    json.dump(meta, open("jetson/data/meta.json", "w"), indent=1, ensure_ascii=False)
    print(f"wrote {len(ds)} prompts, force ids {meta['force_ids']}")


if __name__ == "__main__":
    main()
