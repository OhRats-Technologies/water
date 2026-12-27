#!/usr/bin/env python3
"""Text for the statistics of `with_feedback.py`, written by a chat model. No dataset is involved.

  PYTHONPATH=. python scripts/pack/write_text.py MODEL --texts 640 --tokens 900 --batch 64 --out TEXT.json

The model first lists subjects, then writes one text per subject, going through the kinds and languages below in turn.
Which experts a model uses, and what its matrices read, depends on the text. So the text has to be sound and of the kinds
the model is used for: a small model that starts from a random word writes nonsense, and packs made from that lose quality.
"""

import argparse
import json
import re

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

KINDS = (
    "an encyclopedia article on {s}, in {l}", "a complete {p} program about {s}, with comments", "a news report on {s}, in {l}",
    "a chapter of a novel in which {s} matters, in {l}", "a worked mathematics or physics problem inspired by {s}, step by step, with formulas",
    "a long conversation in which a user asks an assistant for help with {s}, in {l}", "technical documentation in Markdown for a tool about {s}, with examples and tables",
    "a biography of a person known for {s}, in {l}", "a {p} module about {s} and its unit tests", "a scientific paper on {s}: abstract, method and results, in {l}",
    "the history of {s}, with dates, names and places, in {l}", "a terminal session and the log files of a system about {s}, with the commands used", "a persuasive essay on {s}, in {l}",
    "a JSON API about {s}: its schema, requests and responses", "a debugging session on a {p} project about {s}: the error, the reasoning and the patch", "a practical guide to {s}, in {l}",
)
LANGUAGES = ("English", "English", "English", "Chinese", "English", "Spanish", "English", "French", "English", "German", "English", "Japanese", "English", "Portuguese", "English", "Russian")
PROGRAMMING = ("Python", "TypeScript", "C++", "Rust", "Go", "SQL", "Java", "Bash")


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model")
    ap.add_argument("--texts", type=int, required=True)
    ap.add_argument("--tokens", type=int, required=True, help="of each text, at most")
    ap.add_argument("--batch", type=int, required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(args.model, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).to("cuda").eval()
    torch.manual_seed(0)

    def write(prompts, tokens: int):
        out = []
        for start in range(0, len(prompts), args.batch):
            chats = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True, enable_thinking=False) for p in prompts[start : start + args.batch]]
            batch = tok(chats, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            ids = model.generate(**batch, do_sample=True, temperature=1.0, top_p=0.95, top_k=0, max_new_tokens=tokens, pad_token_id=tok.pad_token_id)
            out += tok.batch_decode(ids[:, batch["input_ids"].shape[1] :], skip_special_tokens=True)
            print(f"{len(out)} of {len(prompts)}", flush=True)
        return out

    areas = ("science", "history", "daily life", "engineering", "arts", "business", "nature", "computing", "sport", "law", "medicine", "geography", "philosophy", "food", "politics", "games")
    lists = write([f"List 60 specific and very different subjects from {a}, one per line, without numbers or comments." for a in areas], 700)
    columns = [[re.sub(r"^[\s\-*\d.)]+", "", line).strip() for line in text.splitlines() if 3 < len(line.strip()) < 90] for text in lists]
    subjects = list(dict.fromkeys(c[i] for i in range(max(map(len, columns))) for c in columns if i < len(c)))
    if len(subjects) < args.texts:
        raise SystemExit(f"the model listed {len(subjects)} subjects, {args.texts} are needed")
    n = len(KINDS)
    prompts = [f"Write {KINDS[i % n].format(s=subjects[i], l=LANGUAGES[(i + i // n) % len(LANGUAGES)], p=PROGRAMMING[(i // n) % len(PROGRAMMING)])}. "
               "Make it long and detailed. Start with the text itself." for i in range(args.texts)]
    texts = write(prompts, args.tokens)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(texts, f, ensure_ascii=False)


if __name__ == "__main__":
    main()
