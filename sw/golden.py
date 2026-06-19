#!/usr/bin/env python3
"""Run HuggingFace Qwen2-0.5B (fp32) on a prompt and dump the golden reference:
per-layer hidden states, final-position logits, and a greedy continuation.
Used to validate the NPU instruction-set simulator end-to-end."""
import argparse
import os
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen2-0.5B"
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTDIR = os.path.join(SCRIPT_DIR, "..", "golden")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", default="The capital of France is")
    ap.add_argument("--ngen", type=int, default=12)
    a = ap.parse_args()
    os.makedirs(OUTDIR, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float32).eval()
    ids = tok(a.prompt, return_tensors="pt").input_ids

    with torch.no_grad():
        out = model(ids, output_hidden_states=True)
    logits = out.logits[0]                                   # [seq, vocab]
    hs = torch.stack(out.hidden_states, 0)[:, 0, :, :]       # [L+1, seq, hidden]
    last = logits[-1]
    topv, topi = torch.topk(last, 5)

    with torch.no_grad():
        gen = model.generate(ids, max_new_tokens=a.ngen, do_sample=False)
    gen_ids = gen[0].tolist()

    np.savez(os.path.join(OUTDIR, "golden.npz"),
             input_ids=ids[0].numpy(),
             hidden_states=hs.numpy().astype(np.float32),
             logits_last=last.numpy().astype(np.float32),
             gen_ids=np.array(gen_ids, dtype=np.int64))

    print("prompt    :", repr(a.prompt))
    print("input_ids :", ids[0].tolist())
    print("argmax    : %d  (%r)" % (int(last.argmax()), tok.decode([int(last.argmax())])))
    print("top-5     :", [(int(i), tok.decode([int(i)]), round(float(v), 3))
                          for v, i in zip(topv, topi)])
    print("greedy    :", repr(tok.decode(gen_ids)))
    print("gen_ids   :", gen_ids)
    print("saved -> %s" % os.path.join(os.path.relpath(OUTDIR), "golden.npz"))


if __name__ == "__main__":
    main()
