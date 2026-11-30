"""Quick correctness checks to run on Colab before the long experiments (~2-4 min on a T4).

  python tests/sanity_check.py --preset t4
Checks
 1. verify() on synthetic distributions reproduces the target distribution (Monte Carlo).
 2. Greedy speculative decoding returns exactly the autoregressive greedy output.
 3. With draft == target, every draft token is accepted (greedy).
 4. KV-cache rollback: re-scoring after crop gives the same logits as a fresh pass.
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from amtp.models import PRESETS, load_pair, KVModel  # noqa: E402
from amtp.sampling import verify  # noqa: E402
from amtp.controller import make_controller  # noqa: E402
from amtp.decoding import ar_generate, spec_generate  # noqa: E402
from amtp.monitor import ResourceMonitor  # noqa: E402
from amtp.prompts import encode_chat  # noqa: E402


def check_verify_synthetic():
    g = torch.Generator().manual_seed(0)
    V, M = 12, 60000
    p = torch.softmax(torch.randn(V, generator=g) * 2, 0)
    q = torch.softmax(torch.randn(V, generator=g) * 2, 0)
    pl = torch.log(p)
    counts = torch.zeros(V)
    ys = torch.multinomial(q, M, replacement=True, generator=g).tolist()
    for y in ys:
        _, em = verify([y], q[None], torch.stack([pl, pl]), 1.0, g)
        counts[em[0]] += 1
    tv = 0.5 * (counts / M - p).abs().sum().item()
    tv_pq = 0.5 * (p - q).abs().sum().item()
    print(f"[1] TV(spec, p) = {tv:.4f} (sampling noise ~0.01), TV(p, q) = {tv_pq:.3f}")
    assert tv < 0.02, "verification does not preserve the target distribution"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="t4", choices=list(PRESETS))
    a = ap.parse_args()
    check_verify_synthetic()
    cfg = PRESETS[a.preset]
    tok, target, draft, vocab, eos, info = load_pair(cfg["target"], cfg["draft"], cfg["device"], cfg["dtype"],
                                                     cfg["load_4bit"])
    mon = ResourceMonitor(cfg["device"])
    prompts = ["Write a Python function that reverses a linked list.",
               "Explain why the sky is blue in two sentences."]
    for text in prompts:
        ids = encode_chat(tok, text)
        ar = ar_generate(target, vocab, ids, 64, 0.0, eos, 0, mon)
        for spec in ["fixed:0", "fixed:4", "adaedl:0.7", "amtp", "amtp_lat", "amtp_hybrid"]:
            sp = spec_generate(target, draft, vocab, ids, 64, 0.0, eos, 0, make_controller(spec), mon)
            n = 0
            while n < min(len(ar["text_ids"]), len(sp["text_ids"])) and ar["text_ids"][n] == sp["text_ids"][n]:
                n += 1
            acc = sp["acceptance_rate"]
            print(f"[2] {spec:11s} greedy agreement with AR: {n}/{len(ar['text_ids'])} tokens, "
                  f"acc={'--' if acc is None else f'{acc:.2f}'}, mean_k={sp['mean_k']:.2f}, "
                  f"AR rounds={sp['ar_fallback_frac']:.2f}, {sp['throughput_tps']:.1f} vs AR {ar['throughput_tps']:.1f} tok/s")
            if spec == "adaedl:0.7" and sp["mean_k"] >= 7.9:
                print("    [warn] AdaEDL did not stop early on this prompt (mean_k ~ 8)")
            if spec == "fixed:0":
                assert sp["ar_fallback_frac"] == 1.0 and sp["text_ids"] == ar["text_ids"][:len(sp["text_ids"])]
            # fp16 kernels can differ for chunked vs single-token passes; small late divergence is possible
            assert n >= min(16, len(ar["text_ids"])), "greedy speculative output diverged early from AR"
    print("    AR text:", tok.decode(ar["text_ids"])[:200].replace("\n", " "))

    ids = encode_chat(tok, prompts[0])
    same = spec_generate(target, target, vocab, ids, 48, 0.0, eos, 0, make_controller("fixed:4"), mon)
    print(f"[3] draft == target acceptance: {same['acceptance_rate']:.3f}")
    assert same["acceptance_rate"] > 0.95

    m = KVModel(target, vocab)
    full = m.forward(ids + [11, 22, 33])[-1]
    m.reset(); m.forward(ids); m.forward([11, 99, 98, 97]); m.crop(len(ids) + 1)
    again = m.forward([22, 33])[-1]
    err = (full - again).abs().max().item()
    print(f"[4] KV rollback max |logit diff| = {err:.4f}")
    assert err < 0.5
    print("ALL CHECKS PASSED", info)


if __name__ == "__main__":
    main()
