"""Run all A-MTP experiments and write raw results to results/<scenario>.jsonl.

Examples
  python run_experiments.py --preset t4 --quick              # ~30-45 min on a Colab T4
  python run_experiments.py --preset t4                      # full run
  python run_experiments.py --preset t4 --scenarios stable fidelity
  python run_experiments.py --preset smoke --quick --scenarios stable   # pipeline check
"""
import argparse
import json
import os
import platform
import random
import time

import numpy as np
import torch
from tqdm.auto import tqdm

from amtp.models import PRESETS, load_pair, KVModel
from amtp.controller import make_controller
from amtp.decoding import ar_generate, spec_generate, hf_assisted_generate
from amtp.monitor import ResourceMonitor, MemoryPressure, EnergyMeter, NetworkEmulator, GB
from amtp.prompts import load_prompt_set, long_articles, encode_chat
from amtp.sampling import to_probs, verify, exact_step_distribution



def method_name(spec):
    """Name stored in the result records for a method spec."""
    if spec.startswith("fixed:"):
        return "fixed_k" + spec.split(":")[1]
    if spec == "hf_assisted":
        return "hf_assisted_heuristic"
    if spec.startswith("adaedl:"):
        return f"adaedl_l{float(spec.split(':')[1]):g}"
    return spec
ALL_SCENARIOS = ["stable", "memory", "acceptance", "workload", "ablation", "sensitivity", "fidelity", "edgecloud"]


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="t4", choices=list(PRESETS))
    ap.add_argument("--target"); ap.add_argument("--draft")
    ap.add_argument("--out", default="results")
    ap.add_argument("--scenarios", nargs="+", default=["stable", "memory", "acceptance", "workload",
                                                       "ablation", "fidelity"])
    ap.add_argument("--quick", action="store_true", help="fewer prompts / shorter outputs")
    ap.add_argument("--prompt_set", default="specbench", choices=["specbench", "default"],
                    help="specbench: the 6 Spec-Bench subtasks; default: HumanEval/GSM8K/CNN-DM/Alpaca")
    ap.add_argument("--max_prompt_tokens", type=int, default=1536)
    ap.add_argument("--repeats", type=int, default=None, help="seeds per (method, prompt) in Scenario 1")
    ap.add_argument("--resume", action="store_true", help="skip jobs already in the result files")
    ap.add_argument("--n_per_domain", type=int, default=None)
    ap.add_argument("--max_new", type=int, default=None)
    ap.add_argument("--temperatures", type=float, nargs="+", default=None)
    ap.add_argument("--fixed_ks", type=int, nargs="+", default=None)
    ap.add_argument("--k_max", type=int, default=8)
    ap.add_argument("--alpha", type=float, default=0.3)
    ap.add_argument("--tau_l", type=float, default=0.4)
    ap.add_argument("--tau_h", type=float, default=0.7)
    ap.add_argument("--adaedl_lambda0", type=float, default=0.7,
                    help="initial AdaEDL threshold for single-variant runs and for the hybrid")
    ap.add_argument("--adaedl_lambdas", type=float, nargs="+", default=[0.5, 0.7, 0.9],
                    help="AdaEDL initial thresholds compared in Scenario 1 (best one reported)")
    ap.add_argument("--workload_prompt_lens", type=int, nargs="+", default=[64, 512, 1536])
    ap.add_argument("--workload_out_lens", type=int, nargs="+", default=None)
    ap.add_argument("--m_safe_gb", type=float, default=None)
    ap.add_argument("--pressure_period", type=int, default=32, help="generated tokens ON / OFF for the ballast")
    ap.add_argument("--net_period", type=int, default=32, help="tokens per RTT level in the varying-RTT condition")
    ap.add_argument("--fidelity_samples", type=int, default=None)
    ap.add_argument("--no_hf", action="store_true", help="skip the HF assisted-generation baseline")
    ap.add_argument("--threads", type=int, default=None, help="CPU threads (edge emulation)")
    ap.add_argument("--seed", type=int, default=1234)
    a = ap.parse_args()
    q = a.quick
    a.n_per_domain = a.n_per_domain or (3 if q else 10)
    a.repeats = a.repeats or 1
    a.max_new = a.max_new or (128 if q else 256)
    a.temperatures = a.temperatures if a.temperatures is not None else ([0.0] if q else [0.0, 1.0])
    a.fixed_ks = a.fixed_ks or ([2, 4, 6, 8] if q else [1, 2, 3, 4, 6, 8])
    a.fidelity_samples = a.fidelity_samples or (200 if q else 500)
    a.workload_out_lens = a.workload_out_lens or ([64, 256] if q else [64, 256, 512])
    return a


class Runner:
    def __init__(self, a):
        self.a = a
        cfg = dict(PRESETS[a.preset])
        if a.target: cfg["target"] = a.target
        if a.draft: cfg["draft"] = a.draft
        if cfg["device"] == "cuda" and not torch.cuda.is_available():
            raise SystemExit("CUDA not available: switch the Colab runtime to GPU or use --preset cpu_edge")
        if a.threads:
            torch.set_num_threads(a.threads)
        self.cfg = cfg
        self.tok, self.target, self.draft, self.vocab, self.eos, info = load_pair(
            cfg["target"], cfg["draft"], cfg["device"], cfg["dtype"], cfg["load_4bit"])
        self.dev = cfg["device"]
        self.mon = ResourceMonitor(self.dev)
        self.energy = EnergyMeter(self.dev)
        self.m_safe = int((a.m_safe_gb if a.m_safe_gb else (1.0 if self.dev == "cuda" else 2.0)) * GB)
        os.makedirs(a.out, exist_ok=True)
        env = dict(info, preset=a.preset, args=vars(a), python=platform.python_version(),
                   cpu=platform.processor() or platform.machine(), cpu_threads=torch.get_num_threads(),
                   ram_gb=round(__import__("psutil").virtual_memory().total / GB, 1),
                   gpu=torch.cuda.get_device_name(0) if self.dev == "cuda" else None,
                   gpu_mem_gb=round(torch.cuda.get_device_properties(0).total_memory / GB, 1)
                   if self.dev == "cuda" else None,
                   energy_available=self.energy.h is not None, m_safe_gb=self.m_safe / GB,
                   started=time.strftime("%Y-%m-%d %H:%M:%S"))
        json.dump(env, open(f"{a.out}/env.json", "w"), indent=1)
        print(json.dumps(env, indent=1))
        sets = load_prompt_set(a.prompt_set, a.n_per_domain, a.seed)
        self.domains = list(sets)
        self.prompts = {d: [encode_chat(self.tok, t, max_prompt_tokens=a.max_prompt_tokens) for t in v]
                        for d, v in sets.items()}
        json.dump({d: len(v) for d, v in self.prompts.items()}, open(f"{a.out}/prompt_counts.json", "w"))
        self.warmup()

    # ------------------------------------------------------------------ helpers
    def ctrl(self, spec, **kw):
        params = dict(alpha=self.a.alpha, tau_l=self.a.tau_l, tau_h=self.a.tau_h)
        params.update(kw)
        k_max = params.pop("k_max", self.a.k_max)
        if spec.startswith("adaedl"):
            return make_controller(spec, k_max=k_max, lambda0=self.a.adaedl_lambda0)
        if spec == "amtp_hybrid":
            params["lambda0"] = self.a.adaedl_lambda0
        return make_controller(spec, k_max=k_max, m_safe_bytes=self.m_safe, **params)

    def run_method(self, method, ids, temp, seed, max_new, pressure=None, ignore_eos=False,
                   controller=None, reset_controller=True, m_safe_ref=None, net=None):
        if method == "ar":
            return ar_generate(self.target, self.vocab, ids, max_new, temp, self.eos, seed, self.mon,
                               self.energy, ignore_eos, net=net)
        if method == "hf_assisted":
            return hf_assisted_generate(self.target, self.draft, ids, max_new, temp, seed, self.mon,
                                        energy=self.energy, ignore_eos=ignore_eos)
        c = controller or self.ctrl(method)
        return spec_generate(self.target, self.draft, self.vocab, ids, max_new, temp, self.eos, seed, c,
                             self.mon, pressure=pressure, energy=self.energy, ignore_eos=ignore_eos,
                             reset_controller=reset_controller, m_safe_ref=m_safe_ref, net=net)

    def warmup(self):
        ids = encode_chat(self.tok, "Say hello in one sentence.")
        for m in ["ar", "fixed:4", "amtp", "adaedl", "amtp_hybrid"]:
            self.run_method(m, ids, 0.0, 0, 16)
        if not self.a.no_hf:
            try:
                self.run_method("hf_assisted", ids, 0.0, 0, 16)
            except Exception as e:
                print(f"[warn] HF assisted generation unavailable ({e}); skipping that baseline")
                self.a.no_hf = True

    def write(self, name, rec):
        with open(f"{self.a.out}/{name}.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")

    def done_keys(self, name, fields):
        """Keys of finished jobs (for --resume). Without --resume the old file is removed."""
        p = f"{self.a.out}/{name}.jsonl"
        if not os.path.exists(p):
            return set()
        if not self.a.resume:
            os.remove(p)
            return set()
        keys = set()
        for line in open(p):
            try:
                r = json.loads(line)
                keys.add(tuple(r.get(f) for f in fields))
            except json.JSONDecodeError:
                pass
        print(f"[resume] {name}: {len(keys)} finished jobs found")
        return keys

    def methods_main(self):
        m = (["ar"] + [f"fixed:{k}" for k in self.a.fixed_ks] + [f"adaedl:{l:g}" for l in self.a.adaedl_lambdas]
             + ["amtp", "amtp_lat", "amtp_hybrid"])
        return m + ([] if self.a.no_hf else ["hf_assisted"])

    def pressure(self):
        return MemoryPressure(self.mon, self.a.pressure_period,
                              leave_bytes=int(self.m_safe * (0.5 if self.dev == "cuda" else 0.75)))

    # ---------------------------------------------------------------- scenarios
    def stable(self):
        """Scenario 1: stable resources, all methods, all task categories, `repeats` seeds."""
        F = ["method", "domain", "prompt", "temperature", "rep"]
        done = self.done_keys("stable", F)
        jobs = [(t, rep, d, i, m) for t in self.a.temperatures for rep in range(self.a.repeats)
                for d in self.domains for i in range(len(self.prompts[d])) for m in self.methods_main()]
        jobs = [j for j in jobs if (method_name(j[4]), j[2], j[3], j[0], j[1]) not in done]
        for t, rep, d, i, m in tqdm(jobs, desc="stable"):
            r = self.run_method(m, self.prompts[d][i], t, self.a.seed + i + 100003 * rep, self.a.max_new)
            if rep > 0:
                r.pop("rounds", None)
            self.write("stable", dict(scenario="stable", domain=d, prompt=i, temperature=t, rep=rep, **r))

    def _pressure_run(self, name, methods):
        F = ["method", "domain", "prompt"]
        done = self.done_keys(name, F)
        pr = self.pressure()
        jobs = [(d, i, m) for d in self.domains for i in range(len(self.prompts[d])) for m in methods
                if (method_name(m), d, i) not in done]
        for d, i, m in tqdm(jobs, desc=name):
            pr.calibrate()
            r = self.run_method(m, self.prompts[d][i], 0.0, self.a.seed + i, self.a.max_new,
                                pressure=pr, m_safe_ref=self.m_safe)
            self.write(name, dict(scenario=name, domain=d, prompt=i, temperature=0.0, ballast_gb=pr.size / GB, **r))

    def memory(self):
        """Scenario 2: periodic memory pressure (ballast toggled every `pressure_period` generated tokens)."""
        self._pressure_run("memory", ["fixed:4", f"fixed:{self.a.k_max}", "adaedl", "amtp", "amtp_lat",
                                      "amtp_hybrid"])

    def ablation(self):
        """Ablation of controller signals under memory pressure."""
        self._pressure_run("ablation", ["fixed:4", "abl_acc", "abl_mem", "abl_acc_mem", "amtp_lat_noar",
                                        "abl_acc_mem_lat", "amtp_hybrid"])

    def acceptance(self):
        """Scenario 3: task-switching stream; controller state persists across prompts."""
        done = self.done_keys("acceptance", ["method", "temperature"])
        n = max(len(v) for v in self.prompts.values())
        order = [(d, i) for i in range(n) for d in self.domains if i < len(self.prompts[d])]
        methods = ["ar", "fixed:2", "fixed:4", f"fixed:{self.a.k_max}", "adaedl", "amtp", "amtp_lat", "amtp_hybrid"]
        for t in self.a.temperatures:
            for m in methods:
                if (method_name(m), t) in done:
                    continue  # (a partially finished stream is re-run from the start below)
                c = None if m == "ar" else self.ctrl(m)
                recs = []
                for pos, (d, i) in enumerate(tqdm(order, desc=f"acceptance {m} T={t}")):
                    r = self.run_method(m, self.prompts[d][i], t, self.a.seed + i, self.a.max_new,
                                        controller=c, reset_controller=(pos == 0))
                    recs.append(dict(scenario="acceptance", domain=d, prompt=i, stream_pos=pos, temperature=t, **r))
                for r in recs:  # written only when the whole stream is finished
                    self.write("acceptance", r)

    def workload(self):
        """Scenario 4: prompt length x output length grid (fixed output length, EOS ignored)."""
        F = ["method", "prompt_len_target", "out_len", "prompt"]
        done = self.done_keys("workload", F)
        n = 2 if self.a.quick else 3
        arts = long_articles(n, self.a.seed)
        methods = ["ar", "fixed:4", "adaedl", "amtp", "amtp_lat", "amtp_hybrid"]
        p_lens, o_lens = self.a.workload_prompt_lens, self.a.workload_out_lens
        jobs = [(pl, ol, j, m) for pl in p_lens for ol in o_lens for j in range(n) for m in methods
                if (method_name(m), pl, ol, j) not in done]
        for pl, ol, j, m in tqdm(jobs, desc="workload"):
            ids = encode_chat(self.tok, "Continue the following text.\n\n" + arts[j], max_prompt_tokens=pl)
            r = self.run_method(m, ids, 0.0, self.a.seed + j, ol, ignore_eos=True)
            r.pop("rounds", None)
            self.write("workload", dict(scenario="workload", prompt_len_target=pl, out_len=ol, prompt=j,
                                        temperature=0.0, **r))

    def edgecloud(self):
        """Scenario 5: draft model on the edge device, target model behind an emulated network link.
        Every target call (verification or AR step) costs one round trip; 'ar' is cloud-only generation
        (one request round trip, then streamed tokens). RTT levels are fixed or time-varying."""
        F = ["method", "condition", "domain", "prompt"]
        done = self.done_keys("edgecloud", F)
        conds = [("rtt20", [20]), ("rtt50", [50]), ("rtt100", [100]), ("varying", [20, 100, 50])]
        methods = ["ar", "fixed:1", "fixed:2", "fixed:4", "fixed:8", "adaedl", "amtp", "amtp_lat", "amtp_hybrid"]
        jobs = [(c, r, d, i, m) for c, r in conds for d in self.domains for i in range(len(self.prompts[d]))
                for m in methods if (method_name(m), c, d, i) not in done]
        for c, r, d, i, m in tqdm(jobs, desc="edgecloud"):
            net = NetworkEmulator(r, period_tokens=self.a.net_period, jitter=0.1, seed=self.a.seed + i)
            out = self.run_method(m, self.prompts[d][i], 0.0, self.a.seed + i, self.a.max_new, net=net)
            self.write("edgecloud", dict(scenario="edgecloud", condition=c, rtts_ms=r, domain=d, prompt=i,
                                         temperature=0.0, **out))

    def sensitivity(self):
        """Sensitivity of A-MTP to thresholds, smoothing factor and k_max (stable resources)."""
        self.done_keys("sensitivity", ["method"])
        grid = [dict(tau_l=tl, tau_h=th, alpha=al, k_max=self.a.k_max)
                for tl, th in [(0.2, 0.5), (0.3, 0.6), (0.4, 0.7), (0.5, 0.8), (0.6, 0.9)]
                for al in [0.1, 0.3, 0.6]]
        grid += [dict(tau_l=self.a.tau_l, tau_h=self.a.tau_h, alpha=self.a.alpha, k_max=km) for km in [4, 12, 16]]
        n = min(2, self.a.n_per_domain)
        jobs = [(g, d, i) for g in grid for d in self.domains for i in range(min(n, len(self.prompts[d])))]
        for g, d, i in tqdm(jobs, desc="sensitivity"):
            c = make_controller("amtp", k_max=g["k_max"], m_safe_bytes=self.m_safe,
                                alpha=g["alpha"], tau_l=g["tau_l"], tau_h=g["tau_h"])
            r = self.run_method("amtp", self.prompts[d][i], 0.0, self.a.seed + i, self.a.max_new, controller=c)
            r.pop("rounds", None)
            self.write("sensitivity", dict(scenario="sensitivity", domain=d, prompt=i, **g, **r))

    @torch.inference_mode()
    def fidelity(self):
        """Output-fidelity tests (sampling, T=1): exact one-step check, Monte-Carlo test of the
        verification routine, and end-to-end marginal comparison against target-only sampling."""
        from scipy.stats import chisquare
        if os.path.exists(f"{self.a.out}/fidelity.jsonl"):
            os.remove(f"{self.a.out}/fidelity.jsonl")
        dev = next(self.target.parameters()).device
        T = 1.0
        # (a) closed-form check on many real prefixes
        tm, dm = KVModel(self.target, self.vocab), KVModel(self.draft, self.vocab)
        prefixes = []
        for d in self.domains:
            for i in range(min(2, len(self.prompts[d]))):
                r = ar_generate(self.target, self.vocab, self.prompts[d][i], 32, 0.0, self.eos, 0, self.mon)
                prefixes.append(self.prompts[d][i] + r["text_ids"])
        errs, tvs_pq = [], []
        for seq in tqdm(prefixes, desc="fidelity exact"):
            tm.reset(); dm.reset()
            p_all = to_probs(tm.forward(seq), T)
            q_all = to_probs(dm.forward(seq), T)
            for j in range(len(seq) - 32, len(seq)):
                p, q = p_all[j].double(), q_all[j].double()
                out = exact_step_distribution(p, q)
                errs.append(0.5 * (out - p).abs().sum().item())
                tvs_pq.append(0.5 * (p - q).abs().sum().item())
        self.write("fidelity", dict(test="exact_one_step", n_positions=len(errs), max_tv_out_vs_p=max(errs),
                                    mean_tv_out_vs_p=float(np.mean(errs)), mean_tv_p_vs_q=float(np.mean(tvs_pq)),
                                    mean_acceptance_1_minus_tv=1 - float(np.mean(tvs_pq))))
        # (b) Monte-Carlo through the actual verify() routine
        M = self.a.fidelity_samples * 40
        gen = torch.Generator(device=dev).manual_seed(self.a.seed)
        for pi, seq in enumerate(prefixes[:4]):
            tm.reset(); dm.reset()
            pl = tm.forward(seq, keep=1)[-1]
            q = to_probs(dm.forward(seq, keep=1)[-1], T)
            p = to_probs(pl, T)
            p_logits = torch.stack([pl, pl])  # bonus row unused when k=1 is rejected; harmless if accepted
            counts = torch.zeros(self.vocab, dtype=torch.long)
            ys = torch.multinomial(q, M, replacement=True, generator=gen).tolist()
            for y in ys:
                _, em = verify([y], q[None], p_logits, T, gen)
                counts[em[0]] += 1
            direct = torch.bincount(torch.multinomial(p, M, replacement=True, generator=gen).cpu(),
                                    minlength=self.vocab)
            pc = p.double().cpu()
            emp = counts.double() / M
            tv_spec = 0.5 * (emp - pc).abs().sum().item()
            tv_direct = 0.5 * (direct.double() / M - pc).abs().sum().item()
            # chi-square over tokens with expected count >= 5, remaining mass pooled
            exp = pc * M
            big = exp >= 5
            obs_b = torch.cat([counts.double()[big], counts.double()[~big].sum()[None]])
            exp_b = torch.cat([exp[big], exp[~big].sum()[None]])
            keep = exp_b > 0
            chi = chisquare(obs_b[keep].numpy(), exp_b[keep].numpy() * obs_b[keep].sum().item() / exp_b[keep].sum().item())
            self.write("fidelity", dict(test="monte_carlo_verify", prefix=pi, samples=M,
                                        tv_spec_vs_p=tv_spec, tv_direct_vs_p=tv_direct,
                                        tv_p_vs_q=0.5 * (p - q).abs().sum().item(),
                                        chi2_pvalue=float(chi.pvalue), chi2_bins=int(keep.sum())))
        # (c) end-to-end: per-position token marginals, AR vs A-MTP vs a second AR run
        N, L = self.a.fidelity_samples, 4
        for pi in tqdm(range(3), desc="fidelity e2e"):
            ids = self.prompts[self.domains[pi % len(self.domains)]][0]
            samp = {}
            for tag, m, off in [("ar_a", "ar", 0), ("ar_b", "ar", 10 ** 6), ("amtp", "amtp", 2 * 10 ** 6)]:
                seqs = []
                for s in range(N):
                    r = self.run_method(m, ids, T, self.a.seed + off + s, L, ignore_eos=True)
                    seqs.append(r["text_ids"][:L])
                samp[tag] = seqs
            for pos in range(L):
                def hist(tag):
                    h = {}
                    for sq in samp[tag]:
                        if len(sq) > pos:
                            h[sq[pos]] = h.get(sq[pos], 0) + 1
                    return h
                ha, hb, hs = hist("ar_a"), hist("ar_b"), hist("amtp")
                def tv(x, y):
                    keys = set(x) | set(y); nx, ny = sum(x.values()), sum(y.values())
                    return 0.5 * sum(abs(x.get(k, 0) / nx - y.get(k, 0) / ny) for k in keys)
                self.write("fidelity", dict(test="end_to_end", prompt=pi, position=pos, samples=N,
                                            tv_ar_vs_amtp=tv(ha, hs), tv_ar_vs_ar=tv(ha, hb)))


FINGERPRINT_KEYS = ["preset", "target", "draft", "seed", "prompt_set", "max_new", "max_prompt_tokens", "k_max",
                    "alpha", "tau_l", "tau_h", "adaedl_lambda0", "threads"]


def check_fingerprint(a):
    """Refuse to mix results from different code versions or settings in one output folder."""
    import amtp
    fp = {k: getattr(a, k) for k in FINGERPRINT_KEYS}
    fp["code_version"] = amtp.__version__
    p = f"{a.out}/run_config.json"
    if os.path.exists(p):
        old = json.load(open(p))
        diff = {k: (old.get(k), v) for k, v in fp.items() if old.get(k) != v}
        if diff and a.resume:
            raise SystemExit(f"--resume refused: {a.out} holds results from different settings {diff}. "
                             f"Use a new --out folder.")
    elif a.resume and any(f.endswith(".jsonl") for f in os.listdir(a.out)):
        raise SystemExit(f"--resume refused: {a.out} holds results without run_config.json "
                         f"(older code version). Use a new --out folder.")
    json.dump(fp, open(p, "w"), indent=1)


def main():
    a = parse()
    os.makedirs(a.out, exist_ok=True)
    check_fingerprint(a)
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    try:
        run = Runner(a)
    except Exception:
        import traceback
        with open(f"{a.out}/errors.log", "a") as f:
            f.write(f"=== setup {time.strftime('%Y-%m-%d %H:%M:%S')}\n{traceback.format_exc()}\n")
        raise
    t0 = time.time()
    for s in a.scenarios:
        if s not in ALL_SCENARIOS:
            raise SystemExit(f"unknown scenario {s}")
        ts = time.time()
        try:
            getattr(run, s)()
            print(f"[done] {s} in {(time.time() - ts) / 60:.1f} min")
        except Exception:
            import traceback
            msg = traceback.format_exc()
            print(f"[FAILED] {s}\n{msg}")
            with open(f"{a.out}/errors.log", "a") as f:
                f.write(f"=== {s} {time.strftime('%Y-%m-%d %H:%M:%S')}\n{msg}\n")
    print(f"all done in {(time.time() - t0) / 60:.1f} min -> {a.out}/")


if __name__ == "__main__":
    main()
