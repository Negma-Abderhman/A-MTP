"""Turn results/*.jsonl into LaTeX tables, paper figures, and a compact summary.

  python make_report.py --results results --out report
Produces report/tables/*.tex, report/figs/*.pdf|png, report/summary.json, report/summary.md
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"
GRAY, INK, MUTED = "#8a8984", "#1f1f1e", "#6b6a64"
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.grid": True, "grid.color": "#e6e5e0", "grid.linewidth": 0.6,
                     "axes.axisbelow": True, "legend.frameon": False, "savefig.bbox": "tight",
                     "font.family": "serif"})
COL_W = 3.4  # IEEE single-column width (inches)

NAMES = {"ar": "Autoregressive", "amtp": "A-MTP (acc+mem)", "amtp_lat": "A-MTP (acc+mem+lat)",
         "hf_assisted_heuristic": "HF assisted (heuristic)", "adaedl": "AdaEDL",
         "amtp_hybrid": "A-MTP hybrid (+entropy stop)", "amtp_lat_noar": "Acc. + mem. + lat., no AR fallback",
         "abl_acc": "Acceptance only", "abl_mem": "Memory only", "abl_acc_mem": "Acceptance + memory",
         "abl_acc_mem_lat": "Acceptance + memory + latency"}
DOMAIN_NAMES = {"mt_bench": "MT-Bench", "translation": "Transl.", "summarization": "Summ.", "qa": "QA",
                "math_reasoning": "Math", "rag": "RAG", "code": "Code", "math": "Math", "chat": "Chat"}
SERIES = [BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN]


def dname(d):
    return DOMAIN_NAMES.get(d, d.capitalize())


def ci95(v):
    """Mean and 95% t-interval half-width."""
    from scipy.stats import t as tdist
    v = np.asarray([x for x in v if x is not None and not np.isnan(x)], dtype=float)
    if len(v) < 2:
        return (float(v.mean()) if len(v) else np.nan), np.nan
    return float(v.mean()), float(tdist.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)))


def nice(m):
    if m.startswith("adaedl_l"):
        return f"AdaEDL ($\\lambda_0{{=}}{m[8:]}$)"
    if m.startswith("fixed_k"):
        return f"Fixed $k={m[7:]}$"
    return NAMES.get(m, m)


def load(results):
    out = {}
    for p in glob.glob(f"{results}/*.jsonl"):
        rows = [json.loads(l) for l in open(p)]
        out[os.path.basename(p)[:-6]] = pd.DataFrame(rows)
    return out


def add_speedup(df, keys):
    ar = df[df.method == "ar"][keys + ["throughput_tps"]].rename(columns={"throughput_tps": "ar_tps"})
    df = df.merge(ar, on=keys, how="left")
    df["speedup"] = df["throughput_tps"] / df["ar_tps"]
    return df


def fmt(m, s=None, d=2):
    if m is None or (isinstance(m, float) and np.isnan(m)):
        return "--"
    if s is None or np.isnan(s):
        return f"{m:.{d}f}"
    return f"{m:.{d}f}$\\pm${s:.{d}f}"


TAG = {"label": "", "caption": ""}


def latex_table(path, header, rows, caption, label, colspec=None):
    colspec = colspec or ("l" + "c" * (len(header) - 1))
    label = label.replace("tab:", "tab:" + TAG["label"], 1)
    caption = TAG["caption"] + caption
    lines = ["\\begin{table}[t]", "\\centering", f"\\caption{{{caption}}}", f"\\label{{{label}}}",
             "\\footnotesize", "\\setlength{\\tabcolsep}{3pt}", f"\\begin{{tabular}}{{{colspec}}}", "\\toprule",
             " & ".join(header) + " \\\\", "\\midrule"]
    lines += [" & ".join(str(c) for c in r) + " \\\\" for r in rows]
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    open(path, "w").write("\n".join(lines) + "\n")


def method_order(ms):
    def key(m):
        if m == "ar": return (0, 0, "")
        if m.startswith("fixed_k"): return (1, int(m[7:]), "")
        if m.startswith("hf"): return (2, 0, "")
        if m.startswith("adaedl"): return (2, 1, m)
        if m == "amtp": return (3, 0, "")
        if m == "amtp_lat": return (3, 1, "")
        if m == "amtp_hybrid": return (3, 2, "")
        return (4, 0, m)
    return sorted(ms, key=key)


def agg(g):
    def ms(c):
        v = g[c].dropna() if c in g else pd.Series(dtype=float)
        return (v.mean(), v.std()) if len(v) else (np.nan, np.nan)
    return {c: ms(c) for c in ["throughput_tps", "speedup", "ttft_s", "itl_mean_ms", "itl_p95_ms",
                               "acceptance_rate", "mean_k", "tokens_per_round", "peak_mem_mb",
                               "energy_j_per_tok", "controller_overhead_frac", "mem_violations",
                               "ar_fallback_frac"]}


# ---------------------------------------------------------------------------------------------
def per_prompt(df):
    """Average repeats so that every (method, domain, prompt, temperature) is one observation."""
    num = [c for c in ["throughput_tps", "speedup", "ttft_s", "itl_mean_ms", "itl_p95_ms", "acceptance_rate",
                       "mean_k", "tokens_per_round", "peak_mem_mb", "energy_j_per_tok",
                       "controller_overhead_frac", "mem_violations", "ar_fallback_frac"] if c in df]
    return df.groupby(["method", "domain", "prompt", "temperature"], as_index=False)[num].mean()


def significance(pp, T, S, t):
    """Paired Wilcoxon signed-rank tests on per-prompt throughput (adaptive vs. baselines)."""
    from scipy.stats import wilcoxon
    piv = pp.pivot_table(index=["domain", "prompt"], columns="method", values="throughput_tps")
    fixed = [m for m in piv.columns if m.startswith("fixed_k")]
    if not fixed:
        return
    best = max(fixed, key=lambda m: piv[m].mean())
    eds = [m for m in piv.columns if m.startswith("adaedl")]
    refs = [best] + ([max(eds, key=lambda m: piv[m].mean())] if eds else []) + \
        [m for m in ["hf_assisted_heuristic"] if m in piv.columns]
    rows, out = [], {"best_fixed": best}
    for m in [x for x in ["amtp", "amtp_lat", "amtp_hybrid"] if x in piv.columns]:
        for r in refs:
            d = piv[[m, r]].dropna()
            ratio = d[m] / d[r]
            try:
                pval = float(wilcoxon(d[m], d[r]).pvalue)
            except ValueError:
                pval = np.nan
            wins = int((ratio > 1).sum())
            out[f"{m}_vs_{r}"] = dict(n=len(d), mean_ratio=float(ratio.mean()), median_ratio=float(ratio.median()),
                                      wins=wins, p=pval)
            rows.append([nice(m), nice(r), len(d), f"{ratio.mean():.3f}", f"{ratio.median():.3f}",
                         f"{wins}/{len(d)}", "--" if np.isnan(pval) else (f"{pval:.1e}" if pval < 1e-3 else f"{pval:.3f}")])
    S.setdefault("significance", {})[f"T={t}"] = out
    latex_table(f"{T}/significance_T{t:g}.tex", ["Method", "vs.", "$n$", "Mean ratio", "Median", "Wins", "$p$"],
                rows, f"Paired comparison of per-prompt throughput ($T={t:g}$): ratio of the adaptive method to the "
                      f"baseline and two-sided Wilcoxon signed-rank $p$-value. The best fixed length and the best AdaEDL "
                      f"initial threshold are chosen post hoc, which favours the baselines.", f"tab:significance_T{t:g}")


def stable(df, T, F, S):
    if "rep" not in df:
        df["rep"] = 0
    df = add_speedup(df, ["domain", "prompt", "temperature", "rep"])
    raw = df
    df = per_prompt(df)
    S["stable"] = {}
    S["stable_n_prompts"] = int(df[df.method == "ar"].groupby("temperature").size().max())
    S["stable_repeats"] = int(raw.rep.max() + 1)
    for t, dt in df.groupby("temperature"):
        significance(dt, T, S, t)
        rows, summ = [], {}
        for m in method_order(dt.method.unique()):
            a = agg(dt[dt.method == m])
            sp_m, sp_ci = ci95(dt[dt.method == m].speedup)
            a["speedup"] = (sp_m, sp_ci)
            summ[m] = {k: (None if np.isnan(v[0]) else round(float(v[0]), 4)) for k, v in a.items()}
            rows.append([nice(m), fmt(*a["throughput_tps"], 1), fmt(a["speedup"][0], a["speedup"][1], 2),
                         fmt(a["ttft_s"][0] * 1000 if not np.isnan(a["ttft_s"][0]) else np.nan, None, 0),
                         fmt(a["itl_mean_ms"][0], None, 1), fmt(a["itl_p95_ms"][0], None, 1),
                         fmt(a["acceptance_rate"][0], None, 2), fmt(a["mean_k"][0], None, 2),
                         fmt(a["peak_mem_mb"][0] / 1024 if not np.isnan(a["peak_mem_mb"][0]) else np.nan, None, 2),
                         fmt(a["energy_j_per_tok"][0], None, 3),
                         fmt(100 * a["ar_fallback_frac"][0] if not np.isnan(a["ar_fallback_frac"][0]) else np.nan, None, 0)])
        S["stable"][f"T={t}"] = summ
        latex_table(f"{T}/stable_T{t:g}.tex",
                    ["Method", "Tok/s", "Speedup", "TTFT (ms)", "ITL (ms)", "ITL p95", "Acc.", "$\\bar k$",
                     "Mem (GB)", "J/tok", "AR (\\%)"], rows,
                    f"Scenario 1 (stable resources), temperature $T={t:g}$. Mean over all prompts (std for Tok/s); speedup "
                    f"is the mean per-prompt throughput ratio to autoregressive decoding with its 95\\% confidence "
                    f"interval.",
                    f"tab:stable_T{t:g}")
        # per-domain speedup table
        doms = sorted(dt.domain.unique())
        rows = []
        for m in method_order(dt.method.unique()):
            if m == "ar": continue
            r = [nice(m)]
            for d in doms:
                g = dt[(dt.method == m) & (dt.domain == d)]
                r.append(fmt(g.speedup.mean(), None, 2))
            rows.append(r)
        acc_rows = []
        for d in doms:
            g = dt[(dt.method == "fixed_k4") & (dt.domain == d)]
            S.setdefault("domain_acceptance_fixed4", {})[f"T={t}:{d}"] = float(g.acceptance_rate.mean()) if len(g) else None
        latex_table(f"{T}/domain_T{t:g}.tex", ["Method"] + [dname(d) for d in doms], rows,
                    f"Speedup over autoregressive decoding per task category ($T={t:g}$).", f"tab:domain_T{t:g}")

        # figure: speedup vs fixed k with adaptive methods as reference lines
        fx = dt[dt.method.str.startswith("fixed_k")].copy()
        fx["k"] = fx.method.str[7:].astype(int)
        fig, ax = plt.subplots(figsize=(COL_W, 2.2))
        best_ad = max([m for m in ["amtp", "amtp_lat", "amtp_hybrid"] if m in dt.method.unique()] or ["amtp"],
                      key=lambda m: dt[dt.method == m].speedup.mean())
        for d, c in zip(doms, SERIES):
            s = fx[fx.domain == d].groupby("k").speedup.mean()
            ax.plot(s.index, s.values, "-o", color=c, lw=2, ms=4, label=dname(d))
            for m, ls in [(best_ad, "--")]:
                v = dt[(dt.method == m) & (dt.domain == d)].speedup.mean()
                ax.axhline(v, color=c, ls=ls, lw=1)
        ax.axhline(1.0, color=GRAY, lw=1)
        ax.set_xlabel("Fixed speculation length $k$"); ax.set_ylabel("Speedup vs. AR")
        ax.legend(ncol=4, fontsize=6.5, loc="lower left", bbox_to_anchor=(0, 1.0),
                  title=f"solid: fixed $k$   dashed: {nice(best_ad)}", title_fontsize=6.5)
        fig.savefig(f"{F}/speedup_vs_k_T{t:g}.pdf"); fig.savefig(f"{F}/speedup_vs_k_T{t:g}.png", dpi=200)
        plt.close(fig)

    # greedy agreement with AR (lossless check for T=0)
    g0 = raw[(raw.temperature == 0) & (raw.rep == 0)]
    if len(g0):
        ar = g0[g0.method == "ar"].set_index(["domain", "prompt"]).text_ids
        res = {}
        for m in g0.method.unique():
            if m == "ar": continue
            ex, pre = [], []
            for _, r in g0[g0.method == m].iterrows():
                a, b = ar.get((r.domain, r.prompt)), r.text_ids
                if a is None: continue
                ex.append(a == b)
                n = 0
                while n < min(len(a), len(b)) and a[n] == b[n]: n += 1
                pre.append(n / max(len(a), 1))
            res[m] = dict(exact_match=float(np.mean(ex)), mean_prefix_agreement=float(np.mean(pre)))
        S["greedy_agreement_with_ar"] = res


def memory(df, T, F, S, name="memory", caption_extra=""):
    rows, summ = [], {}
    for m in method_order(df.method.unique()):
        g = df[df.method == m]
        rr = pd.DataFrame([x for rs in g.rounds for x in rs])
        k_on = rr[rr.ballast == 1].k.mean() if len(rr) else np.nan
        k_off = rr[rr.ballast == 0].k.mean() if len(rr) else np.nan
        tot_rounds = len(rr)
        viol = g.mem_violations.sum()
        on_rounds = int((rr.ballast == 1).sum()) if len(rr) else 0
        summ[m] = dict(tps=float(g.throughput_tps.mean()), acc=float(g.acceptance_rate.mean()),
                       k_pressure=float(k_on), k_free=float(k_off), violations=int(viol),
                       pressure_rounds=on_rounds, total_rounds=tot_rounds,
                       overhead_frac=float(g.controller_overhead_frac.mean()))
        rows.append([nice(m), fmt(g.throughput_tps.mean(), g.throughput_tps.std(), 1),
                     fmt(g.acceptance_rate.mean(), None, 2), fmt(k_off, None, 2), fmt(k_on, None, 2),
                     f"{int(viol)}/{on_rounds}", fmt(100 * g.controller_overhead_frac.mean(), None, 2)])
    S[name] = summ
    latex_table(f"{T}/{name}.tex",
                ["Method", "Tok/s", "Acc.", "$\\bar k$ (free)", "$\\bar k$ (low mem)", "Unsafe rounds",
                 "Ctrl. ovh. (\\%)"], rows,
                "Behaviour under periodic memory pressure (temperature $T=0$). Unsafe rounds count rounds that "
                "speculated with $k>1$ while free memory was below $m_{\\mathrm{safe}}$, out of all rounds under "
                "pressure." + caption_extra, f"tab:{name}")


def trace_memory(df, F):
    for m in ["amtp", "amtp_lat", "amtp_hybrid", "adaedl"]:
        g = df[df.method == m]
        if not len(g): continue
        r = max(g.rounds, key=len)
        rr = pd.DataFrame(r)
        fig, ax = plt.subplots(2, 1, figsize=(COL_W, 2.6), sharex=True, gridspec_kw=dict(height_ratios=[2, 1]))
        for i in range(len(rr)):
            if rr.ballast[i]:
                for a in ax: a.axvspan(i - 0.5, i + 0.5, color="#f3e1d6", lw=0)
        ax[0].step(range(len(rr)), rr.k, where="mid", color=BLUE, lw=2, label="$k_t$")
        ax[0].plot(range(len(rr)), rr.acc, "o", color=ORANGE, ms=2.5, label="accepted")
        ax[0].set_ylabel("tokens")
        ax[0].legend(ncol=3, fontsize=7, loc="lower left", bbox_to_anchor=(0, 1.0))
        ax[1].plot(range(len(rr)), rr.free_mb / 1024, color=AQUA, lw=2)
        ax[1].set_ylabel("free (GB)"); ax[1].set_xlabel("speculation round")
        fig.savefig(f"{F}/trace_memory_{m}.pdf"); fig.savefig(f"{F}/trace_memory_{m}.png", dpi=200)
        plt.close(fig)


def acceptance(df, T, F, S):
    df = df.copy()
    S["acceptance"] = {}
    for t, dt in df.groupby("temperature"):
        ar_tok = dt[dt.method == "ar"].new_tokens.sum(); ar_s = dt[dt.method == "ar"].total_s.sum()
        rows, summ = [], {}
        for m in method_order(dt.method.unique()):
            g = dt[dt.method == m]
            tps = g.new_tokens.sum() / g.total_s.sum()
            summ[m] = dict(stream_tps=float(tps), stream_speedup=float(tps / (ar_tok / ar_s)),
                           acc=None if g.acceptance_rate.isna().all() else float(g.acceptance_rate.mean()))
            rows.append([nice(m), fmt(tps, None, 1), fmt(tps / (ar_tok / ar_s), None, 2) + "$\\times$",
                         fmt(g.acceptance_rate.mean(), None, 2), fmt(g.mean_k.mean(), None, 2)])
        S["acceptance"][f"T={t}"] = summ
        latex_table(f"{T}/acceptance_T{t:g}.tex", ["Method", "Stream tok/s", "Speedup", "Acc.", "$\\bar k$"], rows,
                    f"Scenario 3: task-switching prompt stream (one prompt of each task in turn, repeated); "
                    f"controller state persists across prompts. $T={t:g}$.", f"tab:acceptance_T{t:g}")
        g = dt[dt.method == ("amtp_hybrid" if "amtp_hybrid" in dt.method.unique() else "amtp_lat")].sort_values("stream_pos")
        if len(g):
            fig, ax = plt.subplots(figsize=(2 * COL_W, 1.8))
            x0 = 0
            cmap = {d: c for d, c in zip(sorted(dt.domain.unique()), SERIES)}
            seen = set()
            for _, r in g.iterrows():
                ks = [z["k"] for z in r.rounds]
                xs = np.arange(x0, x0 + len(ks))
                ax.axvspan(x0 - 0.5, x0 + len(ks) - 0.5, color=cmap[r.domain], alpha=0.15, lw=0,
                           label=None if r.domain in seen else dname(r.domain))
                seen.add(r.domain)
                ax.step(xs, ks, where="mid", color=INK, lw=1.2)
                x0 += len(ks)
            ax.set_xlabel("round (concatenated stream); $k_t=0$ is an autoregressive round"); ax.set_ylabel("$k_t$")
            ax.legend(ncol=6, fontsize=7, loc="lower left", bbox_to_anchor=(0, 1.0))
            fig.savefig(f"{F}/trace_stream_T{t:g}.pdf"); fig.savefig(f"{F}/trace_stream_T{t:g}.png", dpi=200)
            plt.close(fig)


def workload(df, T, F, S):
    df = add_speedup(df, ["prompt_len_target", "out_len", "prompt"])
    rows, summ = [], {}
    pls, ols = sorted(df.prompt_len_target.unique()), sorted(df.out_len.unique())
    for m in method_order(df.method.unique()):
        if m == "ar": continue
        r = [nice(m)]
        for pl in pls:
            for ol in ols:
                v = df[(df.method == m) & (df.prompt_len_target == pl) & (df.out_len == ol)].speedup.mean()
                r.append(fmt(v, None, 2)); summ[f"{m}|{pl}|{ol}"] = float(v)
        rows.append(r)
    hdr = ["Method"] + [f"{pl}/{ol}" for pl in pls for ol in ols]
    S["workload_speedup"] = summ
    latex_table(f"{T}/workload.tex", hdr, rows,
                "Scenario 4: speedup over autoregressive decoding for prompt length / output length (tokens), "
                "$T=0$, EOS ignored.", "tab:workload", colspec="l" + "c" * (len(hdr) - 1))
    ttft = df.groupby(["method", "prompt_len_target"]).ttft_s.mean().unstack()
    S["workload_ttft_s"] = {f"{m}|{pl}": float(ttft.loc[m, pl]) for m in ttft.index for pl in ttft.columns}
    fig, ax = plt.subplots(figsize=(COL_W, 2.0))
    for m, c in [("fixed_k4", GRAY), ("adaedl", AQUA), ("amtp", BLUE), ("amtp_lat", ORANGE), ("amtp_hybrid", MAGENTA)]:
        s = df[df.method == m].groupby("prompt_len_target").speedup.mean()
        ax.plot(s.index, s.values, "-o", color=c, lw=2, ms=4, label=nice(m))
    ax.set_xscale("log"); ax.axhline(1, color=GRAY, lw=0.8, ls=":")
    ax.set_xlabel("prompt length (tokens)"); ax.set_ylabel("Speedup vs. AR"); ax.legend(fontsize=7)
    fig.savefig(f"{F}/workload.pdf"); fig.savefig(f"{F}/workload.png", dpi=200); plt.close(fig)


def edgecloud(df, T, F, S):
    conds = [c for c in ["rtt20", "rtt50", "rtt100", "varying"] if c in df.condition.unique()]
    label = {"rtt20": "20 ms", "rtt50": "50 ms", "rtt100": "100 ms", "varying": "varying"}
    rows, summ = [], {}
    for m in method_order(df.method.unique()):
        r = [nice(m)]
        for c in conds:
            g = df[(df.method == m) & (df.condition == c)]
            tps = g.throughput_tps.mean(); calls = g.target_calls_per_token.mean()
            mk = g.mean_k.mean() if "mean_k" in g and g.mean_k.notna().any() else np.nan
            summ[f"{m}|{c}"] = dict(tps=float(tps), calls_per_tok=float(calls), mean_k=float(mk))
            r += [fmt(tps, None, 1), fmt(calls, None, 2)]
        rows.append(r)
    S["edgecloud"] = summ
    hdr = ["Method"] + [f"{label[c]}: {x}" for c in conds for x in ["tok/s", "calls/tok"]]
    latex_table(f"{T}/edgecloud.tex", hdr, rows,
                "Scenario 5 (edge--cloud): draft on the edge, target behind an emulated link (RTT with 10\\% jitter). "
                "Tok/s is end-to-end throughput; calls/tok is the number of cloud target calls per generated token "
                "(cloud load). Autoregressive = cloud-only generation with a single request round trip.",
                "tab:edgecloud", colspec="l" + "c" * (len(hdr) - 1))
    g = df[(df.condition == "varying") & (df.method.isin(["amtp_lat", "amtp_hybrid"]))]
    if len(g):
        m = "amtp_lat" if "amtp_lat" in g.method.unique() else "amtp_hybrid"
        r = max(df[(df.condition == "varying") & (df.method == m)].rounds, key=len)
        rr = pd.DataFrame(r)
        fig, ax = plt.subplots(2, 1, figsize=(COL_W, 2.4), sharex=True, gridspec_kw=dict(height_ratios=[2, 1]))
        ax[0].step(range(len(rr)), rr.k, where="mid", color=BLUE, lw=2)
        ax[0].set_ylabel("$k_t$")
        ax[1].step(range(len(rr)), rr.rtt_ms, where="mid", color=ORANGE, lw=2)
        ax[1].set_ylabel("RTT (ms)"); ax[1].set_xlabel("round")
        fig.savefig(f"{F}/edgecloud_trace.pdf"); fig.savefig(f"{F}/edgecloud_trace.png", dpi=200); plt.close(fig)


def sensitivity(df, T, S):
    g = df.groupby(["tau_l", "tau_h", "alpha", "k_max"]).agg(tps=("throughput_tps", "mean"),
                                                               acc=("acceptance_rate", "mean"),
                                                               k=("mean_k", "mean")).reset_index()
    S["sensitivity"] = g.to_dict(orient="records")
    rows = [[f"({r.tau_l:.1f}, {r.tau_h:.1f})", f"{r.alpha:.1f}", int(r.k_max), fmt(r.tps, None, 1),
             fmt(r.acc, None, 2), fmt(r.k, None, 2)] for r in g.itertuples()]
    latex_table(f"{T}/sensitivity.tex", ["$(\\tau_l,\\tau_h)$", "$\\alpha$", "$k_{\\max}$", "Tok/s", "Acc.", "$\\bar k$"],
                rows, "Sensitivity of A-MTP (acc+mem) to its hyper-parameters (stable resources, $T=0$).",
                "tab:sensitivity")


def fidelity(df, T, S):
    out = {}
    ex = df[df.test == "exact_one_step"]
    if len(ex):
        out["exact"] = ex.iloc[0].dropna().to_dict()
    mc = df[df.test == "monte_carlo_verify"]
    if len(mc):
        out["monte_carlo"] = mc[["prefix", "samples", "tv_spec_vs_p", "tv_direct_vs_p", "tv_p_vs_q",
                                 "chi2_pvalue"]].to_dict(orient="records")
    e2e = df[df.test == "end_to_end"]
    if len(e2e):
        out["end_to_end"] = dict(mean_tv_ar_vs_amtp=float(e2e.tv_ar_vs_amtp.mean()),
                                 mean_tv_ar_vs_ar=float(e2e.tv_ar_vs_ar.mean()), samples=int(e2e.samples.iloc[0]))
    S["fidelity"] = out
    rows = []
    for r in out.get("monte_carlo", []):
        rows.append([f"Prefix {int(r['prefix']) + 1}", f"{r['tv_p_vs_q']:.3f}", f"{r['tv_spec_vs_p']:.4f}",
                     f"{r['tv_direct_vs_p']:.4f}", f"{r['chi2_pvalue']:.3f}"])
    if rows:
        latex_table(f"{T}/fidelity.tex", ["", "TV$(p,q)$", "TV(spec, $p$)", "TV(direct, $p$)", "$\\chi^2$ $p$-value"],
                    rows, f"Monte-Carlo check of the verification routine ($T=1$, {int(mc.samples.iloc[0])} draws per "
                          f"prefix). TV(spec, $p$) should match the sampling-noise level TV(direct, $p$).",
                    "tab:fidelity")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results"); ap.add_argument("--out", default="report")
    ap.add_argument("--tag", default="", help="label prefix, e.g. 'cpu' gives tab:cpu-stable_T0")
    ap.add_argument("--caption_prefix", default="", help="text prepended to every table caption")
    a = ap.parse_args()
    if a.tag:
        TAG["label"] = a.tag + "-"
    TAG["caption"] = a.caption_prefix
    T, F = f"{a.out}/tables", f"{a.out}/figs"
    os.makedirs(T, exist_ok=True); os.makedirs(F, exist_ok=True)
    D = load(a.results)
    S = {}
    if os.path.exists(f"{a.results}/env.json"):
        env = json.load(open(f"{a.results}/env.json"))
        env.pop("args", None)
        S["env"] = env
    if "stable" in D: stable(D["stable"], T, F, S)
    if "memory" in D: memory(D["memory"], T, F, S); trace_memory(D["memory"], F)
    if "acceptance" in D: acceptance(D["acceptance"], T, F, S)
    if "workload" in D: workload(D["workload"], T, F, S)
    if "ablation" in D: memory(D["ablation"], T, F, S, name="ablation",
                               caption_extra=" Ablation over the controller's input signals.")
    if "sensitivity" in D: sensitivity(D["sensitivity"], T, S)
    if "edgecloud" in D: edgecloud(D["edgecloud"], T, F, S)
    if "fidelity" in D: fidelity(D["fidelity"], T, S)
    json.dump(S, open(f"{a.out}/summary.json", "w"), indent=1, default=float)
    with open(f"{a.out}/summary.md", "w") as f:
        f.write("# A-MTP results summary\n\n```json\n" + json.dumps(S, indent=1, default=float) + "\n```\n")
    print(json.dumps(S, indent=1, default=float)[:4000])
    print(f"\nTables -> {T}\nFigures -> {F}\nSummary -> {a.out}/summary.json")


if __name__ == "__main__":
    main()
