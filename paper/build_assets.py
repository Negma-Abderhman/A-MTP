"""Build every table, figure and number used in the paper directly from the result files."""
import json, collections, numpy as np
from scipy.stats import wilcoxon, t as tdist
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import os
P = os.path.dirname(os.path.abspath(__file__))
H = os.path.join(os.path.dirname(P), "results", "final")
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, GRAY, INK = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#8a8984", "#1f1f1e"
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e6e5e0", "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False,
                     "savefig.bbox": "tight", "font.family": "serif", "axes.edgecolor": "#6b6a64"})
W = 3.4


def load(p):
    return [json.loads(l) for l in open(p)]


CPU = load(f"{H}/cpu_edge/stable.jsonl")
G = load(f"{H}/gpu_stable/stable.jsonl")
G0 = [r for r in G if r["temperature"] == 0]
G1 = [r for r in G if r["temperature"] == 1]
CPU_MEM = load(f"{H}/cpu_edge/memory.jsonl")
CPU_ABL = load(f"{H}/cpu_edge/ablation.jsonl")
CPU_ACC = load(f"{H}/cpu_edge/acceptance.jsonl")
CPU_WL = load(f"{H}/cpu_edge/workload.jsonl")
GD = f"{H}/gpu_g3"
G_MEM, G_ABL, G_ACC, G_WL, G_FID = [load(f"{GD}/{n}.jsonl") for n in ["memory", "ablation", "acceptance", "workload", "fidelity"]]
EC = load(f"{H}/gpu_edgecloud/edgecloud.jsonl")
N = {}  # numbers quoted in the text


def speedups(R):
    ar = {(r["domain"], r["prompt"]): r["throughput_tps"] for r in R if r["method"] == "ar"}
    out = collections.defaultdict(dict)
    for r in R:
        out[r["method"]][(r["domain"], r["prompt"])] = r["throughput_tps"] / ar[(r["domain"], r["prompt"])]
    return out


def ci(v):
    v = np.asarray(v, float)
    return v.mean(), tdist.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))


def mean_of(R, m, key):
    v = [r[key] for r in R if r["method"] == m and r.get(key) is not None]
    return float(np.mean(v)) if v else None


def best_adaedl(sp):
    eds = [m for m in sp if m.startswith("adaedl")]
    return max(eds, key=lambda m: np.mean(list(sp[m].values())))


def best_fixed(sp):
    fx = [m for m in sp if m.startswith("fixed")]
    return max(fx, key=lambda m: np.mean(list(sp[m].values())))


def lam(m):
    return m.split("_l")[1]


SET = {"cpu": CPU, "g0": G0, "g1": G1}
SP = {k: speedups(v) for k, v in SET.items()}

# ---------------------------------------------------------------- Table: main results
rows = [("ar", "Autoregressive (AR)"), ("fixed_k1", "Fixed $k{=}1$"), ("fixed_k2", "Fixed $k{=}2$"),
        ("fixed_k4", "Fixed $k{=}4$"), ("fixed_k8", "Fixed $k{=}8$"), ("hf_assisted_heuristic", "HF assisted [heuristic]"),
        ("ADAEDL", "AdaEDL (best $\\lambda_0$)"), ("amtp", "A-MTP: acc.+mem. (proposal policy)"),
        ("amtp_lat", "\\textbf{A-MTP: acc.+mem.+lat.}"), ("amtp_hybrid", "A-MTP hybrid (+entropy stop)")]
lines = []
for key, label in rows:
    cells = [label]
    for s in ["cpu", "g0", "g1"]:
        sp = SP[s]
        m = best_adaedl(sp) if key == "ADAEDL" else key
        if m not in sp:
            cells += ["--", "--"]
            continue
        mu, h = ci(list(sp[m].values()))
        cell = "1.00" if m == "ar" else f"{mu:.2f}$\\pm${h:.2f}"
        if key == "ADAEDL":
            cell += f"$^{{{lam(m)}}}$"
        kbar = mean_of(SET[s], m, "mean_k")
        cells += [cell, "--" if kbar is None else f"{kbar:.2f}"]
        N[f"{s}_{key}_speedup"] = round(mu, 3)
    lines.append(" & ".join(cells) + " \\\\")
tab = r"""\begin{table*}[t]
\centering
\caption{Main results on Spec-Bench (six tasks). Speedup is the mean per-prompt throughput ratio to autoregressive decoding with its 95\% confidence interval; $\bar k$ is the mean speculation length per round ($k{=}0$ rounds included). CPU: 18 prompts, greedy. T4: 30 prompts per temperature. Superscripts give the AdaEDL initial threshold that was best in hindsight.}
\label{tab:main}
\footnotesize
\begin{tabular}{lcccccc}
\toprule
 & \multicolumn{2}{c}{CPU edge ($T{=}0$)} & \multicolumn{2}{c}{T4 GPU ($T{=}0$)} & \multicolumn{2}{c}{T4 GPU ($T{=}1$)} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}
Method & Speedup & $\bar k$ & Speedup & $\bar k$ & Speedup & $\bar k$ \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table*}
"""
open(f"{P}/tables/main.tex", "w").write(tab)
for s in SET:
    N[f"{s}_ar_tps"] = round(mean_of(SET[s], "ar", "throughput_tps"), 2)
    N[f"{s}_lat_arfrac"] = round(100 * mean_of(SET[s], "amtp_lat", "ar_fallback_frac"), 1)
    N[f"{s}_best_fixed"] = best_fixed(SP[s])

# ---------------------------------------------------------------- Table: significance
lines = []
for s, name in [("cpu", "CPU ($T{=}0$)"), ("g0", "T4 ($T{=}0$)"), ("g1", "T4 ($T{=}1$)")]:
    sp = SP[s]
    refs = [best_fixed(sp), best_adaedl(sp)] + (["hf_assisted_heuristic"] if "hf_assisted_heuristic" in sp else [])
    for r in refs:
        keys = sorted(set(sp["amtp_lat"]) & set(sp[r]))
        a = np.array([sp["amtp_lat"][k] for k in keys]); b = np.array([sp[r][k] for k in keys])
        ratio = a / b
        p = wilcoxon(a, b).pvalue
        rn = {"hf_assisted_heuristic": "HF assisted"}.get(r, r)
        if r.startswith("fixed"):
            rn = f"Fixed $k{{=}}{r[7:]}$ (best)"
        if r.startswith("adaedl"):
            rn = f"AdaEDL ($\\lambda_0{{=}}{lam(r)}$, best)"
        ps = f"{p:.1e}".replace("e-0", "e-") if p < 1e-3 else f"{p:.3f}"
        lines.append(f"{name} & {rn} & {ratio.mean():.3f} & {int((ratio > 1).sum())}/{len(ratio)} & {ps} \\\\")
        N[f"sig_{s}_{r}"] = dict(ratio=round(float(ratio.mean()), 3), wins=int((ratio > 1).sum()), n=len(ratio), p=float(p))
open(f"{P}/tables/significance.tex", "w").write(r"""\begin{table}[t]
\centering
\caption{Paired comparison of A-MTP (acc.+mem.+lat.) with each baseline: mean per-prompt throughput ratio, prompts on which A-MTP is faster, and two-sided Wilcoxon signed-rank $p$-value. Baselines marked ``best'' were selected in hindsight, which favours them.}
\label{tab:sig}
\footnotesize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{llccc}
\toprule
Setting & Baseline & Ratio & Wins & $p$ \\
\midrule
""" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")

# ---------------------------------------------------------------- Table: robustness (ratio to per-setting best fixed k)
settings = {}
for s, name in [("cpu", "CPU edge, $T{=}0$"), ("g0", "T4 GPU, $T{=}0$"), ("g1", "T4 GPU, $T{=}1$")]:
    settings[name] = {m: np.mean(list(v.values())) for m, v in SP[s].items() if m != "ar"}
for c, name in [("rtt20", "Edge--cloud, 20 ms"), ("rtt50", "Edge--cloud, 50 ms"), ("rtt100", "Edge--cloud, 100 ms"),
                ("varying", "Edge--cloud, varying")]:
    d = collections.defaultdict(list)
    for r in EC:
        if r["condition"] == c and r["method"] != "ar":
            d[r["method"]].append(r["throughput_tps"])
    settings[name] = {m: np.mean(v) for m, v in d.items()}
cols = [("fixed_k1", "$k{=}1$"), ("fixed_k2", "$k{=}2$"), ("fixed_k4", "$k{=}4$"), ("ADAEDL", "AdaEDL"),
        ("amtp", "acc+mem"), ("amtp_lat", "\\textbf{+lat}"), ("amtp_hybrid", "hybrid")]
R = {}
lines = []
for name, d in settings.items():
    best = max(v for m, v in d.items() if m.startswith("fixed"))
    eds = [m for m in d if m.startswith("adaedl")]
    d = dict(d); d["ADAEDL"] = max(d[m] for m in eds)
    R[name] = {m: d[m] / best for m, _ in cols}
    lines.append(name + " & " + " & ".join(f"{R[name][m]:.3f}" for m, _ in cols) + " \\\\")
worst = {m: min(R[n][m] for n in R) for m, _ in cols}
mean = {m: float(np.mean([R[n][m] for n in R])) for m, _ in cols}
N["robust_worst"] = {m: round(v, 3) for m, v in worst.items()}
N["robust_mean"] = {m: round(v, 3) for m, v in mean.items()}
open(f"{P}/tables/robust.tex", "w").write(r"""\begin{table*}[t]
\centering
\caption{Throughput relative to the best fixed speculation length of each setting (1.000 = the fixed $k$ that was fastest in that setting, chosen in hindsight). AdaEDL uses its best initial threshold per setting. The last two rows summarise robustness across all seven settings.}
\label{tab:robust}
\footnotesize
\begin{tabular}{lccccccc}
\toprule
 & \multicolumn{3}{c}{Fixed length} & & \multicolumn{3}{c}{A-MTP} \\
\cmidrule(lr){2-4}\cmidrule(lr){6-8}
Setting & """ + " & ".join(c for _, c in cols) + r""" \\
\midrule
""" + "\n".join(lines) + "\n\\midrule\nWorst case & " + " & ".join(f"{worst[m]:.3f}" for m, _ in cols) + " \\\\\nMean & " + \
    " & ".join(f"{mean[m]:.3f}" for m, _ in cols) + " \\\\\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n")

# ---------------------------------------------------------------- Table: memory pressure (CPU + GPU)
def mem_stats(Rs, m):
    g = [r for r in Rs if r["method"] == m]
    rr = [x for r in g for x in r["rounds"]]
    on = [x for x in rr if x["ballast"] == 1]
    return dict(tps=np.mean([r["throughput_tps"] for r in g]), viol=sum(1 for x in on if x["k"] > 1), on=len(on),
                k_on=np.mean([x["k"] for x in on]) if on else np.nan)


lines = []
for m, label in [("fixed_k4", "Fixed $k{=}4$"), ("fixed_k8", "Fixed $k{=}8$"), ("adaedl", "AdaEDL ($\\lambda_0{=}0.7$)"),
                 ("amtp", "A-MTP acc.+mem."), ("amtp_lat", "A-MTP acc.+mem.+lat."), ("amtp_hybrid", "A-MTP hybrid")]:
    c, gg = mem_stats(CPU_MEM, m), mem_stats(G_MEM, m)
    N[f"mem_{m}"] = dict(cpu=dict(tps=round(c["tps"], 2), viol=c["viol"], on=c["on"]),
                         gpu=dict(tps=round(gg["tps"], 2), viol=gg["viol"], on=gg["on"]))
    lines.append(f"{label} & {c['tps']:.2f} & {c['k_on']:.2f} & {c['viol']}/{c['on']} & {gg['tps']:.1f} & {gg['k_on']:.2f} & {gg['viol']}/{gg['on']} \\\\")
open(f"{P}/tables/memory.tex", "w").write(r"""\begin{table}[t]
\centering
\caption{Periodic memory pressure: a ballast buffer pushes free memory below $m_{\mathrm{safe}}$ for 32 of every 64 generated tokens. Tok/s is end-to-end throughput, $\bar k_{\downarrow}$ the mean speculation length while memory is low, and ``unsafe'' counts rounds that drafted more than one token under low memory, out of all low-memory rounds. For AdaEDL, $k$ is the number of tokens actually drafted after its entropy stop. CPU: 12 prompts; T4: 18 prompts; $T{=}0$.}
\label{tab:memory}
\footnotesize
\setlength{\tabcolsep}{2.5pt}
\begin{tabular}{lcccccc}
\toprule
 & \multicolumn{3}{c}{CPU edge} & \multicolumn{3}{c}{T4 GPU} \\
\cmidrule(lr){2-4}\cmidrule(lr){5-7}
Method & Tok/s & $\bar k_{\downarrow}$ & Unsafe & Tok/s & $\bar k_{\downarrow}$ & Unsafe \\
\midrule
""" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")

# ---------------------------------------------------------------- Table: ablation (CPU + GPU)
lines = []
for m, label in [("abl_acc", "Acceptance only"), ("abl_mem", "Memory only"), ("abl_acc_mem", "Acceptance + memory"),
                 ("amtp_lat_noar", "+ latency, no AR fallback"), ("abl_acc_mem_lat", "+ latency (full A-MTP)"),
                 ("amtp_hybrid", "+ entropy stop (hybrid)"), ("fixed_k4", "Fixed $k{=}4$ (reference)")]:
    c, gg = mem_stats(CPU_ABL, m), mem_stats(G_ABL, m)
    N[f"abl_{m}"] = dict(cpu=round(c["tps"], 2), gpu=round(gg["tps"], 2), cpu_viol=c["viol"], gpu_viol=gg["viol"])
    lines.append(f"{label} & {c['tps']:.2f} & {c['viol']}/{c['on']} & {gg['tps']:.1f} & {gg['viol']}/{gg['on']} \\\\")
open(f"{P}/tables/ablation.tex", "w").write(r"""\begin{table}[t]
\centering
\caption{Ablation of the controller's input signals under the memory-pressure protocol of Table~\ref{tab:memory}. This is a separate run from Table~\ref{tab:memory} (CPU: 6 prompts, one per task; T4: 18 prompts), so its numbers differ slightly from Table~\ref{tab:memory}.}
\label{tab:ablation}
\footnotesize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{lcccc}
\toprule
 & \multicolumn{2}{c}{CPU edge} & \multicolumn{2}{c}{T4 GPU} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}
Signals & Tok/s & Unsafe & Tok/s & Unsafe \\
\midrule
""" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")

# ---------------------------------------------------------------- Table: edge-cloud
lines = []
conds = ["rtt20", "rtt50", "rtt100", "varying"]
for m, label in [("ar", "Cloud-only AR"), ("fixed_k1", "Fixed $k{=}1$"), ("fixed_k2", "Fixed $k{=}2$"), ("fixed_k4", "Fixed $k{=}4$"),
                 ("fixed_k8", "Fixed $k{=}8$"), ("adaedl", "AdaEDL"), ("amtp", "A-MTP acc.+mem."), ("amtp_lat", "A-MTP acc.+mem.+lat."),
                 ("amtp_hybrid", "A-MTP hybrid")]:
    cells = [label]
    for c in conds:
        g = [r for r in EC if r["method"] == m and r["condition"] == c]
        tps = np.mean([r["throughput_tps"] for r in g])
        ks = [x["k"] for r in g for x in r.get("rounds", [])]
        calls = np.mean([r["target_calls_per_token"] for r in g])
        cells.append(f"{tps:.1f}")
        if c != "varying":
            cells.append("--" if not ks else f"{np.mean(ks):.2f}")
        N[f"ec_{m}_{c}"] = dict(tps=round(float(tps), 2), k=round(float(np.mean(ks)), 2) if ks else None, calls=round(float(calls), 3))
    lines.append(" & ".join(cells) + " \\\\")
open(f"{P}/tables/edgecloud.tex", "w").write(r"""\begin{table*}[t]
\centering
\caption{Emulated edge--cloud deployment (T4): the draft model runs on the device and every call to the target model costs one network round trip (10\% jitter). Varying: the RTT cycles through 20, 100 and 50 ms every 32 tokens. Cloud-only AR pays a single request round trip and streams its tokens.}
\label{tab:edgecloud}
\footnotesize
\begin{tabular}{lccccccc}
\toprule
 & \multicolumn{2}{c}{RTT 20 ms} & \multicolumn{2}{c}{RTT 50 ms} & \multicolumn{2}{c}{RTT 100 ms} & Varying \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-8}
Method & Tok/s & $\bar k$ & Tok/s & $\bar k$ & Tok/s & $\bar k$ & Tok/s \\
\midrule
""" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n")

# ---------------------------------------------------------------- Fidelity numbers
ex = [r for r in G_FID if r["test"] == "exact_one_step"][0]
mc = [r for r in G_FID if r["test"] == "monte_carlo_verify"]
e2e = [r for r in G_FID if r["test"] == "end_to_end"]
N["fid"] = dict(max_tv=ex["max_tv_out_vs_p"], n_pos=ex["n_positions"], mean_tv_pq=round(ex["mean_tv_p_vs_q"], 3),
                mc=[dict(tv_spec=round(r["tv_spec_vs_p"], 4), tv_direct=round(r["tv_direct_vs_p"], 4), p=round(r["chi2_pvalue"], 3),
                         tv_pq=round(r["tv_p_vs_q"], 3), samples=r["samples"]) for r in mc],
                e2e_amtp=round(float(np.mean([r["tv_ar_vs_amtp"] for r in e2e])), 4),
                e2e_ar=round(float(np.mean([r["tv_ar_vs_ar"] for r in e2e])), 4), e2e_samples=e2e[0]["samples"])
lines = [f"Prefix {i+1} & {r['tv_p_vs_q']:.3f} & {r['tv_spec_vs_p']:.4f} & {r['tv_direct_vs_p']:.4f} & {r['chi2_pvalue']:.3f} \\\\"
         for i, r in enumerate(mc)]
open(f"{P}/tables/fidelity.tex", "w").write(r"""\begin{table}[t]
\centering
\caption{Monte-Carlo test of the verification routine on real Qwen2.5 distributions ($T{=}1$, """ + f"{mc[0]['samples']:,}" + r""" draws per prefix): total-variation distance of the emitted token's empirical distribution from the target distribution $p$ (TV(spec,\,$p$)), compared with direct sampling from $p$ (TV(direct,\,$p$)), and the $\chi^2$ goodness-of-fit $p$-value.}
\label{tab:fidelity}
\footnotesize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{lcccc}
\toprule
 & TV$(p,q)$ & TV(spec,\,$p$) & TV(direct,\,$p$) & $\chi^2$ $p$ \\
\midrule
""" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")

# greedy agreement
for s, Rr in [("cpu", CPU), ("g0", G0)]:
    ar = {(r["domain"], r["prompt"]): r["text_ids"] for r in Rr if r["method"] == "ar"}
    N[f"greedy_exact_{s}"] = {m: round(float(np.mean([r["text_ids"] == ar[(r["domain"], r["prompt"])] for r in Rr if r["method"] == m])), 3)
                              for m in ["fixed_k2", "amtp_lat", "amtp_hybrid", "adaedl_l0.7"]}

# acceptance stream + workload numbers
for nm, Rr in [("cpu", CPU_ACC), ("gpu", G_ACC)]:
    ar = sum(r["new_tokens"] for r in Rr if r["method"] == "ar") / sum(r["total_s"] for r in Rr if r["method"] == "ar")
    N[f"stream_{nm}"] = {m: round((sum(r["new_tokens"] for r in Rr if r["method"] == m) / sum(r["total_s"] for r in Rr if r["method"] == m)) / ar, 3)
                         for m in sorted({r["method"] for r in Rr})}
for nm, Rr in [("cpu", CPU_WL), ("gpu", G_WL)]:
    ar = {(r["prompt_len_target"], r["out_len"], r["prompt"]): r["throughput_tps"] for r in Rr if r["method"] == "ar"}
    d = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in Rr:
        if r["method"] != "ar":
            d[r["method"]][(r["prompt_len_target"], r["out_len"])].append(r["throughput_tps"] / ar[(r["prompt_len_target"], r["out_len"], r["prompt"])])
    N[f"workload_{nm}"] = {m: [round(min(np.mean(v) for v in cells.values()), 2), round(max(np.mean(v) for v in cells.values()), 2)]
                           for m, cells in d.items()}

# TTFT, overhead
for s in SET:
    N[f"{s}_ttft_ms"] = {m: round(1000 * mean_of(SET[s], m, "ttft_s")) for m in ["ar", "fixed_k2", "amtp_lat"]}
    N[f"{s}_overhead_pct"] = {m: round(100 * mean_of(SET[s], m, "controller_overhead_frac"), 3) for m in ["amtp", "amtp_lat"]}
    N[f"{s}_acc_lat"] = round(mean_of(SET[s], "amtp_lat", "acceptance_rate"), 3)

# ---------------------------------------------------------------- Figure: measured cost per k
def costs(Rr):
    by = collections.defaultdict(list); dr = []
    arstep = [1000 / r["decode_tps"] for r in Rr if r["method"] == "ar" and r.get("decode_tps")]
    for r in Rr:
        for x in r.get("rounds") or []:
            if x["k"] > 0:
                by[x["k"]].append(1000 * x["t_verify"])
                if r["method"].startswith("fixed"):  # draft cost from fixed-k runs (no catch-up / early stop)
                    dr.append(1000 * x["t_draft"] / x["k"])
    ks = [k for k in sorted(by) if len(by[k]) >= 20]
    return ks, [np.mean(by[k]) for k in ks], float(np.mean(dr)), float(np.mean(arstep))


fig, axs = plt.subplots(1, 2, figsize=(W, 1.75))
for ax, (Rr, title) in zip(axs, [(CPU, "CPU edge (fp32)"), (G0, "T4 GPU (fp16)")]):
    ks, v, d, a = costs(Rr)
    ax.plot(ks, v, "-o", color=BLUE, lw=2, ms=3.5, label="verify $k$ drafts")
    ax.axhline(a, color=ORANGE, lw=1.5, ls="--", label="one AR step")
    ax.axhline(d, color=AQUA, lw=1.5, ls=":", label="draft / token")
    ax.set_title(title, fontsize=8); ax.set_xlabel("$k$"); ax.set_ylim(0, max(v) * 1.15); ax.set_xticks(ks)
    N[f"cost_{title.split()[0].lower()}"] = dict(ks=ks, verify_ms=[round(x, 1) for x in v], draft_ms=round(d, 1), ar_ms=round(a, 1))
axs[0].set_ylabel("ms")
axs[1].legend(fontsize=6, loc="lower right")
fig.tight_layout(); fig.savefig(f"{P}/figs/costs.pdf"); plt.close(fig)

# ---------------------------------------------------------------- Figure: CPU speedup vs fixed k per task + A-MTP
sp = SP["cpu"]
tasks = sorted({d for d, _ in sp["ar"]})
names = {"mt_bench": "MT-Bench", "translation": "Transl.", "summarization": "Summ.", "qa": "QA", "math_reasoning": "Math", "rag": "RAG"}
fig, ax = plt.subplots(figsize=(W, 1.9))
x = np.arange(len(tasks)); wdt = 0.16
series = [("fixed_k1", "$k{=}1$", "#b7d3f6"), ("fixed_k2", "$k{=}2$", "#6da7ec"), ("fixed_k4", "$k{=}4$", "#256abf"),
          ("adaedl_l0.7", "AdaEDL", GRAY), ("amtp_lat", "A-MTP", ORANGE)]
for i, (m, lab, col) in enumerate(series):
    vals = [np.mean([v for (d, _), v in sp[m].items() if d == t]) for t in tasks]
    ax.bar(x + (i - 2) * wdt, vals, wdt * 0.9, color=col, label=lab)
ax.axhline(1, color=INK, lw=0.8)
ax.set_xticks(x); ax.set_xticklabels([names[t] for t in tasks], fontsize=6.5); ax.set_ylabel("Speedup vs. AR"); ax.set_ylim(0.6, 1.5)
ax.legend(ncol=5, fontsize=6.5, loc="lower left", bbox_to_anchor=(0, 1.0))
fig.savefig(f"{P}/figs/cpu_tasks.pdf"); plt.close(fig)

# ---------------------------------------------------------------- Figure: memory trace (GPU, A-MTP lat) vs fixed k=4
fig, axs = plt.subplots(2, 1, figsize=(W, 2.3), sharex=True, gridspec_kw=dict(height_ratios=[2, 1]))
g = [r for r in CPU_MEM if r["method"] == "amtp_lat"]
r = max(g, key=lambda r: np.mean([x["k"] for x in r["rounds"] if not x["ballast"]]) * (len(r["rounds"]) > 40))
rr = r["rounds"]
N["memtrace"] = dict(domain=r["domain"], prompt=r["prompt"], k_free=round(float(np.mean([x["k"] for x in rr if not x["ballast"]])), 2),
                     k_low=round(float(np.mean([x["k"] for x in rr if x["ballast"]])), 2))
for i, x in enumerate(rr):
    if x["ballast"]:
        for a in axs: a.axvspan(i - 0.5, i + 0.5, color="#f6e3d8", lw=0)
axs[0].step(range(len(rr)), [x["k"] for x in rr], where="mid", color=BLUE, lw=1.8, label="A-MTP $k_t$")
axs[0].set_ylabel("$k_t$"); axs[0].set_ylim(-0.3, 4.5)
axs[0].legend(fontsize=6.5, loc="upper right")
axs[1].plot(range(len(rr)), [x["free_mb"] / 1024 for x in rr], color=AQUA, lw=1.8)
axs[1].axhline(2.0, color=ORANGE, lw=1, ls="--"); axs[1].text(len(rr) * 0.99, 2.3, "$m_{\\mathrm{safe}}$", ha="right", fontsize=6.5)
axs[1].set_ylabel("free (GB)"); axs[1].set_xlabel("round")
fig.savefig(f"{P}/figs/memtrace.pdf"); plt.close(fig)

# ---------------------------------------------------------------- Figure: edge-cloud mean k vs RTT
fig, ax = plt.subplots(figsize=(W, 1.7))
rtts = [20, 50, 100]
for m, lab, col, mk in [("amtp_lat", "A-MTP (acc.+mem.+lat.)", ORANGE, "o"), ("adaedl", "AdaEDL", GRAY, "s"), ("fixed_k2", "Fixed $k{=}2$", BLUE, "^")]:
    ks = [N[f"ec_{m}_rtt{t}"]["k"] for t in rtts]
    ax.plot(rtts, ks, "-" + mk, color=col, lw=2, ms=4, label=lab)
ax.set_xlabel("network RTT (ms)"); ax.set_ylabel("mean $k$"); ax.set_xticks(rtts); ax.legend(fontsize=6.5)
fig.savefig(f"{P}/figs/ec_k.pdf"); plt.close(fig)

json.dump(N, open(f"{P}/numbers.json", "w"), indent=1, default=float)
print(json.dumps(N, indent=1, default=float)[:6000])
