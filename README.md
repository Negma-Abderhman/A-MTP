# A-MTP: Resource-Aware Adaptive Multi-Token Prediction with Draft Models on Edge Devices

Code, raw results and paper source for:

> N. Abderhman and M. Elkholy, "A-MTP: Resource-Aware Adaptive Multi-Token Prediction with Draft Models
> for LLM Inference on Edge Devices," 2026.

## Repository layout
```
amtp/                    controller, decoding loops, verification, monitors (code version 4.0)
run_experiments.py       all scenarios (stable, memory, acceptance, workload, ablation, sensitivity, fidelity, edgecloud)
make_report.py           tables and figures from a results folder
tests/sanity_check.py    correctness checks (run before any experiment)
AMTP_Kaggle.ipynb        notebook used for the final runs (Kaggle)
AMTP_Colab.ipynb         Colab variant
results/final/           raw results reported in the paper (seed 2027, code 4.0)
  cpu_edge/              Qwen2.5-1.5B / 0.5B, fp32, 2 CPU threads (Scenarios 1-4, ablation)
  gpu_stable/            Qwen2.5-3B / 0.5B, fp16, T4: main comparison, T=0 and T=1
  gpu_g3/                T4: memory pressure, ablation, task stream, workload, fidelity
  gpu_edgecloud/         T4: emulated edge-cloud link (20/50/100 ms, varying)
results/pilot_cpu_seed1234/  development run with the earlier linear cost model (Section VI-A of the paper)
results/other_runs/       earlier runs not used in the paper (see results/README.md)
paper/                   LaTeX source (IEEEtran), tables, figures, compiled PDF
  build_assets.py        regenerates every table, figure and quoted number from results/final
```
Every record in `results/**/*.jsonl` is one generation (method, prompt, metrics, and per-round traces);
`run_config.json` and `env.json` give the exact settings and software versions.

## Reproducing the paper's numbers
```bash
pip install numpy scipy matplotlib
cd paper && python build_assets.py      # rewrites tables/, figs/ and numbers.json from results/final
pdflatex main.tex && pdflatex main.tex
```

## Re-running the experiments
```bash
pip install -r requirements.txt
python tests/sanity_check.py --preset cpu_edge        # or --preset t4
python run_experiments.py --preset cpu_edge --threads 2 --no_hf --seed 2027 --out out_cpu \
       --scenarios stable --temperatures 0 --n_per_domain 3 --max_new 96 --max_prompt_tokens 768 \
       --fixed_ks 1 2 4 --adaedl_lambdas 0.7 0.9
python make_report.py --results out_cpu --out out_cpu/report
```
The exact commands of every run are in `AMTP_Kaggle.ipynb` and in each folder's `run_config.json`.
Timing results depend on the hardware; the relative comparisons are made between methods run interleaved
in the same session.


This repository implements adaptive-length speculative decoding. A lightweight controller picks the
speculation length `k_t` before each round, using:

* the draft-token acceptance rate (EWMA, threshold policy, paper Eq. 4 and 6),
* a memory-feasibility gate `g_t = [m_t >= m_safe]` (Eq. 5),
* (optional) a latency-aware goodput model that uses measured draft and verification costs:
  `k* = argmax_k E[tokens | k, a] / (k * c_d + c_v(k))`, with `E = (1 - a^(k+1)) / (1 - a)`.

Verification uses exact speculative sampling: accept with `min(1, p/q)`, and on rejection resample
from `norm(max(0, p - q))`. Because of this, the output distribution is the target model's own,
whatever `k_t` the controller picks.

## Methods and baselines
* autoregressive decoding, fixed-k speculative decoding,
* Hugging Face assisted generation (its built-in heuristic schedule),
* **Per-k verification-cost table**: the latency-aware controller measures the verification time of each k
  it has used (and of one AR step at the start). It does not assume a linear cost, because on CPUs the
  cost jumps once the number of verified tokens crosses a kernel tile size. It explores upward one k at
  a time.
* **Autoregressive fallback** (`amtp_lat`, `amtp_hybrid`): the latency-aware controller may choose
  k_t = 0 (a plain target step) when the measured AR rate 1/c_ar beats the best predicted speculative
  goodput, and it probes with k = 2 every 16 rounds. On hardware where the draft is too slow relative
  to the target, A-MTP then degrades to about AR speed instead of losing throughput. `amtp_lat_noar`
  disables this behaviour (used in the ablation).
* **A-MTP hybrid** (`amtp_hybrid`): the resource-aware controller (acceptance + memory + latency) sets the
  per-round cap k_t; inside the round, the AdaEDL entropy bound stops drafting early.
* **AdaEDL** (Agrawal et al., 2024): drafting stops when `1 - sqrt(gamma * H_q) < lambda`, with
  lambda adapted from the acceptance EMA. Paper defaults: gamma=0.2, beta1=0.5, beta2=0.9,
  eps=0.01, alpha=0.9. The paper does not give the initial lambda, so it is `--adaedl_lambda0`
  (default 0.5) and should be reported.

## Layout
```
amtp/models.py      model loading, presets, KV-cache wrapper (chunked forward + rollback)
amtp/sampling.py    speculative verification + closed-form fidelity check
amtp/controller.py  fixed-k and A-MTP controllers (acc / mem / lat signals)
amtp/monitor.py     memory monitor, controlled memory pressure, NVML energy meter
amtp/decoding.py    AR baseline, speculative loop, Hugging Face assisted-generation baseline
amtp/prompts.py     HumanEval / GSM8K / CNN-DailyMail / Alpaca prompts (+ offline fallbacks)
run_experiments.py  scenarios: stable, memory, acceptance, workload, ablation, sensitivity, fidelity
make_report.py      LaTeX tables, figures and summary.json from results/*.jsonl
tests/sanity_check.py  correctness checks (run first)
AMTP_Colab.ipynb    step-by-step Colab notebook
```

## Quick start (Colab, T4 GPU)
Open `AMTP_Colab.ipynb` and run the cells in order. From a shell:
```bash
pip install -r requirements.txt
python tests/sanity_check.py --preset t4
python run_experiments.py --preset t4 --quick --out results
python make_report.py --results results --out report
```

## Presets
| preset | target | draft | device |
|---|---|---|---|
| `t4` | Qwen2.5-3B-Instruct (fp16) | Qwen2.5-0.5B-Instruct | CUDA |
| `t4_7b_4bit` | Qwen2.5-7B-Instruct (NF4) | Qwen2.5-0.5B-Instruct | CUDA (needs bitsandbytes) |
| `cpu_edge` | Qwen2.5-1.5B-Instruct (fp32) | Qwen2.5-0.5B-Instruct | CPU (`--threads 2`) |

Any pair that shares a tokenizer works: `--target ... --draft ...`.

## Prompts
Default: **Spec-Bench** (Xia et al., 2024), with six subtasks: MT-Bench, translation, summarization, QA,
math reasoning and RAG. The first turn of each question is used, downloaded from the Spec-Bench GitHub
repository. `--prompt_set default` uses HumanEval / GSM8K / CNN-DM / Alpaca instead.

## Statistics and resuming
`--repeats N` runs every (method, prompt) pair with N seeds in Scenario 1. The report averages the repeats
per prompt, gives 95% t-intervals across prompts, and adds paired Wilcoxon signed-rank tests of the adaptive
methods against the best fixed k, AdaEDL, and HF assisted generation. `--resume` skips jobs that are already
in the result files.

## Scenarios
| name | what it measures |
|---|---|
| stable | all methods (AR, fixed k, AdaEDL, A-MTP, A-MTP+lat, HF assisted) on 4 domains, T = 0 and T = 1 |
| memory | a ballast buffer periodically pushes free memory below `m_safe`; counts unsafe rounds |
| acceptance | domain-switching stream, controller state kept across prompts (k_t trace) |
| workload | prompt length {64, 512, 1536} x output length {64, 256, 512} |
| ablation | acc only / mem only / acc+mem / acc+mem+lat, under memory pressure |
| sensitivity | (tau_l, tau_h), alpha, k_max grid |
| edgecloud | draft on the edge, target behind an emulated link (RTT 20/50/100 ms or time-varying, 10% jitter); reports throughput and cloud calls per token |
| fidelity | closed-form check, Monte-Carlo test of `verify()`, end-to-end marginals vs AR |

Metrics: throughput, speedup, TTFT, inter-token latency (mean and p95), acceptance rate, mean k,
tokens per round, peak memory, energy per token (NVML), controller overhead, and unsafe rounds.
