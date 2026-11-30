# Results

All files are raw outputs of `run_experiments.py`: one JSON record per generation in `*.jsonl`, the
environment in `env.json`, the settings fingerprint in `run_config.json` (code 4.0 runs), and the console
logs (`sanity.log`, `run_*.log`).

| Folder | Used in the paper | Hardware / models | Code | Prompts (seed) | Content |
|---|---|---|---|---|---|
| `final/cpu_edge` | yes (main) | CPU, 2 threads, Qwen2.5 1.5B / 0.5B fp32 | 4.0 | 2027 | stable, memory, acceptance stream, workload, ablation |
| `final/gpu_stable` | yes (main) | T4, Qwen2.5 3B / 0.5B fp16 | 4.0 | 2027 | stable, T=0 (G1) and T=1 (G2) |
| `final/gpu_g3` | yes (main) | T4 | 4.0 | 2027 | memory, ablation, acceptance stream, workload, fidelity |
| `final/gpu_edgecloud` | yes (main) | T4 + emulated network | 4.0 | 2027 | edge-cloud, RTT 20/50/100 ms and varying |
| `pilot_cpu_seed1234` | yes (Sec. VI-A, pilot) | CPU, as above | 3 (linear cost model) | 1234 | development run that revealed the verification-cost staircase |
| `other_runs/gpu_quick_colab_v1` | no | Colab T4 | 1 | 1234 | first quick pipeline test; AdaEDL/hybrid entropy stop was broken by a greedy-mode bug (fixed later); superseded |
| `other_runs/cpu_seed2027_old_controller` | no | CPU | 3 (linear cost model) | different prompt sample | extra run of the pre-fix controller; consistent with the pilot (A-MTP 1.04x vs fixed k=2 1.12x) |

Not run: the `sensitivity` scenario (hyper-parameter grid) was implemented but not executed for the paper.
The full-scale CPU fidelity test was not run; fidelity was tested on the T4 (`final/gpu_g3/fidelity.jsonl`)
and greedy outputs on the CPU match autoregressive decoding exactly.
