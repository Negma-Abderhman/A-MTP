"""Decoding loops: autoregressive baseline, (adaptive) speculative decoding, HF assisted generation."""
import time
import numpy as np
import torch

from .models import KVModel
from .sampling import to_probs, sample, verify
from .monitor import Timer


def _first_token(logits_last, temperature, gen):
    if temperature == 0:
        return int(logits_last.argmax().item())
    return sample(to_probs(logits_last, temperature), gen)


def _summarise(rec, prompt_len, new_tokens, t_start, t_first, emit_times, emit_counts, peak, energy_j):
    n = len(new_tokens)
    t_end = emit_times[-1] if emit_times else t_start
    total = t_end - t_start
    # inter-token latency: time of each emission event divided over the tokens it produced
    itl = []
    for i in range(1, len(emit_times)):
        dt = emit_times[i] - emit_times[i - 1]
        itl += [dt / emit_counts[i]] * emit_counts[i]
    rec.update(prompt_tokens=prompt_len, new_tokens=n, total_s=total,
               ttft_s=(t_first - t_start) if t_first else None,
               throughput_tps=n / total if total > 0 else None,
               decode_tps=(n - 1) / (t_end - t_first) if n > 1 and t_end > t_first else None,
               itl_mean_ms=1000 * float(np.mean(itl)) if itl else None,
               itl_p95_ms=1000 * float(np.percentile(itl, 95)) if itl else None,
               peak_mem_mb=peak / 2 ** 20 if peak is not None else None,
               energy_j=energy_j,
               energy_j_per_tok=(energy_j / n) if (energy_j is not None and n) else None)
    return rec


@torch.inference_mode()
def ar_generate(target, vocab, prompt_ids, max_new, temperature, eos, seed, monitor, energy=None,
                ignore_eos=False, net=None):
    dev = next(target.parameters()).device
    gen = torch.Generator(device=dev).manual_seed(seed)
    timer = Timer(dev)
    tm = KVModel(target, vocab)
    monitor.reset_peak()
    e0 = energy.read_j() if energy else None
    t0 = timer.now()
    if net is not None:  # cloud-only generation: a single request round trip, tokens are then streamed
        net.wait(0)
    logits = tm.forward(prompt_ids, keep=1)[-1]
    out, times, counts = [], [], []
    t_first = None
    while len(out) < max_new:
        y = _first_token(logits, temperature, gen)
        out.append(y)
        t = timer.now()
        times.append(t); counts.append(1)
        t_first = t_first or t
        monitor.poll_peak()
        if y in eos and not ignore_eos:
            break
        if len(out) >= max_new:
            break
        logits = tm.forward([y], keep=1)[-1]
    e1 = energy.read_j() if energy else None
    rec = {"method": "ar", "text_ids": out, "target_calls_per_token": 1.0}
    return _summarise(rec, len(prompt_ids), out, t0, t_first, times, counts, monitor.peak_bytes(),
                      (e1 - e0) if e0 is not None else None)


@torch.inference_mode()
def spec_generate(target, draft, vocab, prompt_ids, max_new, temperature, eos, seed, controller,
                  monitor, pressure=None, energy=None, ignore_eos=False, log_rounds=True,
                  reset_controller=True, m_safe_ref=None, net=None):
    """Speculative decoding where the controller picks k_t before every round."""
    dev = next(target.parameters()).device
    gen = torch.Generator(device=dev).manual_seed(seed)
    timer = Timer(dev)
    tm, dm = KVModel(target, vocab), KVModel(draft, vocab)
    if reset_controller:
        controller.reset()
    monitor.reset_peak()
    e0 = energy.read_j() if energy else None
    t0 = timer.now()
    seq = list(prompt_ids)
    if len(seq) > 1:  # prefill everything except the last prompt token (it is fed with the drafts)
        tm.forward(seq[:-1], keep=1); dm.forward(seq[:-1], keep=1)
    out, times, counts, rounds = [], [], [], []
    t_first, rnd, ctrl_time, violations, paused = None, 0, 0.0, 0, 0.0
    stop = False
    while not stop and len(out) < max_new:
        if pressure is not None:  # environment change; its cost is excluded from all timings
            p0 = timer.now()
            pressure.step(len(out))
            paused += timer.now() - p0
        c0 = time.perf_counter()
        free = monitor.free_bytes()
        k, g = controller.choose(free)
        k = max(0, min(k, max_new - len(out)))
        c1 = time.perf_counter()

        if k == 0:
            # --- autoregressive round (controller fallback): one target step, no drafting
            ta = tb = timer.now()
            p_last = tm.forward(seq[tm.len:], keep=1)[-1]
            if net is not None:
                net.wait(len(out))
            y = int(p_last.argmax().item()) if temperature == 0 else sample(to_probs(p_last, temperature), gen)
            n_acc, emitted = 0, [y]
            tc = timer.now()
        else:
            k, ta, tb, tc, n_acc, emitted = _spec_round(dm, tm, seq, k, temperature, gen, controller, timer,
                                                         net, len(out))
        # unsafe round: more than one token actually drafted while free memory is below m_safe
        # (counted after _spec_round, so an early entropy stop is taken into account)
        violations += int(m_safe_ref is not None and free < m_safe_ref and k > 1)
        # --- truncate at EOS / budget, update state
        if not ignore_eos:
            for j, y in enumerate(emitted):
                if y in eos:
                    emitted, stop = emitted[: j + 1], True
                    break
        emitted = emitted[: max_new - len(out)]
        seq += emitted
        out += emitted
        tm.crop(len(seq) - 1)
        dm.crop(min(dm.len, len(seq) - 1))
        times.append(tc - paused); counts.append(len(emitted))
        t_first = t_first or (tc - paused)
        monitor.poll_peak()

        c2 = time.perf_counter()
        controller.update(k, n_acc, tb - ta, tc - tb)
        ctrl_time += (c1 - c0) + (time.perf_counter() - c2)
        if log_rounds:
            rounds.append(dict(k=k, acc=n_acc, emit=len(emitted), t_draft=tb - ta, t_verify=tc - tb,
                               free_mb=free / 2 ** 20, g=g, ballast=int(pressure.on) if pressure else 0,
                               rtt_ms=(1000 * net.rtt(len(out) - len(emitted))) if net is not None else None,
                               **controller.state()))
        rnd += 1
    e1 = energy.read_j() if energy else None
    if pressure is not None:
        pressure.release()
        if e1 is not None:
            e1 = None; e0 = None  # energy includes ballast allocation; not reported under pressure
    ks = [r["k"] for r in rounds] if rounds else []
    accs = [r["acc"] for r in rounds] if rounds else []
    n_ar = sum(1 for x in ks if x == 0)
    rec = {"method": controller.name, "text_ids": out, "rounds": rounds, "n_rounds": rnd,
           "mean_k": float(np.mean(ks)) if ks else None,
           "acceptance_rate": (sum(accs) / sum(ks)) if sum(ks) else None,
           "ar_fallback_frac": (n_ar / len(ks)) if ks else None,
           "target_calls_per_token": (rnd / len(out)) if out else None,
           "mean_k_spec": float(np.mean([x for x in ks if x > 0])) if sum(ks) else None,
           "tokens_per_round": len(out) / rnd if rnd else None,
           "controller_overhead_ms": 1000 * ctrl_time,
           "controller_overhead_frac": None, "mem_violations": violations}
    rec = _summarise(rec, len(prompt_ids), out, t0, t_first, times, counts, monitor.peak_bytes(),
                     (e1 - e0) if e0 is not None else None)
    if rec["total_s"]:
        rec["controller_overhead_frac"] = ctrl_time / rec["total_s"]
    return rec


def _spec_round(dm, tm, seq, k, temperature, gen, controller, timer, net=None, n_out=0):
    """One speculative round: draft up to k tokens (optionally stopping early), verify in one pass."""
    ta = timer.now()
    logits = dm.forward(seq[dm.len:], keep=1)[-1]
    toks, qs = [], []
    early = getattr(controller, "early_stop", False)
    for i in range(k):
        q = to_probs(logits, temperature) if temperature > 0 else None
        # greedy decoding: the entropy criterion is evaluated on the untempered draft distribution
        if early and i > 0 and controller.stop(q if q is not None else to_probs(logits, 1.0)):
            break  # entropy-based early stop (AdaEDL); always draft at least one token
        if temperature == 0:
            y = int(logits.argmax().item())
        else:
            y = sample(q, gen)
            qs.append(q)
        toks.append(y)
        if i < k - 1:
            logits = dm.forward([y], keep=1)[-1]
    k = len(toks)
    tb = timer.now()
    p_logits = tm.forward(seq[tm.len:] + toks, keep=k + 1)
    if net is not None:  # draft tokens sent to the cloud target, verdict returned: one round trip
        net.wait(n_out)
    q_probs = torch.stack(qs) if qs else None
    n_acc, emitted = verify(toks, q_probs, p_logits, temperature, gen)
    tc = timer.now()
    return k, ta, tb, tc, n_acc, emitted


@torch.inference_mode()
def hf_assisted_generate(target, draft, prompt_ids, max_new, temperature, seed, monitor,
                         schedule="heuristic", energy=None, ignore_eos=False):
    """Hugging Face assisted generation (its built-in heuristic schedule is itself adaptive)."""
    dev = next(target.parameters()).device
    timer = Timer(dev)
    torch.manual_seed(seed)
    draft.generation_config.num_assistant_tokens_schedule = schedule
    draft.generation_config.num_assistant_tokens = 5
    x = torch.tensor([prompt_ids], device=dev)
    pad = target.generation_config.eos_token_id
    pad = pad[0] if isinstance(pad, (list, tuple)) else pad
    kw = dict(max_new_tokens=max_new, assistant_model=draft, attention_mask=torch.ones_like(x),
              repetition_penalty=1.0, pad_token_id=pad)
    if temperature == 0:
        kw.update(do_sample=False, temperature=None, top_p=None, top_k=None)
    else:
        kw.update(do_sample=True, temperature=temperature, top_p=None, top_k=None)
    if ignore_eos:
        kw["min_new_tokens"] = max_new
    monitor.reset_peak()
    e0 = energy.read_j() if energy else None
    t0 = timer.now()
    y = target.generate(x, **kw)
    t1 = timer.now()
    e1 = energy.read_j() if energy else None
    out = y[0, len(prompt_ids):].tolist()
    n = len(out)
    return {"method": f"hf_assisted_{schedule}", "text_ids": out, "prompt_tokens": len(prompt_ids),
            "new_tokens": n, "total_s": t1 - t0, "ttft_s": None,
            "throughput_tps": n / (t1 - t0), "decode_tps": None, "itl_mean_ms": 1000 * (t1 - t0) / max(n, 1),
            "itl_p95_ms": None, "peak_mem_mb": monitor.peak_bytes() / 2 ** 20,
            "energy_j": (e1 - e0) if e0 is not None else None,
            "energy_j_per_tok": ((e1 - e0) / n) if (e0 is not None and n) else None}
