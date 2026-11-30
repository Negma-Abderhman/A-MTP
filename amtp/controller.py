"""Speculation-length controllers.

FixedController     : constant k (fixed-length speculative decoding baseline).
AdaptiveController  : A-MTP controller with switchable signals
    use_acc : EWMA acceptance rate r_t with thresholds tau_l / tau_h        (paper Eq. 4, 6)
    use_mem : memory feasibility gate g_t = [m_t >= m_safe]                  (paper Eq. 5)
    use_lat : latency-aware goodput model that picks
              k* = argmax_k  E[tokens | k, alpha] / (k * c_d + c_v(k))
              from measured draft cost c_d and verification cost c_v(k).
"""
import collections
import math
import numpy as np


class FixedController:
    def __init__(self, k):
        self.k = k
        self.name = f"fixed_k{k}"

    def reset(self):
        pass

    def choose(self, free_bytes):
        return self.k, 1

    def update(self, k, n_acc, t_draft, t_verify):
        pass

    def state(self):
        return {}


class AdaptiveController:
    def __init__(self, name="amtp", k_min=1, k_max=8, k_init=None, alpha=0.3, tau_l=0.4, tau_h=0.7,
                 m_safe_bytes=0, use_acc=True, use_mem=True, use_lat=False, lat_window=64,
                 safety_clamp=True, beta_tok=0.9, allow_ar=False, probe_every=16, k_probe=2, ar_margin=0.03):
        assert 0 <= tau_l < tau_h <= 1 and 0 < alpha <= 1 and 1 <= k_min <= k_max
        self.name = name
        self.k_min, self.k_max = k_min, k_max
        self.k_init = k_min if k_init is None else k_init
        self.alpha, self.tau_l, self.tau_h = alpha, tau_l, tau_h
        self.m_safe = m_safe_bytes
        self.use_acc, self.use_mem, self.use_lat = use_acc, use_mem, use_lat
        self.lat_window, self.safety_clamp, self.beta_tok = lat_window, safety_clamp, beta_tok
        # k = 0 means "autoregressive round": no drafting, one target step (fallback when speculation
        # is predicted to be slower than plain decoding on this device); re-probed every probe_every rounds
        self.allow_ar, self.probe_every, self.k_probe, self.ar_margin = allow_ar, probe_every, k_probe, ar_margin
        self.reset()

    def reset(self):
        self.k = self.k_init
        self.r = 0.0                       # EWMA of per-round acceptance ratio rho_t = n_acc / k
        self.a_num, self.a_den = 0.0, 0.0  # discounted per-token acceptance estimate (for use_lat)
        self.c_draft = None                # EWMA draft seconds per token
        self.g = 1
        self.c_ar = None                   # EWMA seconds per autoregressive target step
        self.ar_streak = 0
        self.vcost = {}                    # per-k EWMA of verification time (k = 0: one AR step)
        self.measured_ar = not self.allow_ar  # with AR fallback, the first round measures one AR step

    # -------------------------------------------------------------- per round
    def choose(self, free_bytes):
        """Called before a round with the current free memory; returns (k_t, g_t)."""
        self.g = 1 if (not self.use_mem or free_bytes >= self.m_safe) else 0
        if not self.measured_ar:
            self.measured_ar = True
            return 0, self.g          # one-token AR step to measure the AR cost c_ar
        k = self.k
        if k == 0:
            self.ar_streak += 1
            if self.ar_streak >= self.probe_every:   # periodic probe to refresh acceptance and costs
                self.ar_streak = 0
                k = self.k_probe
        if self.use_mem and self.safety_clamp and self.g == 0 and k > 0:
            k = self.k_min  # do not speculate deeply while memory is below the safe threshold
        return k, self.g

    def update(self, k, n_acc, t_draft, t_verify):
        v = self.vcost.get(k)
        self.vcost[k] = t_verify if v is None else self.alpha * t_verify + (1 - self.alpha) * v
        if k == 0:
            self.c_ar = self.vcost[0]
            self.k = self._next_k() if self.a_den > 0 else self.k
            return
        rho = n_acc / k
        self.r = self.alpha * rho + (1 - self.alpha) * self.r
        lam = self.beta_tok  # longer memory for the per-token acceptance estimate
        self.a_num = lam * self.a_num + n_acc
        self.a_den = lam * self.a_den + n_acc + (1 if n_acc < k else 0)
        cd = t_draft / k
        self.c_draft = cd if self.c_draft is None else self.alpha * cd + (1 - self.alpha) * self.c_draft
        self.k = self._next_k()

    # ---------------------------------------------------------------- policy
    def _threshold_step(self):
        k, g = self.k, self.g
        if self.use_acc and self.use_mem:
            if self.r >= self.tau_h and g == 1:
                return min(k + 1, self.k_max)
            if self.r < self.tau_l or g == 0:
                return max(k - 1, self.k_min)
            return k
        if self.use_acc:
            if self.r >= self.tau_h:
                return min(k + 1, self.k_max)
            if self.r < self.tau_l:
                return max(k - 1, self.k_min)
            return k
        if self.use_mem:
            return min(k + 1, self.k_max) if g == 1 else max(k - 1, self.k_min)
        return k

    def token_acceptance(self):
        if self.a_den <= 0:
            return None
        return float(np.clip(self.a_num / self.a_den, 0.01, 0.99))

    def verify_cost(self, k):
        """Verification time for k draft tokens from a per-k table of measurements.

        Verification cost is not linear in k on every device (e.g. on CPUs it jumps when the
        number of verified tokens crosses a kernel tile size), so no functional form is assumed.
        Unmeasured k: linear interpolation between the nearest measured neighbours; above the
        largest measured k the cost is extrapolated flat (optimistic), so the controller tries
        that k once and then uses the measured value. Costs are made non-decreasing in k.
        """
        if not self.vcost:
            return None
        known = sorted(self.vcost)
        if k in self.vcost:
            c = self.vcost[k]
        else:
            lo = [x for x in known if x < k]
            hi = [x for x in known if x > k]
            if lo and hi:
                a, b = lo[-1], hi[0]
                w = (k - a) / (b - a)
                c = (1 - w) * self.vcost[a] + w * self.vcost[b]
            elif lo:
                c = self.vcost[lo[-1]]
            else:
                c = self.vcost[hi[0]]
        below = [self.vcost[x] for x in known if x < k]
        return max([c] + below)

    def expected_tokens(self, k, a):
        return (1 - a ** (k + 1)) / (1 - a)

    def _next_k(self):
        if not self.use_lat:
            return self._threshold_step()
        a = self.token_acceptance()
        if a is None or self.c_draft is None:
            return max(self.k, self.k_min)
        # explore upward one step at a time: never jump more than one beyond the largest measured k
        top = max([x for x in self.vcost if x > 0] + [self.k_min])
        ks = range(self.k_min, min(self.k_max, top + 1) + 1)
        good = [self.expected_tokens(k, a) / (k * self.c_draft + self.verify_cost(k)) for k in ks]
        k_star = self.k_min + int(np.argmax(good))
        if self.allow_ar and self.c_ar is not None:
            if 1.0 / self.c_ar > max(good) * (1 + self.ar_margin):
                return 0
        if self.use_mem and self.g == 0:
            k_star = max(min(k_star, max(self.k, 1) - 1), self.k_min)
        return k_star

    def state(self):
        return {"r": round(self.r, 4), "a_tok": self.token_acceptance(),
                "c_ar_ms": None if self.c_ar is None else round(1000 * self.c_ar, 2)}


def make_controller(spec, k_max=8, m_safe_bytes=0, **kw):
    """spec: 'fixed:4' | 'amtp' | 'amtp_lat' | 'abl_acc' | 'abl_mem' | 'abl_acc_mem' | 'abl_acc_mem_lat'."""
    if spec.startswith("fixed:"):
        return FixedController(int(spec.split(":")[1]))
    if spec.startswith("adaedl"):
        lam0 = float(spec.split(":")[1]) if ":" in spec else kw.get("lambda0", 0.5)
        c = AdaEDLController(k_max=k_max, lambda0=lam0)
        c.name = f"adaedl_l{lam0:g}" if ":" in spec else "adaedl"
        return c
    if spec == "amtp_hybrid":
        lam0 = kw.pop("lambda0", 0.7)
        return HybridController(name=spec, k_max=k_max, m_safe_bytes=m_safe_bytes, use_acc=True, use_mem=True,
                                use_lat=True, allow_ar=True, lambda0=lam0, **kw)
    table = {
        "amtp": dict(use_acc=True, use_mem=True, use_lat=False),
        "amtp_lat": dict(use_acc=True, use_mem=True, use_lat=True, allow_ar=True),
        "amtp_lat_noar": dict(use_acc=True, use_mem=True, use_lat=True, allow_ar=False),
        "abl_acc": dict(use_acc=True, use_mem=False, use_lat=False),
        "abl_mem": dict(use_acc=False, use_mem=True, use_lat=False),
        "abl_acc_mem": dict(use_acc=True, use_mem=True, use_lat=False),
        "abl_acc_mem_lat": dict(use_acc=True, use_mem=True, use_lat=True, allow_ar=True),
    }
    if spec not in table:
        raise ValueError(f"unknown controller {spec}")
    return AdaptiveController(name=spec, k_max=k_max, m_safe_bytes=m_safe_bytes, **table[spec], **kw)


class AdaEDLController:
    """AdaEDL baseline (Agrawal et al., 2024): early draft stopping from draft-model entropy.

    Drafting stops before a token when the entropy-based lower bound on its acceptance
    probability falls below an adaptive threshold:  1 - sqrt(gamma * H_q) < lambda.
    After each round, with AR_i = n_acc / n_drafted:
        AR      <- beta1 * AR + (1 - beta1) * AR_i
        lambda' =  lambda + eps   if AR < alpha
                   lambda - eps   if AR >= alpha and n_acc != L
                   lambda         otherwise
        lambda  <- beta2 * lambda + (1 - beta2) * lambda'
    Defaults follow the paper (gamma=0.2, beta1=0.5, beta2=0.9, eps=0.01, alpha=0.9). The paper
    does not state the initial lambda; lambda0 is therefore a parameter (default 0.5).
    """

    early_stop = True

    def __init__(self, k_max=8, gamma=0.2, beta1=0.5, beta2=0.9, eps=0.01, alpha=0.9, lambda0=0.5):
        self.name = "adaedl"
        self.L, self.gamma, self.beta1, self.beta2 = k_max, gamma, beta1, beta2
        self.eps, self.alpha_t, self.lambda0 = eps, alpha, lambda0
        self.reset()

    def reset(self):
        self.lam, self.ar = self.lambda0, None

    def choose(self, free_bytes):
        return self.L, 1

    def stop(self, probs):
        import torch
        h = -(probs * torch.log(probs.clamp_min(1e-12))).sum().item()
        if not math.isfinite(h):
            raise ValueError("non-finite draft entropy")
        return 1.0 - math.sqrt(max(self.gamma * h, 0.0)) < self.lam

    def update(self, k, n_acc, t_draft, t_verify):
        ar_i = n_acc / k
        self.ar = ar_i if self.ar is None else self.beta1 * self.ar + (1 - self.beta1) * ar_i
        if self.ar < self.alpha_t:
            lam_p = self.lam + self.eps
        elif n_acc != self.L:
            lam_p = self.lam - self.eps
        else:
            lam_p = self.lam
        self.lam = self.beta2 * self.lam + (1 - self.beta2) * lam_p

    def state(self):
        return {"lambda": round(self.lam, 4), "ar": None if self.ar is None else round(self.ar, 4)}


class HybridController(AdaptiveController):
    """A-MTP (acc+mem+lat) sets the per-round cap k_t from device state and measured costs;
    inside the round, AdaEDL's entropy bound stops drafting early on hard tokens.
    Round-level, resource-aware control + token-level, content-aware stopping."""

    early_stop = True

    def __init__(self, lambda0=0.5, **kw):
        self.edl = AdaEDLController(k_max=kw.get("k_max", 8), lambda0=lambda0)
        super().__init__(**kw)

    def reset(self):
        super().reset()
        self.edl.reset()

    def choose(self, free_bytes):
        k, g = super().choose(free_bytes)
        self._cap = k
        return k, g

    def stop(self, probs):
        return self.edl.stop(probs)

    def update(self, k, n_acc, t_draft, t_verify):
        if k > 0:
            self.edl.L = getattr(self, "_cap", k)   # "full acceptance" refers to this round's cap
            self.edl.update(k, n_acc, t_draft, t_verify)
        super().update(k, n_acc, t_draft, t_verify)

    def state(self):
        st = super().state()
        st.update(cap=getattr(self, "_cap", None), **{"lambda": round(self.edl.lam, 4)})
        return st
