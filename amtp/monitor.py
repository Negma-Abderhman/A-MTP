"""Runtime resource monitor, controlled memory pressure, and optional GPU energy meter."""
import time
import numpy as np
import psutil
import torch

GB = 1024 ** 3


class ResourceMonitor:
    """Reports memory available to the inference process (bytes)."""

    def __init__(self, device):
        self.device = torch.device(device)
        self.is_cuda = self.device.type == "cuda"

    def free_bytes(self):
        if self.is_cuda:
            free, _ = torch.cuda.mem_get_info(self.device)
            # blocks cached by PyTorch but not in use are also available to us
            cached = torch.cuda.memory_reserved(self.device) - torch.cuda.memory_allocated(self.device)
            return int(free + cached)
        return int(psutil.virtual_memory().available)

    def reset_peak(self):
        if self.is_cuda:
            torch.cuda.reset_peak_memory_stats(self.device)
        self._rss_peak = psutil.Process().memory_info().rss

    def poll_peak(self):
        if not self.is_cuda:
            self._rss_peak = max(self._rss_peak, psutil.Process().memory_info().rss)

    def peak_bytes(self):
        if self.is_cuda:
            return int(torch.cuda.max_memory_allocated(self.device))
        return int(self._rss_peak)


class MemoryPressure:
    """Periodically occupies memory with a ballast buffer so that free memory drops
    below the controller's safety threshold m_safe.

    The schedule is indexed by generated tokens (identical for every method): the ballast is
    ON while the number of generated tokens is in [P, 2P), [3P, 4P), ...
    Its size is chosen once so that free memory falls to `leave_bytes` (< m_safe).
    """

    def __init__(self, monitor, period_tokens, leave_bytes):
        self.monitor, self.period, self.leave = monitor, period_tokens, leave_bytes
        self.ballast, self.on, self.size = None, False, 0

    def calibrate(self):
        self.release()
        self.size = max(0, self.monitor.free_bytes() - self.leave)

    def _alloc(self):
        try:
            if self.monitor.is_cuda:
                self.ballast = torch.empty(self.size, dtype=torch.uint8, device=self.monitor.device)
                self.ballast.fill_(1)
            else:
                self.ballast = np.ones(self.size, dtype=np.uint8)
            self.on = True
        except (RuntimeError, MemoryError):
            self.ballast, self.on = None, False
            self.size = int(self.size * 0.8)

    def release(self):
        if self.ballast is not None:
            self.ballast = None
            if self.monitor.is_cuda:
                torch.cuda.empty_cache()
        self.on = False

    def step(self, n_tokens):
        want = (n_tokens // self.period) % 2 == 1
        if want and not self.on:
            self._alloc()
        elif not want and self.on:
            self.release()


class EnergyMeter:
    """GPU energy via NVML total-energy counter (Volta and newer). None if unavailable."""

    def __init__(self, device):
        self.h = None
        if torch.device(device).type != "cuda":
            return
        try:
            import pynvml
            pynvml.nvmlInit()
            idx = torch.device(device).index or 0
            self.h = pynvml.nvmlDeviceGetHandleByIndex(idx)
            pynvml.nvmlDeviceGetTotalEnergyConsumption(self.h)
            self.nv = pynvml
        except Exception:
            self.h = None

    def read_j(self):
        if self.h is None:
            return None
        return self.nv.nvmlDeviceGetTotalEnergyConsumption(self.h) / 1000.0  # mJ -> J


class Timer:
    def __init__(self, device):
        self.cuda = torch.device(device).type == "cuda"

    def now(self):
        if self.cuda:
            torch.cuda.synchronize()
        return time.perf_counter()


class NetworkEmulator:
    """Emulated edge-cloud link: every call to the (cloud-side) target model costs one round trip.

    rtts_ms        : list of RTT levels; with more than one level the RTT changes every
                     `period_tokens` generated tokens (cycling), emulating a time-varying channel.
    jitter         : relative Gaussian jitter of each round trip.
    The delay is real wall-clock time (time.sleep), so it is included in every latency metric.
    """

    def __init__(self, rtts_ms, period_tokens=32, jitter=0.1, seed=0):
        self.rtts = [r / 1000.0 for r in rtts_ms]
        self.period, self.jitter = period_tokens, jitter
        self.rng = np.random.default_rng(seed)

    def rtt(self, n_tokens):
        return self.rtts[(n_tokens // self.period) % len(self.rtts)]

    def wait(self, n_tokens):
        d = max(0.0, self.rtt(n_tokens) * (1 + self.jitter * self.rng.standard_normal()))
        time.sleep(d)
        return d
