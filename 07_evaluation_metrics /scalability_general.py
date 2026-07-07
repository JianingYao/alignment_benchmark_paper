#!/usr/bin/env python3
"""
evaluation/scalability.py

Reusable benchmarking utilities (generic GPU via NVML):
- PeakSampler: samples peak CPU RSS and per-process GPU memory (NVML)
- scalability_call: times a function call + records peak CPU/GPU during the call

GPU metric:
- process-level GPU memory used by this PID (sum across GPUs), via pynvml
"""

import os
import time
import threading
from dataclasses import dataclass
from typing import Optional, Callable, Any

import psutil

try:
    import pynvml
except Exception:
    pynvml = None

try:
    import torch
except Exception:
    torch = None


@dataclass
class PeakStats:
    cpu_peak_mb: float
    gpu_peak_mb: Optional[float]  # None if GPU tracking disabled/unavailable


class PeakSampler:
    """
    Samples:
      - CPU process RSS -> peak MB
      - GPU memory used by THIS process (NVML) -> peak MB (if pynvml available)
    """
    def __init__(self, sample_interval_s: float = 0.05, track_gpu: bool = True):
        self.sample_interval_s = float(sample_interval_s)

        self._proc = psutil.Process(os.getpid())
        self._pid = os.getpid()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

        self.cpu_peak = 0  # bytes
        self.gpu_peak = 0  # bytes (NVML usedGpuMemory)

        self.track_gpu = bool(track_gpu and (pynvml is not None))
        self._nvml_inited = False
        self._handles = []

    def _nvml_init(self):
        if not self.track_gpu or self._nvml_inited:
            return
        try:
            pynvml.nvmlInit()
            self._nvml_inited = True
            ndev = pynvml.nvmlDeviceGetCount()
            self._handles = [pynvml.nvmlDeviceGetHandleByIndex(i) for i in range(ndev)]
        except Exception:
            self.track_gpu = False
            self._handles = []

    def _nvml_shutdown(self):
        if self._nvml_inited:
            try:
                pynvml.nvmlShutdown()
            except Exception:
                pass
            self._nvml_inited = False

    def _gpu_mem_bytes_this_pid(self) -> int:
        """
        Sum GPU memory used by this PID across all GPUs (compute processes).
        """
        if not self.track_gpu or not self._handles:
            return 0

        total = 0
        for h in self._handles:
            try:
                procs = pynvml.nvmlDeviceGetComputeRunningProcesses(h)
            except Exception:
                procs = []

            for p in procs:
                if getattr(p, "pid", None) == self._pid:
                    used = getattr(p, "usedGpuMemory", 0) or 0
                    total += int(used)
        return total

    def _loop(self):
        while not self._stop.is_set():
            # CPU RSS
            try:
                rss = self._proc.memory_info().rss
                if rss > self.cpu_peak:
                    self.cpu_peak = rss
            except Exception:
                pass

            # GPU process memory (NVML)
            if self.track_gpu:
                try:
                    g = self._gpu_mem_bytes_this_pid()
                    if g > self.gpu_peak:
                        self.gpu_peak = g
                except Exception:
                    pass

            time.sleep(self.sample_interval_s)

    def __enter__(self):
        # baseline
        try:
            self.cpu_peak = self._proc.memory_info().rss
        except Exception:
            self.cpu_peak = 0
        self.gpu_peak = 0

        self._nvml_init()

        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc, tb):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

        if self.track_gpu:
            try:
                self.gpu_peak = max(self.gpu_peak, self._gpu_mem_bytes_this_pid())
            except Exception:
                pass

        self._nvml_shutdown()

    def results(self) -> PeakStats:
        cpu_mb = self.cpu_peak / (1024 ** 2)
        gpu_mb = (self.gpu_peak / (1024 ** 2)) if self.track_gpu else None
        return PeakStats(cpu_peak_mb=cpu_mb, gpu_peak_mb=gpu_mb)


@dataclass
class BenchResult:
    elapsed_s: float
    elapsed_min: float
    cpu_peak_mb: float
    gpu_peak_mb: Optional[float]


def scalability_call(
    fn: Callable[..., Any],
    *args,
    sample_interval_s: float = 0.05,
    track_gpu: bool = True,   # NVML process-level GPU
    cuda_sync: bool = True,
    **kwargs,
) -> BenchResult:
    """
    Benchmarks ONE function call:
      - wall time
      - peak CPU RSS during call
      - peak GPU memory used by this PID during call (NVML), if available

    cuda_sync:
      Only affects timing accuracy for PyTorch CUDA kernels.
      Safe to keep True; no-op if torch/cuda not available.
    """
    use_cuda = False
    if cuda_sync and (torch is not None):
        try:
            use_cuda = bool(torch.cuda.is_available())
        except Exception:
            use_cuda = False

    if use_cuda and cuda_sync:
        try:
            torch.cuda.synchronize()
        except Exception:
            pass

    with PeakSampler(sample_interval_s=sample_interval_s, track_gpu=track_gpu) as sampler:
        t0 = time.perf_counter()
        out = fn(*args, **kwargs)
        if use_cuda and cuda_sync:
            try:
                torch.cuda.synchronize()
            except Exception:
                pass
        t1 = time.perf_counter()

    stats = sampler.results()
    elapsed_s = t1 - t0
    return BenchResult(
        elapsed_s=elapsed_s,
        elapsed_min=elapsed_s / 60.0,
        cpu_peak_mb=stats.cpu_peak_mb,
        gpu_peak_mb=stats.gpu_peak_mb,
    )
