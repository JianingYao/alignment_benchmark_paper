#!/usr/bin/env python3
"""Record elapsed time, CPU RSS and peak CUDA memory.

Task: runtime and peak memory during simulated multi-section reconstruction.
Example: stats = scalability_call(reconstruct, slices, track_gpu=True)
Memory is reported in MiB. GPU monitoring uses PyTorch CUDA allocation statistics.
"""
import os
import time
import threading
from dataclasses import dataclass
from typing import Optional, Callable, Any, Dict

import psutil

try:
    import torch
except Exception:
    torch = None

@dataclass
class PeakStats:
    cpu_peak_mb: float
    gpu_peak_mb: Optional[float]


class PeakSampler:
    """
    Samples:
      - CPU process RSS -> peak MB
      - GPU peak allocated memory (PyTorch) -> peak MB (if torch + CUDA available)
    """
    def __init__(self, sample_interval_s: float = 0.05, track_gpu: bool = True):
        self.sample_interval_s = float(sample_interval_s)

        self._proc = psutil.Process(os.getpid())
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

        self.cpu_peak = 0
        self.gpu_peak = 0

        self.track_gpu = False
        if track_gpu and (torch is not None):
            try:
                self.track_gpu = bool(torch.cuda.is_available())
            except Exception:
                self.track_gpu = False

    def _loop(self):
        while not self._stop.is_set():
            try:
                rss = self._proc.memory_info().rss
                if rss > self.cpu_peak:
                    self.cpu_peak = rss
            except Exception:
                pass

            if self.track_gpu:
                try:
                    g = torch.cuda.max_memory_allocated()
                    if g > self.gpu_peak:
                        self.gpu_peak = g
                except Exception:
                    pass

            time.sleep(self.sample_interval_s)

    def __enter__(self):
        self.cpu_peak = self._proc.memory_info().rss
        self.gpu_peak = 0

        if self.track_gpu:
            try:
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            except Exception:
                pass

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
                torch.cuda.synchronize()
                self.gpu_peak = max(self.gpu_peak, torch.cuda.max_memory_allocated())
            except Exception:
                pass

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
    track_gpu: bool = True,
    cuda_sync: bool = True,
    **kwargs,
) -> BenchResult:
    """
    Benchmarks ONE function call:
      - wall time
      - peak CPU RSS during call
      - peak PyTorch CUDA allocated memory during call (if available)

    cuda_sync:
      If True and CUDA is available, sync before and after for accurate timing/peaks.
    """
    use_cuda = False
    if track_gpu and (torch is not None):
        try:
            use_cuda = bool(torch.cuda.is_available())
        except Exception:
            use_cuda = False

    if use_cuda and cuda_sync:
        try:
            torch.cuda.empty_cache()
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
