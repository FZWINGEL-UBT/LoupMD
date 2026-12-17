#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Run *one* MD executable under the existing workstation guard; record its GPU residency.

Use a separate interpreter so JAX, CUDA and native allocators are untouched.
NVML reports memory held by that process, including context and cached pages,
not live tensor bytes or the board total. Sampled maxima are lower bounds.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
import subprocess
import sys
import threading
from time import perf_counter_ns

import pynvml as nv


def measure(device, command, trace):
    period = 0.02
    samples = []
    stop = threading.Event()
    start = end = None

    def sample(pid):
        while not stop.is_set():
            for process in nv.nvmlDeviceGetComputeRunningProcesses(device):
                if process.pid == pid:
                    if process.usedGpuMemory is None:
                        raise RuntimeError('NVML process accounting unavailable')
                    samples.append((perf_counter_ns(), process.usedGpuMemory))
                    break
            stop.wait(period)

    with subprocess.Popen(command, stdout=subprocess.PIPE) as proc, ThreadPoolExecutor(1) as pool:
        sampler = pool.submit(sample, proc.pid)
        try:
            for line in proc.stdout:
                if line.startswith(b'nve step='):
                    end = perf_counter_ns()
                    if start is None:
                        start = end
                if line.startswith(b'REFERENCE '):
                    result = json.loads(line[len(b'REFERENCE '):])
                    start, end = result['wall_start_ns'], result['wall_end_ns']
                sys.stdout.buffer.write(line)
                sys.stdout.buffer.flush()
        finally:
            stop.set()
            sampler.result()
    with trace.open('x', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(('monotonic_ns', 'process_bytes'))
        writer.writerows(samples)
    if proc.returncode:
        return proc.returncode
    if start is None or end <= start:
        raise ValueError('missing or empty integration window')
    active = [value for t, value in samples if start <= t <= end]
    if len(active) < 10 or min(active) <= 0:
        raise ValueError('too few positive NVML samples; extend the trajectory')
    print('RESIDENCY', json.dumps(dict(device=nv.nvmlDeviceGetName(device),
          sample_period_s=period, samples=len(samples), md_samples=len(active),
          window_start_ns=start, window_end_ns=end, md_min_bytes=min(active),
          md_max_bytes=max(active), process_max_bytes=max(value for _, value in samples)), sort_keys=True))
    return 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', type=int, default=0, help='physical NVML index, not CUDA ordinal')
    parser.add_argument('trace', type=Path)
    parser.add_argument('command', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if not args.command or args.trace.exists():
        parser.error('need a new trace path and an MD command')
    nv.nvmlInit()
    try:
        sys.exit(measure(nv.nvmlDeviceGetHandleByIndex(args.device), args.command, args.trace))
    finally:
        nv.nvmlShutdown()
