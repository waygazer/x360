"""Compare a compiled multithreaded CPU with an OpenCL GPU on sine synthesis."""

import argparse
import csv
import ctypes
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import pyopencl as cl

from opencl_matmul_ladder import gpu_device


SOURCE = """
__kernel void signal(__global const float *input, __global float *output,
                     const int count, const int terms) {
    size_t i = get_global_id(0);
    if (i >= count) return;
    float sum = 0.0f;
    for (int k = 0; k < terms; ++k)
        sum += sin(input[i] + (float)k * 0.013f);
    output[i] = sum;
}
"""


class SignalCPU:
    def __init__(self, library_path):
        self.library = ctypes.CDLL(str(library_path.resolve()))
        self.function = self.library.signal_cpu
        self.float_pointer = ctypes.POINTER(ctypes.c_float)
        self.function.argtypes = [self.float_pointer, self.float_pointer, ctypes.c_size_t, ctypes.c_int]
        self.function.restype = None
        self.library.signal_cpu_max_threads.argtypes = []
        self.library.signal_cpu_max_threads.restype = ctypes.c_int
        self.threads = self.library.signal_cpu_max_threads()

    def run(self, inputs, output, terms):
        self.function(inputs.ctypes.data_as(self.float_pointer),
                      output.ctypes.data_as(self.float_pointer), inputs.size, terms)


class SignalGPU:
    def __init__(self, count, terms):
        self.device = gpu_device()
        self.context = cl.Context([self.device])
        self.queue = cl.CommandQueue(self.context)
        self.program = cl.Program(self.context, SOURCE).build()
        self.kernel = cl.Kernel(self.program, "signal")
        self.input_buffer = cl.Buffer(self.context, cl.mem_flags.READ_ONLY, count * 4)
        self.output_buffer = cl.Buffer(self.context, cl.mem_flags.WRITE_ONLY, count * 4)
        self.kernel.set_args(self.input_buffer, self.output_buffer, np.int32(count), np.int32(terms))
        self.count = count

    def run(self, inputs, output):
        cl.enqueue_copy(self.queue, self.input_buffer, inputs, is_blocking=False)
        cl.enqueue_nd_range_kernel(self.queue, self.kernel, (self.count,), None)
        cl.enqueue_copy(self.queue, output, self.output_buffer, is_blocking=False).wait()


def median_time(action, warmup, reps):
    for _ in range(warmup):
        action()
    samples = []
    for _ in range(reps):
        start = time.perf_counter()
        action()
        samples.append((time.perf_counter() - start) * 1000)
    return statistics.median(samples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=262144)
    parser.add_argument("--terms", type=int, default=128)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--reps", type=int, default=5)
    parser.add_argument("--cpu-library", type=Path, default=Path("out") / "cpu_signal.dll")
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    if not 0 < args.count <= 2147483647 or not 0 < args.terms <= 2147483647 or args.warmup < 1 or args.reps < 1:
        parser.error("count and terms must be positive 32-bit integers; warmup and reps must be positive")

    cpu = SignalCPU(args.cpu_library)
    gpu = SignalGPU(args.count, args.terms)
    rng = np.random.default_rng(42)
    inputs = rng.uniform(-5, 5, args.count).astype(np.float32)
    cpu_out = np.empty_like(inputs)
    gpu_out = np.empty_like(inputs)
    print(f"GPU: {gpu.device.name.strip()} | {args.count} samples x {args.terms} sine terms", flush=True)
    cpu_ms = median_time(lambda: cpu.run(inputs, cpu_out, args.terms), args.warmup, args.reps)
    gpu_ms = median_time(lambda: gpu.run(inputs, gpu_out), args.warmup, args.reps)
    if not np.all(np.isfinite(cpu_out)) or not np.all(np.isfinite(gpu_out)):
        raise RuntimeError("CPU or GPU output contains non-finite values")
    max_diff = float(np.max(np.abs(cpu_out - gpu_out)))
    if not np.allclose(gpu_out, cpu_out, rtol=1e-4, atol=1e-3):
        raise RuntimeError(f"GPU and CPU outputs disagree (maxdiff={max_diff})")
    speedup = cpu_ms / gpu_ms
    print(f"CPU (OpenMP max {cpu.threads} threads + sinf): {cpu_ms:.3f} ms")
    print(f"GPU (OpenCL sin):    {gpu_ms:.3f} ms")
    print(f"CPU/GPU speedup:     {speedup:.2f}x")
    print(f"Max absolute diff:   {max_diff:.6g}")
    print("Median wall times include GPU input/output copies; setup and allocations excluded.")
    if args.csv:
        with args.csv.open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(["device", "samples", "terms", "warmup", "reps", "cpu_max_threads", "cpu_ms",
                             "gpu_end_to_end_ms", "cpu_over_gpu", "max_abs_diff"])
            writer.writerow([gpu.device.name.strip(), args.count, args.terms, args.warmup,
                             args.reps, cpu.threads, cpu_ms, gpu_ms, speedup, max_diff])
        print(f"Wrote {args.csv}")


if __name__ == "__main__":
    try:
        main()
    except (cl.Error, RuntimeError, OSError) as error:
        print(f"Signal comparison failed: {error}", file=sys.stderr)
        sys.exit(1)
