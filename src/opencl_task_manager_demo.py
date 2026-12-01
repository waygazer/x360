"""Run separate CPU and OpenCL GPU matmul phases for Task Manager."""

import argparse
import math
import sys
import time

import numpy as np
import pyopencl as cl

from opencl_matmul_ladder import KERNEL_SOURCE, gpu_device


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=1024)
    parser.add_argument("--seconds", type=float, default=20,
                        help="minimum duration of each phase (default: 20)")
    parser.add_argument("--no-pause", action="store_true",
                        help="start each phase without waiting for Enter")
    args = parser.parse_args()
    if not 0 < args.n <= 46340 or not math.isfinite(args.seconds) or args.seconds <= 0:
        parser.error("n must be between 1 and 46340; seconds must be finite and positive")

    n = args.n
    rng = np.random.default_rng(42)
    a = rng.standard_normal((n, n), dtype=np.float32)
    b = rng.standard_normal((n, n), dtype=np.float32)
    cpu_output = np.empty_like(a)
    gpu_output = np.empty_like(a)
    device = gpu_device()
    context = cl.Context([device])
    queue = cl.CommandQueue(context, properties=cl.command_queue_properties.PROFILING_ENABLE)
    program = cl.Program(context, KERNEL_SOURCE).build()
    kernel = cl.Kernel(program, "naive")
    flags = cl.mem_flags
    a_gpu = cl.Buffer(context, flags.READ_ONLY | flags.COPY_HOST_PTR, hostbuf=a)
    b_gpu = cl.Buffer(context, flags.READ_ONLY | flags.COPY_HOST_PTR, hostbuf=b)
    out_gpu = cl.Buffer(context, flags.WRITE_ONLY, a.nbytes)
    kernel.set_args(a_gpu, b_gpu, out_gpu, np.int32(n))

    print(f"GPU: {device.name.strip()} | shape: {n}x{n} float32", flush=True)
    print("Watch CPU and GPU in Task Manager > Performance. Select a GPU compute engine if available.")
    print("Both phases use the same inputs; timings are not directly comparable.", flush=True)

    if not args.no_pause:
        input("\nPress Enter to start the CPU phase...")
    print("CPU phase: NumPy matmul; no OpenCL kernels are launched.", flush=True)
    start = time.perf_counter()
    cpu_iterations = 0
    while True:
        np.matmul(a, b, out=cpu_output)
        cpu_iterations += 1
        if time.perf_counter() - start >= args.seconds:
            break
    cpu_wall = time.perf_counter() - start
    print(f"CPU phase complete: {cpu_iterations} matmuls in {cpu_wall:.2f} s "
          f"({cpu_wall * 1000 / cpu_iterations:.2f} ms/matmul wall time).", flush=True)

    if not args.no_pause:
        input("\nPress Enter to start the GPU phase...")
    print("GPU phase: naive OpenCL matmul; the CPU submits work and waits.", flush=True)
    start = time.perf_counter()
    gpu_iterations = 0
    gpu_ns = 0
    while True:
        event = cl.enqueue_nd_range_kernel(queue, kernel, (n, n), None)
        event.wait()
        gpu_ns += event.profile.end - event.profile.start
        gpu_iterations += 1
        if time.perf_counter() - start >= args.seconds:
            break
    gpu_wall = time.perf_counter() - start
    if gpu_ns <= 0:
        raise RuntimeError("OpenCL reported invalid profiling times")
    print(f"GPU phase complete: {gpu_iterations} matmuls in {gpu_wall:.2f} s "
          f"({gpu_ns / gpu_iterations / 1e6:.2f} ms/matmul device time).", flush=True)

    cl.enqueue_copy(queue, gpu_output, out_gpu).wait()
    max_diff = float(np.max(np.abs(gpu_output - cpu_output)))
    if not np.all(np.isfinite(gpu_output)) or not np.allclose(
            gpu_output, cpu_output, rtol=1e-4, atol=1e-3):
        raise RuntimeError(f"GPU output does not match CPU output (maxdiff={max_diff})")
    print(f"Correctness check passed; maximum absolute difference: {max_diff:.3g}")


if __name__ == "__main__":
    try:
        main()
    except (cl.Error, RuntimeError) as error:
        print(f"OpenCL demo failed: {error}", file=sys.stderr)
        sys.exit(1)
