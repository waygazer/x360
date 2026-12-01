"""Compare NumPy CPU matmul with CLBlast OpenCL GPU matmul."""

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


class CLBlast:
    def __init__(self, path):
        self.library = ctypes.CDLL(str(path))
        self.sgemm = self.library.CLBlastSgemm
        size = ctypes.c_size_t
        pointer = ctypes.c_void_p
        self.sgemm.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, size, size, size,
            ctypes.c_float, pointer, size, size, pointer, size, size,
            ctypes.c_float, pointer, size, size, ctypes.POINTER(pointer),
            ctypes.POINTER(pointer),
        ]
        self.sgemm.restype = ctypes.c_int

    def multiply(self, queue, a, b, out, n):
        queue_handle = ctypes.c_void_p(queue.int_ptr)
        status = self.sgemm(
            101, 111, 111, n, n, n, 1.0,
            a.int_ptr, 0, n, b.int_ptr, 0, n,
            0.0, out.int_ptr, 0, n, ctypes.byref(queue_handle), None,
        )
        if status != 0:
            raise RuntimeError(f"CLBlastSgemm failed with status {status}")


def median_time(action, warmup, reps):
    for _ in range(warmup):
        action()
    samples = []
    for _ in range(reps):
        start = time.perf_counter()
        action()
        samples.append((time.perf_counter() - start) * 1000)
    return statistics.median(samples)


def compare(n, warmup, reps, blas):
    device = gpu_device()
    context = cl.Context([device])
    queue = cl.CommandQueue(context)
    rng = np.random.default_rng(42)
    a = rng.standard_normal((n, n), dtype=np.float32)
    b = rng.standard_normal((n, n), dtype=np.float32)
    cpu_out = np.empty_like(a)
    gpu_out = np.empty_like(a)
    flags = cl.mem_flags
    a_gpu = cl.Buffer(context, flags.READ_ONLY, a.nbytes)
    b_gpu = cl.Buffer(context, flags.READ_ONLY, b.nbytes)
    out_gpu = cl.Buffer(context, flags.READ_WRITE, gpu_out.nbytes)

    def cpu():
        np.matmul(a, b, out=cpu_out)

    def gpu_end_to_end():
        cl.enqueue_copy(queue, a_gpu, a, is_blocking=False)
        cl.enqueue_copy(queue, b_gpu, b, is_blocking=False)
        blas.multiply(queue, a_gpu, b_gpu, out_gpu, n)
        cl.enqueue_copy(queue, gpu_out, out_gpu, is_blocking=False).wait()

    def gpu_resident():
        blas.multiply(queue, a_gpu, b_gpu, out_gpu, n)
        queue.finish()

    cpu_ms = median_time(cpu, warmup, reps)
    gpu_ms = median_time(gpu_end_to_end, warmup, reps)
    if not np.all(np.isfinite(cpu_out)) or not np.all(np.isfinite(gpu_out)):
        raise RuntimeError("CPU or GPU output contains non-finite values")
    diff = float(np.max(np.abs(cpu_out - gpu_out)))
    if not np.allclose(gpu_out, cpu_out, rtol=1e-4, atol=1e-3):
        raise RuntimeError(f"GPU result does not match CPU result (maxdiff={diff})")
    resident_ms = median_time(gpu_resident, warmup, reps)
    cl.enqueue_copy(queue, gpu_out, out_gpu).wait()
    if not np.all(np.isfinite(gpu_out)) or not np.allclose(
            gpu_out, cpu_out, rtol=1e-4, atol=1e-3):
        raise RuntimeError("GPU-resident result does not match CPU result")
    print(f"{n:5d} {cpu_ms:12.3f} {gpu_ms:12.3f} {resident_ms:12.3f} "
          f"{cpu_ms / gpu_ms:9.2f}x {diff:12.3g}", flush=True)
    return [n, device.name.strip(), warmup, reps, cpu_ms, gpu_ms,
            resident_ms, cpu_ms / gpu_ms, diff]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", type=int, nargs="+", default=[512, 1024, 2048])
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--reps", type=int, default=5)
    parser.add_argument("--csv", type=Path)
    parser.add_argument(
        "--clblast", type=Path,
        default=Path(sys.prefix) / "CLBlast-1.5.3-Windows-x64" / "lib" / "clblast.dll",
    )
    args = parser.parse_args()
    if any(n <= 0 or n > 46340 for n in args.sizes) or args.warmup < 1 or args.reps < 1:
        parser.error("sizes must be 1..46340; warmup and reps must be positive")
    blas = CLBlast(args.clblast)
    print(f"GPU: {gpu_device().name.strip()} | float32 | warmup={args.warmup} reps={args.reps}")
    print("Median wall times: GPU end-to-end includes input/output transfers and synchronization.")
    print("GPU resident excludes transfers; both modes reuse allocated buffers and exclude initialization.")
    print(f"{'n':>5} {'CPU ms':>12} {'GPU total ms':>12} {'GPU resid ms':>12} "
          f"{'speedup':>10} {'maxdiff':>12}", flush=True)
    results = [compare(n, args.warmup, args.reps, blas) for n in args.sizes]
    if args.csv:
        with args.csv.open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(["n", "device", "warmup", "reps", "cpu_ms", "gpu_end_to_end_ms",
                             "gpu_resident_ms", "speedup_vs_cpu", "max_abs_diff"])
            writer.writerows(results)
        print(f"Wrote {args.csv}")


if __name__ == "__main__":
    try:
        main()
    except (cl.Error, RuntimeError, OSError) as error:
        print(f"OpenCL BLAS comparison failed: {error}", file=sys.stderr)
        sys.exit(1)
