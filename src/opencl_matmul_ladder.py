"""OpenCL float32 matrix-multiplication ladder."""

import argparse
import csv
import statistics
import sys
from pathlib import Path

import numpy as np
import pyopencl as cl


KERNEL_SOURCE = r"""
__kernel void naive(__global const float *a, __global const float *b,
                    __global float *c, const int n) {
    size_t col = get_global_id(0), row = get_global_id(1);
    if (row >= n || col >= n) return;
    float sum = 0.0f;
    for (int k = 0; k < n; ++k)
        sum = fma(a[row * n + k], b[k * n + col], sum);
    c[row * n + col] = sum;
}

#define DEFINE_TILED(T) \
__kernel void tiled##T(__global const float *a, __global const float *b, \
                       __global float *c, const int n) { \
    const size_t col = get_global_id(0), row = get_global_id(1); \
    const int lx = get_local_id(0), ly = get_local_id(1); \
    __local float tile_a[T][T], tile_b[T][T]; \
    float sum = 0.0f; \
    for (size_t base = 0; base < (size_t)n; base += T) { \
        size_t ak = base + lx, bk = base + ly; \
        tile_a[ly][lx] = row < n && ak < n ? a[row * n + ak] : 0.0f; \
        tile_b[ly][lx] = bk < n && col < n ? b[bk * n + col] : 0.0f; \
        barrier(CLK_LOCAL_MEM_FENCE); \
        for (int k = 0; k < T; ++k) \
            sum = fma(tile_a[ly][k], tile_b[k][lx], sum); \
        barrier(CLK_LOCAL_MEM_FENCE); \
    } \
    if (row < n && col < n) c[row * n + col] = sum; \
}
DEFINE_TILED(8)
DEFINE_TILED(16)
DEFINE_TILED(32)
"""


def gpu_device():
    devices = [
        device
        for platform in cl.get_platforms()
        for device in platform.get_devices()
        if (device.type & cl.device_type.GPU)
        and device.available and device.compiler_available
    ]
    if not devices:
        raise RuntimeError("No available OpenCL GPU with a compiler was found")
    return devices[0]


def run_ladder(n, warmup, reps, csv_path=None):
    device = gpu_device()
    context = cl.Context([device])
    queue = cl.CommandQueue(
        context, properties=cl.command_queue_properties.PROFILING_ENABLE
    )
    program = cl.Program(context, KERNEL_SOURCE).build()
    rng = np.random.default_rng(42)
    a = rng.standard_normal((n, n), dtype=np.float32)
    b = rng.standard_normal((n, n), dtype=np.float32)
    reference = a @ b
    output = np.empty_like(reference)
    flags = cl.mem_flags
    a_gpu = cl.Buffer(context, flags.READ_ONLY | flags.COPY_HOST_PTR, hostbuf=a)
    b_gpu = cl.Buffer(context, flags.READ_ONLY | flags.COPY_HOST_PTR, hostbuf=b)
    out_gpu = cl.Buffer(context, flags.WRITE_ONLY, output.nbytes)

    rungs = [("0 naive", cl.Kernel(program, "naive"), None)]
    for tile in (8, 16, 32):
        kernel = cl.Kernel(program, f"tiled{tile}")
        kernel_limit = kernel.get_work_group_info(
            cl.kernel_work_group_info.WORK_GROUP_SIZE, device
        )
        local_bytes = kernel.get_work_group_info(
            cl.kernel_work_group_info.LOCAL_MEM_SIZE, device
        )
        if (tile * tile > min(device.max_work_group_size, kernel_limit)
                or tile > device.max_work_item_sizes[0]
                or tile > device.max_work_item_sizes[1]
                or local_bytes > device.local_mem_size):
            print(f"Skipping tile {tile}: device or kernel work-group/local-memory limit")
            continue
        rungs.append((f"{tile}x{tile} local tiles", kernel, tile))

    print(f"OpenCL GPU: {device.name.strip()} | platform: {device.platform.name.strip()}")
    print(f"{n}x{n} float32 | warmup={warmup} reps={reps}")
    print("Device event timings; excludes compilation, allocation and host transfers")
    print(f"{'kernel':<22} {'median ms':>10} {'min ms':>10} "
          f"{'GFLOPS':>10} {'speedup':>9} {'maxdiff':>12}")
    results = []
    baseline = None
    for name, kernel, tile in rungs:
        kernel.set_args(a_gpu, b_gpu, out_gpu, np.int32(n))
        global_size = (n, n) if tile is None else (
            ((n + tile - 1) // tile) * tile,
            ((n + tile - 1) // tile) * tile,
        )
        local_size = None if tile is None else (tile, tile)
        for _ in range(warmup):
            cl.enqueue_nd_range_kernel(queue, kernel, global_size, local_size).wait()
        samples = []
        for _ in range(reps):
            event = cl.enqueue_nd_range_kernel(queue, kernel, global_size, local_size)
            event.wait()
            samples.append((event.profile.end - event.profile.start) / 1e6)
        cl.enqueue_copy(queue, output, out_gpu).wait()
        diff = float(np.max(np.abs(output - reference)))
        if not np.all(np.isfinite(output)) or not np.allclose(
                output, reference, rtol=1e-4, atol=1e-3):
            raise RuntimeError(f"{name} failed the CPU reference check (maxdiff={diff})")
        median = statistics.median(samples)
        if median <= 0:
            raise RuntimeError(f"{name} produced an invalid OpenCL profiling time")
        if baseline is None:
            baseline = median
        gflops = 2 * n ** 3 / (median * 1e6)
        speedup = baseline / median
        print(f"{name:<22} {median:10.3f} {min(samples):10.3f} "
              f"{gflops:10.2f} {speedup:8.2f}x {diff:12.3g}", flush=True)
        results.append([name, device.name.strip(), n, warmup, reps, median,
                        min(samples), gflops, speedup, diff])
    if csv_path:
        with csv_path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(["kernel", "device", "n", "warmup", "reps", "median_ms",
                             "min_ms", "gflops", "speedup_vs_naive", "max_abs_diff"])
            writer.writerows(results)
        print(f"Wrote {csv_path}")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=512)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--reps", type=int, default=5)
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    if not 0 < args.n <= 46340 or args.warmup < 0 or args.reps < 1:
        parser.error("n must be between 1 and 46340; warmup must be non-negative and reps positive")
    run_ladder(args.n, args.warmup, args.reps, args.csv)


if __name__ == "__main__":
    try:
        main()
    except (cl.Error, RuntimeError) as error:
        print(f"OpenCL ladder failed: {error}", file=sys.stderr)
        sys.exit(1)
