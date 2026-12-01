"""Compare warmed-up CPU and GPU sharded FFTs on the same signal."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np

from sharded_fft import GPUFFT, check_result, cpu_fft, cpu_fft_parallel


N = 32768
WARMUP = 3
REPEATS = 30


def main():
    x = np.arange(N, dtype=np.float64)
    signal = (0.85 * np.sin(2 * np.pi * 13 * x / N)
              + 0.45 * np.sin(2 * np.pi * 37 * x / N)
              + 0.25 * np.cos(2 * np.pi * 83 * x / N)).astype(np.float32)
    gpu = GPUFFT(N)
    with ThreadPoolExecutor(max_workers=2) as executor:
        methods = (
            ("CPU sequential", lambda: cpu_fft(signal)),
            ("CPU parallel shards", lambda: cpu_fft_parallel(signal, executor)),
            ("GPU", lambda: gpu.run(signal)),
        )
        times = {name: [] for name, _ in methods}
        errors = {name: 0.0 for name, _ in methods}
        for iteration in range(WARMUP + REPEATS):
            for offset in range(len(methods)):
                name, run = methods[(iteration + offset) % len(methods)]
                result = run()
                error = check_result(signal, result)
                if iteration >= WARMUP:
                    times[name].append(result.elapsed_ms)
                    errors[name] = max(errors[name], error)

    print(f"Signal: {N:,} float32 samples; {WARMUP} warm-up and {REPEATS} measured runs per method")
    print(f"GPU: {gpu.device.name.strip()}")
    print("Times include shard FFTs and combination; GPU includes transfers and synchronization.")
    print("Setup, input validation and reference checks are outside the timed regions.")
    print(f"{'Method':<22} {'Median ms':>10} {'Min ms':>10} {'Max ms':>10} {'Max error':>12}")
    for name, _ in methods:
        values = times[name]
        print(f"{name:<22} {np.median(values):10.3f} {min(values):10.3f} "
              f"{max(values):10.3f} {errors[name]:12.6g}")
    sequential = np.median(times["CPU sequential"])
    for name in ("CPU parallel shards", "GPU"):
        print(f"{name} vs CPU sequential: {sequential / np.median(times[name]):.2f}x")


if __name__ == "__main__":
    main()
