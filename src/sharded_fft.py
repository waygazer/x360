"""Radix-2 FFT using even/odd shards on the CPU or OpenCL GPU."""

import time
from dataclasses import dataclass

import numpy as np
import pyopencl as cl

from opencl_matmul_ladder import gpu_device


SOURCE = r"""
#define PI_F 3.14159265358979323846f
__kernel void split_reverse(__global const float *x, __global float2 *shards,
                            const int m, const int bits) {
    size_t i = get_global_id(0), rank = get_global_id(1);
    uint v = (uint)i, reversed = 0;
    for (int j = 0; j < bits; ++j) {
        reversed = (reversed << 1) | (v & 1);
        v >>= 1;
    }
    shards[rank * m + reversed] = (float2)(x[2 * i + rank], 0.0f);
}

__kernel void fft_stage(__global const float2 *src, __global float2 *dst,
                        const int m, const int step) {
    size_t pair = get_global_id(0), rank = get_global_id(1);
    size_t span = step / 2, j = pair % span;
    size_t a = rank * m + (pair / span) * step + j;
    size_t b = a + span;
    float angle = -2.0f * PI_F * (float)j / (float)step;
    float2 w = (float2)(cos(angle), sin(angle)), v = src[b];
    float2 product = (float2)(w.x * v.x - w.y * v.y, w.x * v.y + w.y * v.x);
    dst[a] = src[a] + product;
    dst[b] = src[a] - product;
}

__kernel void combine(__global const float2 *shards, __global float2 *out,
                      const int m) {
    size_t k = get_global_id(0);
    float angle = -PI_F * (float)k / (float)m;
    float2 w = (float2)(cos(angle), sin(angle)), odd = shards[m + k];
    float2 product = (float2)(w.x * odd.x - w.y * odd.y,
                             w.x * odd.y + w.y * odd.x);
    out[k] = shards[k] + product;
    out[k + m] = shards[k] - product;
}
"""


@dataclass
class FFTResult:
    even: np.ndarray
    odd: np.ndarray
    combined: np.ndarray
    elapsed_ms: float
    label: str


def validate_signal(signal):
    if signal.ndim != 1 or signal.dtype != np.float32 or not signal.flags.c_contiguous:
        raise ValueError("signal must be a contiguous one-dimensional float32 array")
    n = signal.size
    if n < 2 or n & (n - 1):
        raise ValueError("signal length must be a power of two and at least 2")
    if not np.all(np.isfinite(signal)):
        raise ValueError("signal must contain finite values")


def combine_cpu(signal, even, odd):
    m = signal.size // 2
    weights = np.exp(-2j * np.pi * np.arange(m) / signal.size)
    product = weights * odd
    return np.concatenate((even + product, even - product))


def cpu_fft(signal):
    validate_signal(signal)
    start = time.perf_counter()
    even = np.fft.fft(signal[::2])
    odd = np.fft.fft(signal[1::2])
    combined = combine_cpu(signal, even, odd)
    elapsed = (time.perf_counter() - start) * 1000
    return FFTResult(even, odd, combined, elapsed, "NumPy CPU FFT")


def cpu_fft_parallel(signal, executor):
    validate_signal(signal)
    start = time.perf_counter()
    even_future = executor.submit(np.fft.fft, signal[::2])
    odd_future = executor.submit(np.fft.fft, signal[1::2])
    even, odd = even_future.result(), odd_future.result()
    combined = combine_cpu(signal, even, odd)
    elapsed = (time.perf_counter() - start) * 1000
    return FFTResult(even, odd, combined, elapsed, "NumPy CPU FFT, parallel shards")


class GPUFFT:
    def __init__(self, n):
        if n < 2 or n & (n - 1) or n > 2147483647:
            raise ValueError("length must be a power of two from 2 through 2^30")
        self.n = n
        self.m = n // 2
        self.device = gpu_device()
        self.context = cl.Context([self.device])
        self.queue = cl.CommandQueue(self.context)
        program = cl.Program(self.context, SOURCE).build()
        self.split = cl.Kernel(program, "split_reverse")
        self.stage = cl.Kernel(program, "fft_stage")
        self.combine = cl.Kernel(program, "combine")
        self.input = cl.Buffer(self.context, cl.mem_flags.READ_ONLY, n * 4)
        self.scratch1 = cl.Buffer(self.context, cl.mem_flags.READ_WRITE, n * 8)
        self.scratch2 = cl.Buffer(self.context, cl.mem_flags.READ_WRITE, n * 8)
        self.output = cl.Buffer(self.context, cl.mem_flags.WRITE_ONLY, n * 8)

    def run(self, signal):
        validate_signal(signal)
        if signal.size != self.n:
            raise ValueError("signal length does not match GPU FFT")
        shards = np.empty((2, self.m), dtype=np.complex64)
        combined = np.empty(self.n, dtype=np.complex64)
        start = time.perf_counter()
        cl.enqueue_copy(self.queue, self.input, signal, is_blocking=False)
        self.split.set_args(self.input, self.scratch1, np.int32(self.m),
                            np.int32(self.m.bit_length() - 1))
        cl.enqueue_nd_range_kernel(self.queue, self.split, (self.m, 2), None)
        source, target = self.scratch1, self.scratch2
        for stage in range(1, self.m.bit_length()):
            self.stage.set_args(source, target, np.int32(self.m), np.int32(1 << stage))
            cl.enqueue_nd_range_kernel(self.queue, self.stage, (self.m // 2, 2), None)
            source, target = target, source
        self.combine.set_args(source, self.output, np.int32(self.m))
        cl.enqueue_nd_range_kernel(self.queue, self.combine, (self.m,), None)
        cl.enqueue_copy(self.queue, shards, source, is_blocking=False)
        cl.enqueue_copy(self.queue, combined, self.output, is_blocking=False).wait()
        elapsed = (time.perf_counter() - start) * 1000
        return FFTResult(shards[0], shards[1], combined, elapsed,
                         f"{self.device.name.strip()} OpenCL")


def check_result(signal, result):
    expected = np.fft.fft(signal)
    expected_even = np.fft.fft(signal[::2])
    expected_odd = np.fft.fft(signal[1::2])
    differences = []
    for name, actual, reference in (
            ("even shard", result.even, expected_even),
            ("odd shard", result.odd, expected_odd),
            ("combined", result.combined, expected)):
        if actual.shape != reference.shape or not np.all(np.isfinite(actual)):
            raise RuntimeError(f"{name} FFT has the wrong shape or contains non-finite values")
        difference = float(np.max(np.abs(actual - reference)))
        tolerance = 0.001 + 0.0001 * float(np.max(np.abs(reference)))
        if difference > tolerance:
            raise RuntimeError(f"{name} FFT differs from reference: {difference:.6g} > {tolerance:.6g}")
        differences.append(difference)
    return max(differences)
