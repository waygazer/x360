"""A first GPU program: add two arrays with OpenCL."""

import numpy as np
import pyopencl as cl


source = """
__kernel void add(__global const float *a,
                  __global const float *b,
                  __global float *out,
                  const int n) {
    size_t i = get_global_id(0);
    if (i < n) out[i] = a[i] + b[i];
}
"""

devices = [d for p in cl.get_platforms() for d in p.get_devices()
           if d.type & cl.device_type.GPU and d.available and d.compiler_available]
if not devices:
    raise RuntimeError("No available OpenCL GPU with a compiler was found")
device = devices[0]
context = cl.Context([device])
queue = cl.CommandQueue(context)
program = cl.Program(context, source).build()

n = 1_000_000
a = np.arange(n, dtype=np.float32)
b = np.full(n, 2, dtype=np.float32)
result = np.empty_like(a)
flags = cl.mem_flags
a_gpu = cl.Buffer(context, flags.READ_ONLY | flags.COPY_HOST_PTR, hostbuf=a)
b_gpu = cl.Buffer(context, flags.READ_ONLY | flags.COPY_HOST_PTR, hostbuf=b)
out_gpu = cl.Buffer(context, flags.WRITE_ONLY, result.nbytes)

kernel = cl.Kernel(program, "add")
kernel.set_args(a_gpu, b_gpu, out_gpu, np.int32(n))
cl.enqueue_nd_range_kernel(queue, kernel, (n,), None)
cl.enqueue_copy(queue, result, out_gpu).wait()

np.testing.assert_array_equal(result, a + b)
print(f"OpenCL GPU: {device.name.strip()}")
print(f"First five results: {result[:5]}")
print(f"All {n:,} results match the CPU reference.")
