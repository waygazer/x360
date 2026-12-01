# Getting started programming your laptop GPU

This guide uses the **Intel UHD Graphics** integrated GPU in your laptop, Windows,
Python, and OpenCL. You will run a real GPU program, see how it works, and try
the signal and FFT examples in this folder.

## 1. What are we programming?

Your laptop's Intel Core i3-10110U contains a CPU and an integrated GPU. The CPU
is good at general-purpose, branching work. The GPU can run many similar
operations across many data elements. The GPU and CPU share system memory and
other resources; that does **not** make data movement, synchronization, or
competing for memory bandwidth free.

We will use:

- **OpenCL**, a system for running computations on devices such as GPUs.
- **The Intel graphics driver**, which supplies the OpenCL GPU runtime and
  compiler. PyOpenCL does not replace this driver.
- **Python and NumPy** to prepare data and check results.
- **PyOpenCL** to compile a GPU program, allocate buffers and submit work.
- **OpenCL C** for the GPU code, called a *kernel*.

NVIDIA CUDA examples need an NVIDIA CUDA-capable GPU; your Intel UHD GPU uses
the OpenCL examples instead. You do not need CUDA or CLBlast for the first
example below.

## 2. Open the project and check the setup

Open **PowerShell** and run:

```powershell
Set-Location D:\x360
.\.venv-opencl\Scripts\python.exe --version
.\.venv-opencl\Scripts\python.exe -c "import numpy, pyopencl; print('NumPy and PyOpenCL are available')"
```

The `.venv-opencl` environment was already set up for your earlier examples.
If it is missing, create it and install the dependencies:

```powershell
python -m venv .venv-opencl
.\.venv-opencl\Scripts\python.exe -m pip install -r requirements-opencl.txt
```

If the environment exists but reports a missing package, run just the second
command. You do not need to activate the environment when invoking its Python
using the full relative path.

List the OpenCL devices visible to Python:

```powershell
.\.venv-opencl\Scripts\python.exe -c "import pyopencl as cl; [(print(p.name, '|', d.name, '|', cl.device_type.to_string(d.type))) for p in cl.get_platforms() for d in p.get_devices()]"
```

Look for **Intel(R) UHD Graphics** with type **GPU**. Other entries may include
CPU OpenCL devices; finding an OpenCL platform alone does not prove that the GPU
is available.

## 3. Run your first GPU program

```powershell
.\.venv-opencl\Scripts\python.exe src\opencl_first_program.py
```

On this laptop it prints the GPU name, the first five results
`[2. 3. 4. 5. 6.]`, and a message that all 1,000,000 results match the CPU
reference. The program performs **vector addition**: each output element is the
sum of one element from each input array.

The complete program is in `src\opencl_first_program.py`:

```python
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
```

### What happens, step by step

1. **Find a GPU.** The device list is filtered for an available GPU with a
   compiler. It does not silently select an OpenCL CPU device.
2. **Create a context and queue.** The context connects the program to the
   device; the queue holds commands for the device to execute.
3. **Compile the kernel.** `cl.Program(...).build()` asks the driver to
   compile the OpenCL C source for that GPU.
4. **Create input and output buffers.** `COPY_HOST_PTR` initializes the two
   GPU-accessible buffers from the NumPy arrays. The result buffer has space
   for the output. `float` in the kernel corresponds here to NumPy `float32`.
5. **Launch work.** `(n,)` requests one million one-dimensional work-items.
   Each gets its own index from `get_global_id(0)` and writes one result.
   `None` lets the runtime choose a work-group size; it does not mean that
   every item runs at once.
6. **Copy and wait.** The in-order queue schedules the output copy after the
   kernel. `.wait()` ensures the result is ready before Python checks it.
7. **Check the answer.** NumPy computes a CPU reference, and the assertion
   checks *every* element. This particular example uses small integer-valued
   floats whose sums are exactly representable. For general floating-point
   calculations, use an appropriate tolerance rather than exact equality.

In the kernel, `__global` describes device-accessible buffer memory. The
`if (i < n)` guard protects against out-of-range accesses if the launch is
later rounded up; this example launches exactly `n` work-items.

### Try changing it

Change `out[i] = a[i] + b[i];` to `out[i] = a[i] * b[i];` in the file. Change
the CPU reference from `a + b` to `a * b` as well, then run it again. The first
five results should be `[0. 2. 4. 6. 8.]`. Change both lines back afterwards
if you want to restore the addition example.

## 4. Where the parallelism comes from

The host Python code prepares and submits work. The kernel describes the work
for one **work-item**. In the example, work-item 0 computes output 0,
work-item 1 computes output 1, and so on. The runtime groups work-items into
work-groups and schedules them on the GPU; only a limited number can execute
at a time.

This style works well when elements can be computed independently. When
work-items need to share intermediate results, the algorithm must handle
dependencies. In the FFT example, many pairs are independent *within* one
stage, but the next stage must wait for the preceding stage.

## 5. Explore the existing examples

Run these commands from `D:\x360` (or your clone's folder):

| What to learn | Command | What it shows |
|---|---|---|
| Watch work | `.\.venv-opencl\Scripts\python.exe src\opencl_task_manager_demo.py --n 1024 --seconds 20` | Separate CPU and GPU matrix multiplication phases. In Task Manager, select a GPU **Compute** graph if available. |
| See waveforms | `.\.venv-opencl\Scripts\python.exe src\signal_viewer.py` | CPU and GPU sine synthesis; run either or compare both. It needs the existing `out\cpu_signal.dll`. |
| See sharded FFT | `.\.venv-opencl\Scripts\python.exe src\fft_viewer.py` | Even and odd FFT shards, their combination, and reconstructed waves. The reconstruction uses a CPU inverse FFT even for a GPU FFT. |
| Compare larger FFTs | `.\.venv-opencl\Scripts\python.exe src\fft_benchmark.py` | Warmed-up sequential CPU, parallel-shard CPU, and GPU FFT timings for 32,768 samples. |
| Explore local memory | `.\.venv-opencl\Scripts\python.exe src\opencl_matmul_ladder.py --n 512` | Naive and tiled GPU kernels; unsupported tile sizes are skipped. |

The sine example compares GPU OpenCL `sin` with a multithreaded C CPU using
scalar `sinf`, not an optimized vector-math CPU implementation. Its speedup is
not a general GPU-versus-CPU ranking. See `README.md` for details and for
rebuilding the DLL.

## 6. Measure fairly

GPU work is not automatically faster. Small calculations can be dominated by
dispatch, data movement, and waiting; integrated GPU and CPU also share
resources. For a useful comparison:

- Use the **same input**, check outputs, and report precision and tolerances.
- Warm up both paths and report repeated timings, such as a median.
- State what is timed. The first program above checks correctness, not speed.
  The FFT benchmark includes GPU transfers and waiting but excludes OpenCL setup;
  the matmul ladder reports kernel-only device-event times and excludes transfers.
  Do not compare those numbers as though they measured the same thing.
- Reuse buffers and compiled kernels when measuring repeated work, but say so.
  Also consider end-to-end time if data must be copied for each real operation.
- Watch for CPU threading, different algorithms, numerical precision, and
  laptop power or thermal limits. A CPU and GPU running simultaneously can
  interfere with each other.

## 7. Troubleshooting

- **Python or an import is missing:** check the environment path in section 2;
  install `requirements-opencl.txt` into that environment if needed.
- **No OpenCL platform or no GPU:** run the device-list command in section 2.
  Check Device Manager and install or update the laptop manufacturer's or
  Intel's appropriate graphics driver. PyOpenCL alone does not provide the
  vendor GPU runtime. Restart if the driver installer requests it.
- **Kernel build fails:** read the compiler error shown by PyOpenCL. Check the
  kernel source and driver; OpenCL language features depend on device support.
- **No GPU activity in Task Manager:** choose a Compute engine if Windows
  offers one. A short kernel can finish before the graph visibly updates.
- **Results differ:** check array lengths, types, indexing, synchronization,
  and whether you used a suitable floating-point tolerance. Do not ignore a
  failed correctness check just because the GPU was fast.
- **A tiled kernel is skipped:** the requested work-group size or local memory
  may exceed the device or kernel limit. Use a smaller tile.

## Further reading

- [PyOpenCL documentation](https://documen.tician.de/pyopencl/)
- [Khronos OpenCL overview](https://www.khronos.org/opencl/)
- [Intel driver support](https://www.intel.com/content/www/us/en/support/detect.html)
