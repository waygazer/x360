# Intel UHD GPU examples

Run commands from this folder. For a beginner-friendly introduction, see [GPU getting started](GPU_GETTING_STARTED.md).

## Intel and other OpenCL GPUs

`src/opencl_matmul_ladder.py` compares a naive float32 GPU matmul with 8x8,
16x16, and 32x32 shared-local-memory tiles on identical square matrices. Tile
sizes unsupported by the device are reported and skipped. It checks every
result against NumPy CPU matmul, and reports OpenCL kernel-event timings,
excluding compilation, allocation, and transfers. Speedups are relative to the
naive GPU kernel. It selects the first available OpenCL GPU with a compiler;
it does not silently fall back to a CPU.

On Windows PowerShell, with Python and a working vendor OpenCL driver:

```powershell
python -m venv .venv-opencl
.\.venv-opencl\Scripts\python.exe -m pip install -r requirements-opencl.txt
.\.venv-opencl\Scripts\python.exe src\opencl_matmul_ladder.py --n 512 --csv my-opencl-ladder.csv
```

Options `--warmup` and `--reps` control samples. OpenCL results are separate
from the Java CPU and CUDA ladders; their inputs and timing boundaries differ.

To observe CPU and GPU activity separately in Windows Task Manager, open
**Performance**, then run:

```powershell
.\.venv-opencl\Scripts\python.exe src\opencl_task_manager_demo.py --n 1024 --seconds 20
```

Press Enter to start each phase. The CPU phase repeatedly runs NumPy matmul;
the GPU phase repeatedly runs an OpenCL kernel on the same inputs, with the CPU
submitting work and waiting. Select a GPU **Compute** engine graph if available:
the default 3D graph may not show OpenCL activity. The phases last at least
`--seconds` each, potentially longer for a single slow matmul. Output validation
occurs after both phases. CPU wall time and GPU device-event time use different
measurement boundaries and must not be interpreted as a controlled speedup.
Use `--no-pause` for unattended execution.

For an optimized CPU/GPU comparison, `opencl_blas_compare.py` uses NumPy and
CLBlast SGEMM on identical float32 inputs. On Windows, download the official
[CLBlast 1.5.3 Windows x64 release](https://github.com/CNugteren/CLBlast/releases/tag/1.5.3)
and extract its contents into `.venv-opencl\CLBlast-1.5.3-Windows-x64`.
Version 1.7.0 crashes when compiling on the tested Intel graphics driver. Then run:

```powershell
.\.venv-opencl\Scripts\python.exe src\opencl_blas_compare.py --csv my-opencl-blas-compare.csv
```

The reported speedup compares median CPU wall time to median GPU end-to-end
wall time including input and output copies and synchronization. A separate GPU
resident wall time excludes copies; all timings exclude initialization and buffer
allocation. Output is checked against NumPy. The first run may compile CLBlast
kernels during warmup; no speedup is guaranteed. Use `--clblast` to select
another compatible library path.

For a different workload, `opencl_signal_compare.py` synthesizes a sum of sine
waves independently for each sample. It compares a C/OpenMP CPU implementation
using scalar `sinf` with OpenCL `sin` on the same float32 input, checks the
results, and includes host-to-GPU and GPU-to-host copies in GPU wall time.
Both reuse allocations and exclude setup and compilation. The CPU implementation
is compiled and multithreaded but does not use a vector math library, and this
specific sum could be optimized algebraically; the result is not a general
CPU/GPU ranking.

On this laptop the compiled `out\cpu_signal.dll` can be used directly:

```powershell
.\.venv-opencl\Scripts\python.exe src\opencl_signal_compare.py --csv my-signal-compare.csv
```

To display the actual computed CPU and GPU waveforms side by side:

```powershell
.\.venv-opencl\Scripts\python.exe src\signal_viewer.py
```

Click **Compute on CPU** and **Compute on GPU**. Both plots use the same evenly
spaced inputs and axes; they appear after computation, not during it. The window
checks the complete arrays for agreement. Its single-run timings are illustrative;
use the benchmark above for repeated median timings.
**Run both simultaneously** starts the two computations in separate threads
after a barrier, using separate outputs. The displayed call overlap includes
GPU transfers and waiting, so it is not proof of overlapping GPU kernel execution.
CPU and integrated GPU share system resources and may affect each other's speed.
**Compare both for 10 seconds** warms up both devices, then starts a shared
10-second window and displays live completed-batch and sample counts. Each
batch repeats the same 262,144 inputs; counts are total calculations, not unique
samples. Only batches completed inside the window count. GPU counts include
input/output transfers, and the final waveforms show the last counted outputs.
Each device panel shows its individual or simultaneous single-run time, or the
latest and average completed-batch time during the timed comparison. These are
wall times; the GPU time includes transfers and synchronization. The 10-second
throughput counts also include gaps between batches, so their ratio can differ
from the ratio of average batch times.
Each device performs the same batch, but the CPU uses scalar `sinf` and the GPU
uses OpenCL `sin`; this is not a general CPU/GPU ranking.

To rebuild with Visual Studio C++ tools from an x64 Native Tools command prompt:

```text
cl /nologo /O2 /openmp /fp:precise /LD /Foout\cpu_signal.obj src\cpu_signal.c /link /OUT:out\cpu_signal.dll /IMPLIB:out\cpu_signal.lib
```

### Visualizing a sharded FFT

```powershell
.\.venv-opencl\Scripts\python.exe src\fft_viewer.py
```

Click **Compute on CPU** and **Compute on GPU**. The window shows the same
signal and the even-shard FFT, odd-shard FFT and recombined full FFT for each
device. The GPU uses an OpenCL radix-2 FFT and phase-aware combination; the CPU
uses NumPy FFTs and the same decomposition. Each result, including both shards,
is checked against unsharded or shard NumPy references. The plotted bars show
magnitudes for bins 0–127, not phases; the complex results must be combined with
phase factors, not by adding bar heights. One-run wall times are illustrative,
not an optimized CPU/GPU benchmark; GPU timing includes input and output copies
and excludes initialization.

After computing an FFT, click **Show reconstruction** in that device's panel.
The new window isolates bins 13, 37 and 83 together with their negative-frequency
partners, then uses NumPy inverse FFTs on the CPU to show each wave and their sum
below the original input. It starts with the same first 256 samples and
vertical scale as the input plot. Move the slider between the plots to compare any 256-sample
section; the window reports the maximum difference in that section. For a GPU
FFT, reconstruction still runs on the CPU.

For a warmed-up comparison of sequential CPU, parallel CPU shards and GPU on a
32,768-sample signal, run:

```powershell
.\.venv-opencl\Scripts\python.exe src\fft_benchmark.py
```

The CPU reuses a two-thread pool; the GPU reuses its OpenCL setup and includes
transfers in its timings. Reference checks are performed outside the timings.


The existing benchmark results are `opencl-ladder.csv`, `opencl-blas-compare.csv`, and `signal-compare.csv`. They record measurements from this laptop, not guaranteed performance.

Run the Python tests from this folder with:

```powershell
.\.venv-opencl\Scripts\python.exe -m unittest discover -s src\test\python
```

## Random variate simulation workbench

The random-variate workbench has separate Univariate and Multivariate
launchers, each retaining the same controls, formulas, plots, and Monte Carlo
views. `src\random_variate_lab.py` remains the combined launcher for both tabs.
The Univariate app compares theoretical PDF/PMF and CDF
curves with generated samples and supports inverse transformation, mixture
composition, acceptance-rejection, Box-Muller, and Marsaglia-Tsang methods. The
distribution group selector filters the list to continuous or discrete models,
or shows all models.

The first survey-expansion stage adds inverse Gaussian, von Mises, exponential
power, stable, Pearson Type III, Cauchy, Kolmogorov–Smirnov statistic, Burr XII,
Pareto, Gumbel, generalized gamma, and exact Ansari–Bradley statistic models.
The univariate app also includes the Dipole and Pearson Types I, II, IV, V, and
VI; Pearson Type III is already included, while Normal and Student's t cover
Pearson Types 0 and VII. Pearson Type IV uses a specialized rejection sampler
with inverse-transform sampling also available; Dipole uses direct uniform-disk
sampling, with inverse transform available as well.

The Multivariate tab supports dimensions/category counts from 2 through 6 for
the multivariate normal and Student t; central and noncentral Wishart; random
correlation matrices; sample covariance matrices; Dirichlet; Gaussian-copula
uniform, gamma, and beta marginals; multinomial; multivariate hypergeometric;
and the Dirichlet-multinomial compound distribution. Added survey models also
include Kibble and common-shock multivariate gamma constructions, multivariate
beta type II, stationary multivariate AR(1) time series, homogeneous Poisson
point processes in hypercubes, uniform order statistics, uniform points in
balls and on spheres, and uniform random permutations. Dirichlet provides the
multivariate beta type-I simplex model. The Gaussian-copula correlation matrix
applies to the latent normal variables; resulting gamma or beta Pearson
correlations are induced and are not directly specified. General bivariate
discrete joint PMFs accept rectangular matrices with 2–6 categories per
variable, and fixed-margin R×C contingency tables accept 2–6 row and column
margins independently. Enter vectors as comma-separated values and matrices as 
semicolon-separated rows of comma-separated values. Sample views use 
first-two-component scatterplots, matrix heatmaps, time-series traces, 
point-process maps, or simplex and category-proportion plots as appropriate. 
Model lists are alphabetical within each tab and group.

The Multivariate group selector separates continuous-valued vector/matrix and
composition models, count-valued models, and processes/order/geometry models,
while retaining an all-families view. For the Poisson point process, sample
size is the number of independent regions simulated; the app plots pooled event
locations and event-count convergence to their expected value.

Survey coverage is not exhaustive: the apps implement selected models, not
every algorithm or variant in the survey. Specialized tail-generation methods
are not included, and process/time-series/order-statistics support is
representative rather than complete (homogeneous Poisson processes, AR(1), and
uniform order statistics).

The right-side Monte Carlo tab plots the running sample mean against the
theoretical mean for the selected distribution; it notes when that theoretical
mean is undefined or non-finite.

Install the app's dependencies into the existing virtual environment, then run:

```powershell
.\.venv-opencl\Scripts\python.exe -m pip install -r requirements-random-variate.txt
.\.venv-opencl\Scripts\python.exe src\random_variate_lab.py
.\.venv-opencl\Scripts\python.exe src\random_variate_univariate.py
.\.venv-opencl\Scripts\python.exe src\random_variate_multivariate.py
```

The app's focused tests run with:

```powershell
.\.venv-opencl\Scripts\python.exe -m unittest src.test.python.test_random_variate_lab -v
```
