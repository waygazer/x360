"""Plot real CPU and OpenCL GPU sine-synthesis outputs side by side."""

import queue
import threading
import time
import tkinter as tk
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tkinter import ttk

import numpy as np

from opencl_signal_compare import SignalCPU, SignalGPU


COUNT = 262144
TERMS = 128


class SignalViewer:
    def __init__(self, root, duration_seconds=10.0):
        self.root = root
        self.root.title("CPU and GPU sine synthesis")
        self.root.geometry("1100x590")
        self.inputs = np.linspace(-5, 5, COUNT, dtype=np.float32)
        self.results = {}
        self.cpu = None
        self.gpu = None
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.future = None
        self.last_overlap_ms = None
        self.duration_seconds = duration_seconds
        self.cancel = threading.Event()
        self.progress = queue.SimpleQueue()
        self.batch_counts = {"CPU": 0, "GPU": 0}
        self.batch_time_ms = {"CPU": 0.0, "GPU": 0.0}
        self.last_batch_ms = {"CPU": 0.0, "GPU": 0.0}
        self.progress_text = {name: tk.StringVar(value="") for name in ("CPU", "GPU")}
        self.time_text = {name: tk.StringVar(value="Time: not measured") for name in ("CPU", "GPU")}
        self.bars = {}
        self.status = tk.StringVar(value="Choose a device to compute its waveform.")
        self.details = {name: tk.StringVar(value="Not computed yet") for name in ("CPU", "GPU")}
        self.canvases = {}

        frame = ttk.Frame(root, padding=12)
        frame.pack(fill="both", expand=True)
        ttk.Label(frame, text="Sine synthesis: CPU and GPU", font=("Segoe UI", 16, "bold")).pack(anchor="w")
        ttk.Label(frame, text=f"Same {COUNT:,} inputs from -5 to 5; {TERMS} sine terms per input.").pack(anchor="w", pady=(2, 8))
        buttons = ttk.Frame(frame)
        buttons.pack(fill="x")
        self.cpu_button = ttk.Button(buttons, text="Compute on CPU", command=lambda: self.start("CPU"))
        self.gpu_button = ttk.Button(buttons, text="Compute on GPU", command=lambda: self.start("GPU"))
        self.both_button = ttk.Button(buttons, text="Run both simultaneously", command=lambda: self.start("Both"))
        self.race_button = ttk.Button(buttons, text="Compare both for 10 seconds", command=lambda: self.start("Timed"))
        self.cpu_button.pack(side="left", padx=(0, 8))
        self.gpu_button.pack(side="left", padx=(0, 8))
        self.both_button.pack(side="left", padx=(0, 8))
        self.race_button.pack(side="left")
        ttk.Label(frame, textvariable=self.status, wraplength=1000).pack(anchor="w", pady=8)

        charts = ttk.Frame(frame)
        charts.pack(fill="both", expand=True)
        for column, name in enumerate(("CPU", "GPU")):
            charts.columnconfigure(column, weight=1, uniform="charts")
            panel = ttk.Frame(charts, padding=5)
            panel.grid(row=0, column=column, sticky="nsew")
            ttk.Label(panel, text=name, font=("Segoe UI", 12, "bold")).pack(anchor="w")
            ttk.Label(panel, textvariable=self.details[name]).pack(anchor="w")
            ttk.Label(panel, textvariable=self.time_text[name], font=("Segoe UI", 10, "bold")).pack(anchor="w")
            ttk.Label(panel, textvariable=self.progress_text[name]).pack(anchor="w")
            self.bars[name] = ttk.Progressbar(panel, mode="determinate", maximum=1)
            self.bars[name].pack(fill="x", pady=(2, 0))
            canvas = tk.Canvas(panel, background="white", highlightthickness=1, highlightbackground="#a0a0a0")
            canvas.pack(fill="both", expand=True, pady=(5, 0))
            canvas.bind("<Configure>", lambda event, key=name: self.draw(key))
            self.canvases[name] = canvas
        charts.rowconfigure(0, weight=1)
        ttk.Label(frame, text="Plots show sampled points from the computed outputs; same axes on both charts. "
                  "Single-run times are illustrative, not benchmark results.", wraplength=1050).pack(anchor="w", pady=(8, 0))
        root.protocol("WM_DELETE_WINDOW", self.close)

    def start(self, name):
        if self.future is not None:
            return
        self.cpu_button.state(["disabled"])
        self.gpu_button.state(["disabled"])
        self.both_button.state(["disabled"])
        self.race_button.state(["disabled"])
        if name == "Timed":
            self.batch_counts = {"CPU": 0, "GPU": 0}
            self.batch_time_ms = {"CPU": 0.0, "GPU": 0.0}
            self.last_batch_ms = {"CPU": 0.0, "GPU": 0.0}
            self.update_progress()
            self.status.set("Preparing and warming up both devices before the timed run...")
        else:
            for device in (("CPU", "GPU") if name == "Both" else (name,)):
                self.time_text[device].set("Time: computing...")
            self.status.set(f"Computing on {name}; the plot will appear when calculation finishes.")
        self.future = self.executor.submit(self.compute, name)
        self.root.after(50, lambda: self.poll(name))

    def compute(self, name):
        names = ("CPU", "GPU") if name in ("Both", "Timed") else (name,)
        if "CPU" in names and self.cpu is None:
            self.cpu = SignalCPU(Path(__file__).resolve().parent.parent / "out" / "cpu_signal.dll")
        if "GPU" in names and self.gpu is None:
            self.gpu = SignalGPU(COUNT, TERMS)
        if name == "Timed":
            return self.compute_timed()
        if name == "Both":
            barrier = threading.Barrier(2)
            with ThreadPoolExecutor(max_workers=2) as workers:
                cpu = workers.submit(self.compute_one, "CPU", barrier)
                gpu = workers.submit(self.compute_one, "GPU", barrier)
                computed = {"CPU": cpu.result(), "GPU": gpu.result()}
            overlap = max(0.0, min(cpu.result()[3], gpu.result()[3])
                          - max(cpu.result()[2], gpu.result()[2])) * 1000
        else:
            computed = {name: self.compute_one(name)}
            overlap = None
        return computed, overlap

    def compute_timed(self):
        self.compute_one("CPU")
        self.compute_one("GPU")
        start_time = [0.0]
        barrier = threading.Barrier(2, action=lambda: start_time.__setitem__(0, time.perf_counter()))
        with ThreadPoolExecutor(max_workers=2) as workers:
            cpu = workers.submit(self.repeat_for_duration, "CPU", barrier, start_time)
            gpu = workers.submit(self.repeat_for_duration, "GPU", barrier, start_time)
            cpu_result, cpu_count = cpu.result()
            gpu_result, gpu_count = gpu.result()
        if cpu_count == 0 or gpu_count == 0:
            raise RuntimeError("Both devices must complete at least one batch within the time window")
        return {"CPU": cpu_result, "GPU": gpu_result}, {"CPU": cpu_count, "GPU": gpu_count}

    def repeat_for_duration(self, name, barrier, start_time):
        barrier.wait(timeout=10)
        deadline = start_time[0] + self.duration_seconds
        count = 0
        total_ms = 0.0
        last = None
        while not self.cancel.is_set() and time.perf_counter() < deadline:
            result = self.compute_one(name)
            if result[3] <= deadline:
                count += 1
                last = result
                last_ms = (result[3] - result[2]) * 1000
                total_ms += last_ms
                self.progress.put((name, count, total_ms, last_ms))
        return last, count

    def compute_one(self, name, barrier=None):
        output = np.empty_like(self.inputs)
        if barrier is not None:
            barrier.wait(timeout=10)
        start = time.perf_counter()
        if name == "CPU":
            self.cpu.run(self.inputs, output, TERMS)
            end = time.perf_counter()
            detail = f"{self.cpu.threads} OpenMP threads"
        else:
            self.gpu.run(self.inputs, output)
            end = time.perf_counter()
            detail = f"{self.gpu.device.name.strip()}; times include transfers"
        if not np.all(np.isfinite(output)):
            raise RuntimeError(f"{name} produced non-finite output")
        return output, detail, start, end

    def poll(self, name):
        while True:
            try:
                device, count, total_ms, last_ms = self.progress.get_nowait()
            except queue.Empty:
                break
            self.batch_counts[device] = count
            self.batch_time_ms[device] = total_ms
            self.last_batch_ms[device] = last_ms
            self.update_progress()
        if not self.future.done():
            if name == "Timed" and any(self.batch_counts.values()):
                self.status.set("Timed comparison running: counts show batches completed within the shared window.")
            self.root.after(50, lambda: self.poll(name))
            return
        try:
            computed, comparison = self.future.result()
            overlap = comparison if name == "Both" else None
            if name == "Timed":
                self.batch_counts = comparison
                self.update_progress()
            self.last_overlap_ms = overlap
            for device, (output, detail, start, end) in computed.items():
                self.results[device] = output
                self.details[device].set(detail)
                if name != "Timed":
                    mode = "simultaneous" if name == "Both" else "individual"
                    self.time_text[device].set(f"Time ({mode}): {(end - start) * 1000:.2f} ms")
                self.draw(device)
            if len(self.results) == 2:
                cpu, gpu = self.results["CPU"], self.results["GPU"]
                diff = float(np.max(np.abs(cpu - gpu)))
                if np.allclose(cpu, gpu, rtol=1e-4, atol=1e-3):
                    message = f"Outputs match within tolerance. Maximum absolute difference: {diff:.6g}"
                else:
                    message = f"WARNING: CPU and GPU outputs do not match. Maximum absolute difference: {diff:.6g}"
                if overlap is not None:
                    message += f" CPU/GPU call overlap: {overlap:.1f} ms (includes GPU transfers and waiting)."
                if name == "Timed":
                    ratio = comparison["GPU"] / comparison["CPU"]
                    message += f" Completed in {self.duration_seconds:g} s: GPU/CPU = {ratio:.2f}x."
                self.status.set(message)
            else:
                self.status.set(f"{name} waveform computed. Run the other device to compare.")
        except Exception as error:
            self.status.set(f"{name} computation failed: {error}")
        finally:
            self.future = None
            self.cpu_button.state(["!disabled"])
            self.gpu_button.state(["!disabled"])
            self.both_button.state(["!disabled"])
            self.race_button.state(["!disabled"])

    def update_progress(self):
        maximum = max(1, *self.batch_counts.values())
        for name, count in self.batch_counts.items():
            self.progress_text[name].set(f"Timed run: {count:,} batches | {count * COUNT:,} samples")
            self.bars[name].configure(maximum=maximum, value=count)
            if count:
                self.time_text[name].set(
                    f"Time per batch: {self.last_batch_ms[name]:.2f} ms last | "
                    f"{self.batch_time_ms[name] / count:.2f} ms average"
                )
            else:
                self.time_text[name].set("Time per batch: waiting...")

    def draw(self, name):
        canvas = self.canvases[name]
        canvas.delete("all")
        width, height = canvas.winfo_width(), canvas.winfo_height()
        if width < 100 or height < 100:
            return
        left, right, top, bottom = 52, width - 18, 18, height - 38
        canvas.create_line(left, top, left, bottom, right, bottom, fill="#666666")
        for value in (-TERMS, 0, TERMS):
            y = top + (TERMS - value) * (bottom - top) / (2 * TERMS)
            canvas.create_line(left, y, right, y, fill="#dddddd")
            canvas.create_text(left - 7, y, text=str(value), anchor="e", fill="#444444")
        for value in (-5, 0, 5):
            x = left + (value + 5) * (right - left) / 10
            canvas.create_text(x, bottom + 12, text=str(value), fill="#444444")
        canvas.create_text((left + right) / 2, height - 8, text="input x", fill="#444444")
        if name not in self.results:
            canvas.create_text((left + right) / 2, (top + bottom) / 2,
                               text="Click Compute to display", fill="#777777")
            return
        values = self.results[name]
        indices = np.linspace(0, len(values) - 1, min(1600, len(values)), dtype=np.intp)
        coords = []
        for index in indices:
            x = left + index * (right - left) / (len(values) - 1)
            y = top + (TERMS - float(values[index])) * (bottom - top) / (2 * TERMS)
            coords.extend((x, y))
        canvas.create_line(*coords, fill="#0969da" if name == "CPU" else "#bf3989", width=2)

    def close(self):
        self.cancel.set()
        self.executor.shutdown(wait=False, cancel_futures=True)
        self.root.destroy()


def main():
    root = tk.Tk()
    SignalViewer(root)
    root.mainloop()


if __name__ == "__main__":
    main()
