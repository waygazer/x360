"""Visualize even/odd FFT shards computed by the CPU and OpenCL GPU."""

import tkinter as tk
from concurrent.futures import ThreadPoolExecutor
from tkinter import ttk

import numpy as np

from sharded_fft import GPUFFT, check_result, cpu_fft


N = 4096
BINS = 128
COMPONENT_BINS = (13, 37, 83)
VIEW_SAMPLES = 256
SIGNAL_SCALE = 1.6


def example_signal():
    x = np.arange(N, dtype=np.float64)
    return (0.85 * np.sin(2 * np.pi * 13 * x / N)
            + 0.45 * np.sin(2 * np.pi * 37 * x / N)
            + 0.25 * np.cos(2 * np.pi * 83 * x / N)).astype(np.float32)


def reconstruct_components(spectrum, bins=COMPONENT_BINS):
    n = len(spectrum)
    if spectrum.ndim != 1 or any(k <= 0 or k >= n // 2 for k in bins):
        raise ValueError("component bins must be positive frequencies below Nyquist")
    components = {}
    for k in bins:
        isolated = np.zeros_like(spectrum)
        isolated[k] = spectrum[k]
        isolated[-k] = spectrum[-k]
        components[k] = np.fft.ifft(isolated).real
    return components, sum(components.values())


def draw_signal(canvas, start, series):
    canvas.delete("all")
    width, height = canvas.winfo_width(), canvas.winfo_height()
    if width < 100 or height < 30:
        return
    left, right, top, bottom = 38, width - 18, 8, height - 19
    mid = (top + bottom) / 2
    canvas.create_line(left, mid, right, mid, fill="#dddddd")
    for offset in (0, 64, 128, 192, VIEW_SAMPLES - 1):
        x = left + offset * (right - left) / (VIEW_SAMPLES - 1)
        canvas.create_text(x, bottom + 9, text=str(start + offset), fill="#555555")
    for values, color, line_width, tag in series:
        coords = []
        for offset, value in enumerate(values[start:start + VIEW_SAMPLES]):
            x = left + offset * (right - left) / (VIEW_SAMPLES - 1)
            y = mid - float(value) * (bottom - top) / (2 * SIGNAL_SCALE)
            coords.extend((x, y))
        canvas.create_line(*coords, fill=color, width=line_width, tags=(tag,))


class ReconstructionWindow:
    def __init__(self, parent, device, spectrum, original):
        self.window = tk.Toplevel(parent)
        self.window.title(f"FFT reconstruction from {device} result")
        self.window.geometry("1100x780")
        self.original = original
        self.components, self.reconstructed = reconstruct_components(spectrum)
        self.canvases = {}
        self.start = 0
        self.range_info = tk.StringVar()

        frame = ttk.Frame(self.window, padding=10)
        frame.pack(fill="both", expand=True)
        ttk.Label(frame, text=f"Reconstruction from {device} FFT", font=("Segoe UI", 16, "bold")).pack(anchor="w")
        error = float(np.max(np.abs(self.reconstructed - self.original)))
        ttk.Label(frame, text=f"Inverse FFT of each bin and its negative-frequency partner; "
                  f"maximum difference from original: {error:.6g}").pack(anchor="w")
        ttk.Label(frame, text="Reconstruction uses NumPy on the CPU, even when the source FFT was computed on the GPU.").pack(anchor="w", pady=(0, 5))

        ttk.Label(frame, textvariable=self.range_info).pack(anchor="w")

        comparison = ttk.Frame(frame)
        comparison.pack(fill="both", expand=True, pady=(0, 5))
        comparison.columnconfigure(0, weight=1)
        comparison.rowconfigure(1, weight=1, uniform="comparison")
        comparison.rowconfigure(4, weight=1, uniform="comparison")
        ttk.Label(comparison, text="Original signal").grid(row=0, column=0, sticky="w")
        ttk.Label(comparison, text="Sum of all three components").grid(row=3, column=0, sticky="w")
        self.slider = tk.Scale(comparison, from_=0, to=N - VIEW_SAMPLES,
                               orient="horizontal", resolution=1, showvalue=False,
                               command=self.set_start)
        self.slider.grid(row=2, column=0, sticky="ew")
        for row, key in ((1, "original"), (4, "sum")):
            canvas = tk.Canvas(comparison, background="white", height=110, highlightthickness=1,
                               highlightbackground="#a0a0a0")
            canvas.grid(row=row, column=0, sticky="nsew")
            self.canvases[key] = canvas
            canvas.bind("<Configure>", lambda event, item=key: self.draw(item))

        for key in COMPONENT_BINS:
            ttk.Label(frame, text=f"Bin {key}: {key} cycles across the signal").pack(anchor="w")
            canvas = tk.Canvas(frame, background="white", height=110, highlightthickness=1,
                               highlightbackground="#a0a0a0")
            canvas.pack(fill="both", expand=True, pady=(0, 5))
            self.canvases[key] = canvas
            canvas.bind("<Configure>", lambda event, item=key: self.draw(item))

        ttk.Label(frame, text="All plots show the same 256 samples and use the same vertical scale "
                  "as the main window (−1.6 to +1.6).").pack(anchor="w")
        self.set_start(0)

    def set_start(self, value):
        self.start = int(float(value))
        end = self.start + VIEW_SAMPLES
        error = float(np.max(np.abs(self.reconstructed[self.start:end] - self.original[self.start:end])))
        self.range_info.set(f"Samples {self.start}–{end - 1}; maximum difference in view: {error:.6g}")
        for key in self.canvases:
            self.draw(key)

    def draw(self, key):
        if key == "original":
            series = ((self.original, "#57606a", 2, "original"),)
        elif key == "sum":
            series = ((self.reconstructed, "#0969da", 2, "reconstructed"),)
        else:
            series = ((self.components[key], "#bf3989" if key == 83 else "#0969da", 2, "component"),)
        draw_signal(self.canvases[key], self.start, series)


class FFTViewer:
    def __init__(self, root):
        self.root = root
        root.title("Sharded FFT: CPU and GPU")
        root.geometry("1160x850")
        self.signal = example_signal()
        self.gpu = None
        self.results = {}
        self.future = None
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.status = tk.StringVar(value="Select CPU or GPU to compute the FFT.")
        self.details = {key: tk.StringVar(value="Not computed") for key in ("CPU", "GPU")}
        self.plots = {}
        self.reconstruction_buttons = {}

        frame = ttk.Frame(root, padding=10)
        frame.pack(fill="both", expand=True)
        ttk.Label(frame, text="Even + odd shards → full FFT",
                  font=("Segoe UI", 16, "bold")).pack(anchor="w")
        ttk.Label(frame, text="4,096 samples; input contains frequency bins 13, 37 and 83. "
                  "Both devices use the same signal.").pack(anchor="w")
        buttons = ttk.Frame(frame)
        buttons.pack(fill="x", pady=6)
        self.cpu_button = ttk.Button(buttons, text="Compute on CPU", command=lambda: self.start("CPU"))
        self.gpu_button = ttk.Button(buttons, text="Compute on GPU", command=lambda: self.start("GPU"))
        self.cpu_button.pack(side="left", padx=(0, 8))
        self.gpu_button.pack(side="left")
        ttk.Label(frame, textvariable=self.status, wraplength=1100).pack(anchor="w")
        ttk.Label(frame, text="Input signal (samples 0–255; vertical scale −1.6 to +1.6)").pack(anchor="w", pady=(5, 0))
        self.input_canvas = tk.Canvas(frame, height=85, background="white", highlightthickness=1,
                                      highlightbackground="#a0a0a0")
        self.input_canvas.pack(fill="x")
        self.input_canvas.bind("<Configure>", lambda event: self.draw_input())

        charts = ttk.Frame(frame)
        charts.pack(fill="both", expand=True, pady=(8, 0))
        for column, device in enumerate(("CPU", "GPU")):
            charts.columnconfigure(column, weight=1, uniform="columns")
            panel = ttk.Frame(charts, padding=4)
            panel.grid(row=0, column=column, sticky="nsew")
            ttk.Label(panel, text=device, font=("Segoe UI", 12, "bold")).pack(anchor="w")
            ttk.Label(panel, textvariable=self.details[device]).pack(anchor="w")
            button = ttk.Button(panel, text="Show reconstruction",
                                command=lambda d=device: self.show_reconstruction(d))
            button.state(["disabled"])
            button.pack(anchor="w", pady=(2, 2))
            self.reconstruction_buttons[device] = button
            for kind, title in (("even", "1. Even-indexed shard FFT"),
                                ("odd", "2. Odd-indexed shard FFT"),
                                ("combined", "3. Combined full FFT")):
                ttk.Label(panel, text=title).pack(anchor="w")
                canvas = tk.Canvas(panel, background="white", height=100, highlightthickness=1,
                                   highlightbackground="#a0a0a0")
                canvas.pack(fill="both", expand=True, pady=(0, 4))
                self.plots[(device, kind)] = canvas
                canvas.bind("<Configure>", lambda event, d=device, k=kind: self.draw_spectrum(d, k))
        charts.rowconfigure(0, weight=1)
        ttk.Label(frame, text="Charts show magnitudes, not phases: combine the complex FFTs with phase "
                  "factors, not by adding bar heights. One-run wall times are illustrative; GPU includes transfers.",
                  wraplength=1100).pack(anchor="w", pady=(6, 0))
        root.protocol("WM_DELETE_WINDOW", self.close)

    def start(self, device):
        if self.future is not None:
            return
        self.cpu_button.state(["disabled"])
        self.gpu_button.state(["disabled"])
        self.status.set(f"Computing {device} shard FFTs and recombining...")
        self.future = self.executor.submit(self.compute, device)
        self.root.after(50, lambda: self.poll(device))

    def compute(self, device):
        if device == "CPU":
            result = cpu_fft(self.signal)
        else:
            if self.gpu is None:
                self.gpu = GPUFFT(N)
            result = self.gpu.run(self.signal)
        return result, check_result(self.signal, result)

    def poll(self, device):
        if not self.future.done():
            self.root.after(50, lambda: self.poll(device))
            return
        try:
            result, difference = self.future.result()
            self.results[device] = result
            self.reconstruction_buttons[device].state(["!disabled"])
            self.details[device].set(f"{result.label}: {result.elapsed_ms:.2f} ms")
            for kind in ("even", "odd", "combined"):
                self.draw_spectrum(device, kind)
            self.status.set(f"{device}: both shard FFTs and the combined FFT match NumPy references "
                            f"(max complex error {difference:.6g}).")
        except Exception as error:
            self.status.set(f"{device} FFT failed: {error}")
        finally:
            self.future = None
            self.cpu_button.state(["!disabled"])
            self.gpu_button.state(["!disabled"])

    def show_reconstruction(self, device):
        if device in self.results:
            ReconstructionWindow(self.root, device, self.results[device].combined, self.signal)

    def draw_input(self):
        draw_signal(self.input_canvas, 0, ((self.signal, "#57606a", 1, "original"),))

    def draw_spectrum(self, device, kind):
        canvas = self.plots[(device, kind)]
        canvas.delete("all")
        width, height = canvas.winfo_width(), canvas.winfo_height()
        if width < 100 or height < 50:
            return
        left, right, top, bottom = 35, width - 12, 8, height - 23
        canvas.create_line(left, top, left, bottom, right, bottom, fill="#666666")
        for bin_number in (0, 32, 64, 96, 127):
            x = left + bin_number * (right - left) / (BINS - 1)
            canvas.create_text(x, bottom + 10, text=str(bin_number), fill="#555555")
        if device not in self.results:
            canvas.create_text((left + right) / 2, (top + bottom) / 2,
                               text="Not computed", fill="#777777")
            return
        values = getattr(self.results[device], kind)
        magnitudes = 2 * np.abs(values[:BINS]) / len(values)
        magnitudes[0] /= 2
        for index, magnitude in enumerate(magnitudes):
            x = left + index * (right - left) / (BINS - 1)
            y = bottom - min(float(magnitude), 1.0) * (bottom - top)
            canvas.create_line(x, bottom, x, y, fill="#0969da" if device == "CPU" else "#bf3989", width=2)
        canvas.create_text(left - 4, top, text="1", anchor="e", fill="#555555")
        canvas.create_text(left - 4, bottom, text="0", anchor="e", fill="#555555")

    def close(self):
        self.executor.shutdown(wait=False, cancel_futures=True)
        self.root.destroy()


def main():
    root = tk.Tk()
    FFTViewer(root)
    root.mainloop()


if __name__ == "__main__":
    main()
