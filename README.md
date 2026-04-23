# 🔥 Forest Fire Simulation — OpenCL
**CMP3752 Parallel Programming — Assessment 1**
Jake Harper · 27503586

A probabilistic cellular automaton simulation of forest fire propagation, implemented in C++ using OpenCL. The same kernel runs unmodified on both CPU and GPU, enabling a direct performance comparison across architectures.

---

## Table of Contents
- [Overview](#overview)
- [Requirements](#requirements)
- [Building](#building)
- [Running](#running)
- [Output Files](#output-files)
- [Visualisation](#visualisation)
- [Performance Graphs](#performance-graphs)
- [Simulation Parameters](#simulation-parameters)
- [Project Structure](#project-structure)

---

## Overview

The forest is modelled as an N×N grid where each cell is one of three states:

| State | Value | Description |
|-------|-------|-------------|
| Empty | 0 | Bare ground — cannot ignite |
| Tree  | 1 | Unburnt vegetation |
| Burning | 2 | Actively burning — becomes empty next step |

Fire spreads via the **Moore Neighbourhood** (8 surrounding cells) with periodic (toroidal) boundary conditions. The simulation uses **double buffering** to prevent race conditions and a per-cell **Linear Congruential Generator (LCG)** for reproducible stochastic behaviour.

Performance is benchmarked across 5 grid sizes with 5 timed runs each (plus a warmup), reporting mean ± sample std dev for init time, spread kernel time, and total execution time.

---

## Requirements

- **C++ compiler** with C++17 support (g++ recommended)
- **OpenCL SDK** (headers + lib)
- **OpenCL-capable CPU and GPU drivers**
- **Python 3** with `matplotlib`, `opencv-python`, `numpy` (for graphs and video)

### Finding your OpenCL SDK (Windows)

Run in PowerShell to locate `cl.h`:
```powershell
Get-ChildItem -Path "C:\\" -Recurse -Filter "cl.h" -ErrorAction SilentlyContinue | Select-Object FullName
```

---

## Building

### Windows (g++)

```powershell
g++ -o fire_simulation fire_simulation.cpp -std=c++17 `
    -I"C:\Program Files\OpenCL-SDK-v2025.07.23-Win-x64\include" `
    -L"C:\Program Files\OpenCL-SDK-v2025.07.23-Win-x64\lib" `
    -lOpenCL
```

> If you have the OCL SDK Light instead:
> ```powershell
> g++ -o fire_simulation fire_simulation.cpp -std=c++17 `
>     -I"C:\Program Files (x86)\OCL_SDK_Light\include" `
>     -L"C:\Program Files (x86)\OCL_SDK_Light\lib\x86_64" `
>     -lOpenCL
> ```

### Linux (g++)

```bash
g++ -o fire_simulation fire_simulation.cpp -std=c++17 -lOpenCL
```

---

## Running

```powershell
.\fire_simulation.exe        # Windows
./fire_simulation            # Linux
```

The program will:
1. Detect your OpenCL CPU and GPU devices and print their specs
2. Run benchmarks across all 5 grid sizes (100, 400, 800, 1000, 1200) on CPU
3. Export visualisation frames for the CPU run (400×400, 1000 frames)
4. Repeat steps 2–3 on GPU
5. Save results to `cpu_results.csv` and `gpu_results.csv`

Example output:
```
Grid: 100x100  [1 warmup + 5 timed runs, tile=16x16]
    [Warmup discarded]
    Run 1/5  init=0.0256ms  spread=0.0195ms  total=0.0265s  [Q->S=0.12ms  S->St=0.08ms]
    ...
    >> Mean: init=0.0257ms (+/-0.0054)  spread=0.0196ms (+/-0.0006)  total=0.0264s (+/-0.0006)
    >> Pipeline overhead (init kernel mean):  Q->Submit=0.12ms  Submit->Start=0.08ms
```

---

## Output Files

| File | Description |
|------|-------------|
| `cpu_results.csv` | Benchmark results for CPU device |
| `gpu_results.csv` | Benchmark results for GPU device |
| `frames_cpu/` | PPM frames from CPU visualisation run (400×400) |
| `frames_gpu/` | PPM frames from GPU visualisation run (400×400) |

### CSV columns

```
GridSize, InitTimeMsMean, InitTimeMsStd,
AvgSpreadTimeMsMean, AvgSpreadTimeMsStd,
TotalTimeSecMean, TotalTimeSecStd,
InitQueuedToSubmitMsMean, InitSubmitToStartMsMean
```

The last two columns are the OpenCL pipeline overhead breakdown (driver scheduling + device dispatch latency), useful for analysing why the GPU underperforms at small grid sizes.

---

## Visualisation

Plays a side-by-side CPU vs GPU animation from the exported PPM frames.

```bash
pip install opencv-python numpy
python make_video.py
```

- Press **Q** or **Esc** to quit
- The grid size displayed in the footer is 400×400 (the visualisation run size)

---

## Performance Graphs

Generates a 4-panel performance comparison chart (init time, spread time, total time, speedup) saved as `performance_graphs.png`.

```bash
pip install matplotlib numpy
python performance_results.py
```

Requires both `cpu_results.csv` and `gpu_results.csv` to be present (run the simulation first).

---

## Simulation Parameters

All parameters are defined at the top of `fire_simulation.cpp`:

| Parameter | Value | Description |
|-----------|-------|-------------|
| `PROB_TREE` | 0.8 | Probability a cell initialises as a tree |
| `PROB_BURNING` | 0.01 | Probability an initial tree is burning |
| `PROB_IMMUNE` | 0.3 | Probability a tree resists ignition each step |
| `PROB_LIGHTNING` | 0.001 | Probability of a lightning strike per cell per step |
| `N_ITERATIONS` | 1000 | Simulation steps per benchmark run |
| `N_RUNS` | 5 | Timed benchmark repetitions (+ 1 warmup discarded) |
| `SEED_BASE` | 12345678 | Fixed base seed for deterministic, reproducible runs |

---

## Project Structure

```
.
├── fire_simulation.cpp   # Main simulation — OpenCL kernels + host code
├── make_video.py         # Side-by-side CPU vs GPU visualisation player
├── performance_results.py# Performance graph generator
├── README.md             # This file
├── frames_cpu/           # Generated: PPM frames from CPU run
├── frames_gpu/           # Generated: PPM frames from GPU run
├── cpu_results.csv       # Generated: CPU benchmark results
└── gpu_results.csv       # Generated: GPU benchmark results
```

---

## Key Implementation Details

- **Double buffering** — reads from buffer A, writes to buffer B each iteration; pointers swapped on host. Eliminates read-after-write race conditions.
- **Local memory tiling** — each work-group loads a `(TILE+2)×(TILE+2)` halo into `__local` memory before computing updates, reducing global memory traffic by ~4–6× for interior cells.
- **Deterministic seeding** — seeds derived from `SEED_BASE + cell_index`, so every run and both CPU/GPU visualisations start from an identical grid state.
- **Full pipeline profiling** — `QUEUED→SUBMIT→START→END` timestamps captured per kernel to separate driver scheduling overhead from true execution time.
- **Sample std dev** — Bessel's correction (N-1) applied to all reported standard deviations.
