import matplotlib.pyplot as plt
import csv
import os
import numpy as np

def load_results(filename):
    """Load averaged CSV results. Returns means and std devs for all metrics."""
    grid_sizes       = []
    init_mean        = []
    init_std         = []
    spread_mean      = []
    spread_std       = []
    total_mean       = []
    total_std        = []

    if not os.path.exists(filename):
        print(f"Warning: {filename} not found.")
        return [], [], [], [], [], [], []

    with open(filename, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            grid_sizes.append(int(row['GridSize']))
            init_mean.append(float(row['InitTimeMsMean']))
            init_std.append(float(row['InitTimeMsStd']))
            spread_mean.append(float(row['AvgSpreadTimeMsMean']))
            spread_std.append(float(row['AvgSpreadTimeMsStd']))
            total_mean.append(float(row['TotalTimeSecMean']))
            total_std.append(float(row['TotalTimeSecStd']))

    return grid_sizes, init_mean, init_std, spread_mean, spread_std, total_mean, total_std


# --------------------------------------------------------------------------- 
# Load data
# --------------------------------------------------------------------------- 
print("Loading data from CSVs...")
cpu_sizes, cpu_init_m, cpu_init_s, cpu_spr_m, cpu_spr_s, cpu_tot_m, cpu_tot_s = load_results('cpu_results.csv')
gpu_sizes, gpu_init_m, gpu_init_s, gpu_spr_m, gpu_spr_s, gpu_tot_m, gpu_tot_s = load_results('gpu_results.csv')

if not cpu_sizes or not gpu_sizes:
    print("Error: one or both CSV files missing. Run the C++ benchmark first.")
    exit(1)

# --------------------------------------------------------------------------- 
# Figure layout: 2x2 grid
# --------------------------------------------------------------------------- 
fig = plt.figure(figsize=(16, 12))
gs  = fig.add_gridspec(2, 2, hspace=0.35, wspace=0.3)

CPU_COL  = '#e74c3c'
GPU_COL  = '#3498db'
ERR_KW   = dict(capsize=4, capthick=1.2, elinewidth=1.2, alpha=0.8)

# Plot 1 — Initialisation Time
ax1 = fig.add_subplot(gs[0, 0])
ax1.errorbar(cpu_sizes, cpu_init_m, yerr=cpu_init_s, fmt='o-', label='CPU', color=CPU_COL, linewidth=2, markersize=7, **ERR_KW)
ax1.errorbar(gpu_sizes, gpu_init_m, yerr=gpu_init_s, fmt='s-', label='GPU', color=GPU_COL, linewidth=2, markersize=7, **ERR_KW)
ax1.set_title('Grid Initialisation Time', fontsize=13, fontweight='bold')
ax1.set_xlabel('Grid Dimension (N × N)', fontsize=11)
ax1.set_ylabel('Time (ms)', fontsize=11)
ax1.grid(True, linestyle='--', alpha=0.6)
ax1.legend(fontsize=10)
ax1.set_xlim(0, 1300)
ax1.set_ylim(0, max(max(cpu_init_m), max(gpu_init_m)) * 1.15)

# Plot 2 — Spread Kernel Time
ax2 = fig.add_subplot(gs[0, 1])
ax2.errorbar(cpu_sizes, cpu_spr_m, yerr=cpu_spr_s, fmt='o-', label='CPU', color=CPU_COL, linewidth=2, markersize=7, **ERR_KW)
ax2.errorbar(gpu_sizes, gpu_spr_m, yerr=gpu_spr_s, fmt='s-', label='GPU', color=GPU_COL, linewidth=2, markersize=7, **ERR_KW)
ax2.set_title('Average Spread Kernel Time (per iteration)', fontsize=13, fontweight='bold')
ax2.set_xlabel('Grid Dimension (N × N)', fontsize=11)
ax2.set_ylabel('Time (ms)', fontsize=11)
ax2.grid(True, linestyle='--', alpha=0.6)
ax2.legend(fontsize=10)
ax2.set_xlim(0, 1300)
ax2.set_ylim(0, max(max(cpu_spr_m), max(gpu_spr_m)) * 1.15)

# Plot 3 — Total Execution Time
ax3 = fig.add_subplot(gs[1, 0])
ax3.errorbar(cpu_sizes, cpu_tot_m, yerr=cpu_tot_s, fmt='o-', label='CPU Total', color=CPU_COL, linewidth=2.5, markersize=9, **ERR_KW)
ax3.errorbar(gpu_sizes, gpu_tot_m, yerr=gpu_tot_s, fmt='s-', label='GPU Total', color=GPU_COL, linewidth=2.5, markersize=9, **ERR_KW)
ax3.set_title('Total Execution Time (1000 iterations)', fontsize=13, fontweight='bold')
ax3.set_xlabel('Grid Dimension (N × N)', fontsize=11)
ax3.set_ylabel('Total Time (seconds)', fontsize=11)
ax3.grid(True, linestyle='--', alpha=0.6)
ax3.legend(fontsize=10)
ax3.set_xlim(0, 1300)

# Plot 4 — Speedup
ax4 = fig.add_subplot(gs[1, 1])
common_sizes = [s for s in cpu_sizes if s in gpu_sizes]
speedups = []
speedup_errs = []

for s in common_sizes:
    ci = cpu_sizes.index(s)
    gi = gpu_sizes.index(s)
    sp = cpu_tot_m[ci] / gpu_tot_m[gi]
    speedups.append(sp)
    rel_err = np.sqrt((cpu_tot_s[ci] / cpu_tot_m[ci])**2 + (gpu_tot_s[gi] / gpu_tot_m[gi])**2)
    speedup_errs.append(sp * rel_err)

ax4.errorbar(common_sizes, speedups, yerr=speedup_errs,
             fmt='D-', color='#2ecc71', linewidth=2, markersize=8, **ERR_KW)
ax4.axhline(y=1.0, color='gray', linestyle='--', linewidth=1.2, alpha=0.7, label='Breakeven (1×)')
ax4.fill_between(common_sizes,
                 [s - e for s, e in zip(speedups, speedup_errs)],
                 [s + e for s, e in zip(speedups, speedup_errs)],
                 alpha=0.15, color='#2ecc71')
ax4.set_title('GPU Speedup over CPU', fontsize=13, fontweight='bold')
ax4.set_xlabel('Grid Dimension (N × N)', fontsize=11)
ax4.set_ylabel('Speedup Factor (×)', fontsize=11)
ax4.grid(True, linestyle='--', alpha=0.6)
ax4.legend(fontsize=10)
ax4.set_xlim(0, 1300)
ax4.set_ylim(0, max(speedups) * 1.3)

for s, sp in zip(common_sizes, speedups):
    ax4.annotate(f'{sp:.2f}×', xy=(s, sp), xytext=(0, 10),
                 textcoords='offset points', ha='center', fontsize=9)

# --------------------------------------------------------------------------- 
# Overall title & save
# --------------------------------------------------------------------------- 
fig.suptitle(
    'Forest Fire Simulation — OpenCL Performance Analysis\n'
    'OpenCL CPU vs OpenCL GPU '
    f'[{len(cpu_sizes)} grid sizes, 5 runs each, mean ± std dev]',
    fontsize=14, fontweight='bold', y=0.998
)

plt.tight_layout()
plt.savefig('performance_graphs.png', dpi=300, bbox_inches='tight')
print("\n✓ Graphs saved as 'performance_graphs.png'")

# --------------------------------------------------------------------------- 
# Console summary table
# --------------------------------------------------------------------------- 
print("\n" + "="*85)
print("PERFORMANCE SUMMARY  (mean ± std dev across runs)")
print("="*85)
print(f"{'Grid':<12} {'CPU Total (s)':<22} {'GPU Total (s)':<22} {'Speedup':<12} "
      f"{'CPU Spread (ms)':<20} {'GPU Spread (ms)'}")
print("-"*95)

for i, size in enumerate(cpu_sizes):
    if size not in gpu_sizes:
        continue
    gi = gpu_sizes.index(size)
    sp = cpu_tot_m[i] / gpu_tot_m[gi]
    print(f"{size}×{size:<5} "
          f"{cpu_tot_m[i]:.4f} ±{cpu_tot_s[i]:.4f}    "
          f"{gpu_tot_m[gi]:.4f} ±{gpu_tot_s[gi]:.4f}    "
          f"{sp:.2f}×       "
          f"{cpu_spr_m[i]:.4f} ±{cpu_spr_s[i]:.4f}    "
          f"{gpu_spr_m[gi]:.4f} ±{gpu_spr_s[gi]:.4f}")

print("="*85)
print(f"\nPeak speedup: {max(speedups):.2f}× at {common_sizes[speedups.index(max(speedups))]}×{common_sizes[speedups.index(max(speedups))]}")
print(f"Min speedup:  {min(speedups):.2f}× at {common_sizes[speedups.index(min(speedups))]}×{common_sizes[speedups.index(min(speedups))]}")

plt.show()