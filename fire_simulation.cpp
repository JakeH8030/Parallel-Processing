#define CL_TARGET_OPENCL_VERSION 120
#include <CL/cl.h>
#include <iostream>
#include <vector>
#include <string>
#include <fstream>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <cstdlib>
#include <ctime>
#include <numeric>
#include <algorithm>
#include <filesystem>

// =============================================================================
// FOREST FIRE SIMULATION - OpenCL Implementation
// CMP3752 Parallel Programming - Assessment 1
//
// Simulates fire spread across a forest grid using a probabilistic cellular
// automaton with Moore neighbourhood and periodic boundary conditions.
// Executes identically on both OpenCL CPU and GPU devices for comparison.
//
// Simulation parameters (as specified in the assessment brief):
//   probTree      = 0.8    (probability a cell initialises as a tree)
//   probBurning   = 0.01   (probability an initial tree is burning)
//   probImmune    = 0.3    (probability a tree resists catching fire)
//   probLightning = 0.001  (probability a tree is struck by lightning per step)
//
// Random number generation uses a Linear Congruential Generator (LCG) with
// constants from the POSIX/glibc rand() specification (multiplier=1103515245,
// increment=12345), providing a unique, deterministic seed per work-item to
// ensure reproducible stochastic behaviour across CPU and GPU.
//
// Host-side seeds are derived deterministically from a fixed base seed
// (SEED_BASE) and the linear cell index, guaranteeing that every benchmark
// run and both visualisation outputs (CPU and GPU) start from an identical
// initial state. This makes CPU vs GPU visual comparisons valid and keeps
// benchmark variance attributable solely to hardware, not initial conditions.
//
// Double buffering is used to prevent race conditions: the kernel reads from
// one buffer and writes to a separate buffer each iteration, with pointers
// swapped between steps. This guarantees every cell update is based on the
// same time-step state, as required by the CA formulation.
//
// Work-group size is determined at runtime by querying the device's maximum
// work‑group size and deriving a square tile (clamped to 4‑16). The same value
// is used for the -DTILE compile‑time constant, ensuring that local memory
// layout exactly matches the work‑group dimensions. This guarantees correct
// halo loading and neighbour accesses on any device.
//
// The update_grid kernel uses local memory (shared memory) tiling: each
// work-group loads a (TILE+2) x (TILE+2) halo region into
// __local memory before computing cell updates. This eliminates redundant
// global memory reads for shared border cells, reducing global memory
// bandwidth by approximately 4x for interior cells.
//
// Performance methodology: each grid size is benchmarked N_RUNS+1 times.
// The first (warmup) run is discarded to eliminate GPU JIT compilation
// overhead and cache cold-start effects. Mean and sample standard deviation
// (Bessel's correction: divided by N-1) are computed from the remaining
// N_RUNS runs. Full OpenCL event pipeline timestamps (QUEUED, SUBMIT, START,
// END) are captured and printed to distinguish driver scheduling latency
// (QUEUED->SUBMIT->START) from true kernel execution time (START->END).
// =============================================================================

// --- SIMULATION PARAMETERS ---
const float        PROB_TREE      = 0.8f;
const float        PROB_BURNING   = 0.01f;
const float        PROB_IMMUNE    = 0.3f;
const float        PROB_LIGHTNING = 0.001f;
const int          N_ITERATIONS   = 1000;
const int          N_RUNS         = 5;         // Benchmark repetitions (after 1 warmup run)
const unsigned int SEED_BASE      = 12345678u; // Fixed base seed — ensures every benchmark
                                               // run and both CPU/GPU visualisation outputs
                                               // start from an identical initial grid state,
                                               // so timing variance is attributable solely
                                               // to hardware, not differing initial conditions.

// --- DATA STRUCTURES ---

// Single-run timing results
struct SimResult {
    int    size;
    double initTimeMs;
    double avgSpreadTimeMs;
    double totalTimeSec;
    // Raw OpenCL pipeline overhead for init kernel (for overhead analysis table)
    double initQueuedToSubmitMs;
    double initSubmitToStartMs;
};

// Averaged results with standard deviation across N_RUNS.
// Also stores mean OpenCL pipeline overhead (QUEUED->SUBMIT->START) for the
// init kernel, which provides direct evidence of driver scheduling latency —
// particularly useful to explain the GPU's poor performance at small grid sizes.
struct AvgResult {
    int    size;
    double initTimeMsMean;
    double initTimeMsStd;
    double avgSpreadTimeMsMean;
    double avgSpreadTimeMsStd;
    double totalTimeSecMean;
    double totalTimeSecStd;
    // OpenCL pipeline overhead breakdown for init kernel (mean across runs)
    double initQueuedToSubmitMsMean; // Driver scheduling latency
    double initSubmitToStartMsMean;  // Device dispatch latency
};

// =============================================================================
// OPENCL KERNEL SOURCE
//
// Both kernels execute identically on CPU and GPU without modification,
// demonstrating OpenCL's platform portability.
// =============================================================================
const char* kernelSource = R"(
    // Linear Congruential Generator (POSIX/glibc constants).
    // Each work-item maintains its own seed state to avoid data races on the
    // random sequence, producing statistically independent streams per cell.
    float lcg_random(unsigned int *seed) {
        *seed = (*seed * 1103515245u + 12345u);
        return (float)(*seed & 0x7FFFFFFF) / 2147483648.0f;
    }

    // -------------------------------------------------------------------------
    // init_grid kernel
    // Each work-item initialises one cell. A cell is a tree with probability
    // probTree; if it is a tree, it is burning with probability probBurning.
    // -------------------------------------------------------------------------
    __kernel void init_grid(__global int* grid,
                            __global unsigned int* seeds,
                            float probTree,
                            float probBurning,
                            int width,
                            int height)
    {
        int x = get_global_id(0);
        int y = get_global_id(1);
        if (x >= width || y >= height) return;

        int gid = y * width + x;
        unsigned int seed = seeds[gid];

        int state = 0;
        if (lcg_random(&seed) < probTree) {
            state = (lcg_random(&seed) < probBurning) ? 2 : 1;
        }

        grid[gid] = state;
        seeds[gid] = seed;
    }

    // -------------------------------------------------------------------------
    // update_grid kernel — local memory (shared memory) tiled implementation
    //
    // Optimisation: each work-group cooperatively loads a (TILE+2)x(TILE+2)
    // halo region of the input grid into __local memory before computing cell
    // updates. This means the 8 Moore neighbours of every interior cell are
    // read from fast on-chip local memory rather than slow global memory,
    // reducing global memory bandwidth by ~4x for interior cells.
    //
    // The local tile size (TILE) is passed as a compile-time #define so the
    // same kernel source supports any work-group size chosen at runtime.
    //
    // Halo loading strategy:
    //   - Each work-item loads its own cell plus participates in loading the
    //     border halo using conditional checks on local IDs.
    //   - Periodic boundary conditions are applied during halo loads using
    //     modular arithmetic on global indices, so the toroidal wrapping is
    //     handled once at load time rather than for every neighbour access.
    //   - A barrier() ensures all halo loads complete before any work-item
    //     begins reading neighbours from local memory.
    //
    // Transition rules:
    //   Empty (0)   -> Empty (0)      always
    //   Burning (2) -> Empty (0)      always (fuel consumed)
    //   Tree (1)    -> Tree (1)       if immune (prob = probImmune)
    //   Tree (1)    -> Burning (2)    if not immune AND
    //                                 (any Moore neighbour is burning OR
    //                                  lightning strike, prob = probLightning)
    //   Tree (1)    -> Tree (1)       otherwise
    // -------------------------------------------------------------------------
    __kernel void update_grid(__global const int* input,
                              __global int* output,
                              __global unsigned int* seeds,
                              float probImmune,
                              float probLightning,
                              int width,
                              int height,
                              __local int* tile)   // (TILE+2)*(TILE+2) ints
    {
        // Global and local coordinates
        int gx = get_global_id(0);
        int gy = get_global_id(1);
        int lx = get_local_id(0);
        int ly = get_local_id(1);
        int tile_w = TILE + 2;   // halo tile width

        // --- Load central cell into local tile (offset by 1 for halo) ---
        int src_x = gx % width;
        int src_y = gy % height;
        tile[(ly + 1) * tile_w + (lx + 1)] = input[src_y * width + src_x];

        // --- Load halo: left column ---
        if (lx == 0) {
            int hx = (gx - 1 + width) % width;
            tile[(ly + 1) * tile_w + 0] = input[src_y * width + hx];
        }
        // --- Load halo: right column ---
        if (lx == TILE - 1) {
            int hx = (gx + 1) % width;
            tile[(ly + 1) * tile_w + (TILE + 1)] = input[src_y * width + hx];
        }
        // --- Load halo: top row ---
        if (ly == 0) {
            int hy = (gy - 1 + height) % height;
            tile[0 * tile_w + (lx + 1)] = input[hy * width + src_x];
        }
        // --- Load halo: bottom row ---
        if (ly == TILE - 1) {
            int hy = (gy + 1) % height;
            tile[(TILE + 1) * tile_w + (lx + 1)] = input[hy * width + src_x];
        }
        // --- Load halo: corners ---
        if (lx == 0 && ly == 0) {
            int hx = (gx - 1 + width) % width;
            int hy = (gy - 1 + height) % height;
            tile[0] = input[hy * width + hx];
        }
        if (lx == TILE - 1 && ly == 0) {
            int hx = (gx + 1) % width;
            int hy = (gy - 1 + height) % height;
            tile[TILE + 1] = input[hy * width + hx];
        }
        if (lx == 0 && ly == TILE - 1) {
            int hx = (gx - 1 + width) % width;
            int hy = (gy + 1) % height;
            tile[(TILE + 1) * tile_w] = input[hy * width + hx];
        }
        if (lx == TILE - 1 && ly == TILE - 1) {
            int hx = (gx + 1) % width;
            int hy = (gy + 1) % height;
            tile[(TILE + 1) * tile_w + (TILE + 1)] = input[hy * width + hx];
        }

        // All work-items in the group must finish loading before any reads
        barrier(CLK_LOCAL_MEM_FENCE);

        // Out-of-bounds work-items exit after participating in halo load
        if (gx >= width || gy >= height) return;

        int gid     = src_y * width + src_x;
        int current = tile[(ly + 1) * tile_w + (lx + 1)];
        unsigned int seed = seeds[gid];

        // Empty and burning cells have deterministic transitions
        if (current == 0 || current == 2) {
            output[gid] = 0;
            seeds[gid]  = seed;
            return;
        }

        // Tree cell: check immunity first
        if (lcg_random(&seed) < probImmune) {
            output[gid] = 1;
            seeds[gid]  = seed;
            return;
        }

        // Not immune: scan Moore neighbourhood from local tile (fast on-chip reads)
        bool neighbour_burning = false;
        for (int dy = -1; dy <= 1 && !neighbour_burning; dy++) {
            for (int dx = -1; dx <= 1 && !neighbour_burning; dx++) {
                if (dx == 0 && dy == 0) continue;
                if (tile[(ly + 1 + dy) * tile_w + (lx + 1 + dx)] == 2)
                    neighbour_burning = true;
            }
        }

        // Ignite if a neighbour is burning or lightning strikes
        output[gid] = (neighbour_burning || lcg_random(&seed) < probLightning) ? 2 : 1;
        seeds[gid]  = seed;
    }
)";

// =============================================================================
// HELPER FUNCTIONS
// =============================================================================

void checkError(cl_int err, const char* operation) {
    if (err != CL_SUCCESS) {
        std::cerr << "[OpenCL Error] " << operation << " failed (code " << err << ")\n";
        exit(1);
    }
}

void savePPM(const int* grid, int width, int height, int step, const std::string& folder) {
    std::string filename = folder + "/frame_" + std::to_string(step) + ".ppm";
    std::ofstream file(filename);
    if (!file.is_open()) return;

    file << "P3\n" << width << " " << height << "\n255\n";
    for (int i = 0; i < width * height; i++) {
        if      (grid[i] == 1) file << "0 255 0 ";
        else if (grid[i] == 2) file << "255 0 0 ";
        else                   file << "0 0 0 ";
        if ((i + 1) % width == 0) file << "\n";
    }
}

// Writes averaged results to CSV. Each row contains mean and std dev for all
// timing metrics plus the mean OpenCL pipeline overhead breakdown for the init
// kernel, giving the Python graphing script full statistical and overhead data.
void writeCSV(const std::string& filename, const std::vector<AvgResult>& results) {
    std::ofstream file(filename);
    file << "GridSize,"
         << "InitTimeMsMean,InitTimeMsStd,"
         << "AvgSpreadTimeMsMean,AvgSpreadTimeMsStd,"
         << "TotalTimeSecMean,TotalTimeSecStd,"
         << "InitQueuedToSubmitMsMean,InitSubmitToStartMsMean\n";
    for (const auto& r : results) {
        file << r.size                          << ","
             << std::fixed << std::setprecision(4)
             << r.initTimeMsMean                << "," << r.initTimeMsStd                << ","
             << r.avgSpreadTimeMsMean           << "," << r.avgSpreadTimeMsStd           << ","
             << r.totalTimeSecMean              << "," << r.totalTimeSecStd              << ","
             << r.initQueuedToSubmitMsMean      << "," << r.initSubmitToStartMsMean      << "\n";
    }
}

void printDeviceInfo(cl_device_id device) {
    char   name[256], vendor[256], version[256];
    cl_uint  compute_units;
    size_t   max_wg_size;
    cl_ulong global_mem, local_mem;

    clGetDeviceInfo(device, CL_DEVICE_NAME,              sizeof(name),          name,          NULL);
    clGetDeviceInfo(device, CL_DEVICE_VENDOR,            sizeof(vendor),        vendor,        NULL);
    clGetDeviceInfo(device, CL_DEVICE_VERSION,           sizeof(version),       version,       NULL);
    clGetDeviceInfo(device, CL_DEVICE_MAX_COMPUTE_UNITS, sizeof(compute_units), &compute_units,NULL);
    clGetDeviceInfo(device, CL_DEVICE_MAX_WORK_GROUP_SIZE,sizeof(max_wg_size),  &max_wg_size,  NULL);
    clGetDeviceInfo(device, CL_DEVICE_GLOBAL_MEM_SIZE,   sizeof(global_mem),    &global_mem,   NULL);
    clGetDeviceInfo(device, CL_DEVICE_LOCAL_MEM_SIZE,    sizeof(local_mem),     &local_mem,    NULL);

    std::cout << "  Device:            " << name                              << "\n"
              << "  Vendor:            " << vendor                            << "\n"
              << "  OpenCL Version:    " << version                           << "\n"
              << "  Compute Units:     " << compute_units                     << "\n"
              << "  Max Work-Group:    " << max_wg_size << " threads"         << "\n"
              << "  Global Memory:     " << (global_mem / (1024*1024)) << " MB\n"
              << "  Local Memory:      " << (local_mem  / 1024)        << " KB\n";
}

void printGridStats(cl_command_queue queue, cl_mem d_grid, size_t numCells, const std::string& label) {
    std::vector<int> h(numCells);
    clEnqueueReadBuffer(queue, d_grid, CL_TRUE, 0, numCells * sizeof(int), h.data(), 0, NULL, NULL);
    int empty = 0, trees = 0, burning = 0;
    for (int v : h) {
        if      (v == 0) empty++;
        else if (v == 1) trees++;
        else if (v == 2) burning++;
    }
    std::cout << "    " << label
              << "  Empty=" << empty << "  Trees=" << trees << "  Burning=" << burning << "\n";
}

size_t roundUp(int n, int localSize) {
    return (size_t)std::ceil(n / (double)localSize) * localSize;
}

// Computes mean and population standard deviation from a vector of samples.
// Computes mean and *sample* standard deviation (Bessel's correction: N-1)
// from a vector of samples. Using N-1 gives an unbiased estimator of the
// population variance, which is important with only N_RUNS=5 samples.
void computeStats(const std::vector<double>& v, double& mean, double& std_dev) {
    mean = std::accumulate(v.begin(), v.end(), 0.0) / v.size();
    double sq_sum = 0.0;
    for (double x : v) sq_sum += (x - mean) * (x - mean);
    // Bessel's correction: divide by (N-1) for unbiased sample std dev
    std_dev = (v.size() > 1) ? std::sqrt(sq_sum / (v.size() - 1)) : 0.0;
}

// Full OpenCL pipeline timing breakdown from a single event.
// Captures QUEUED->SUBMIT (driver scheduling), SUBMIT->START (device dispatch),
// START->END (true kernel execution). This allows the report to distinguish
// driver overhead from actual compute time.
struct PipelineTime {
    double queuedToSubmitMs;  // Driver scheduling latency
    double submitToStartMs;   // Device dispatch latency
    double startToEndMs;      // True kernel execution time (most important)
};

PipelineTime getEventPipeline(cl_event ev) {
    cl_ulong queued, submit, start, end;
    clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_QUEUED, sizeof(queued), &queued, NULL);
    clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_SUBMIT, sizeof(submit), &submit, NULL);
    clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_START,  sizeof(start),  &start,  NULL);
    clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_END,    sizeof(end),    &end,    NULL);
    return {
        (submit - queued) / 1.0e6,
        (start  - submit) / 1.0e6,
        (end    - start)  / 1.0e6
    };
}

// =============================================================================
// SINGLE BENCHMARK RUN
// Runs init + N_ITERATIONS spread kernels for a given grid size.
//
// Kernel times use full OpenCL event pipeline profiling (QUEUED/SUBMIT/START/END).
// The startToEnd time is the pure device execution time used for performance
// comparison. Total wall-clock time captures all host overhead via std::chrono.
//
// Seeds are derived deterministically from SEED_BASE and the cell index so
// that every run (and both CPU/GPU visualisations) operate on the same initial
// grid state. This ensures timing variance reflects hardware behaviour only.
//
// localSize: device-optimal tile dimension (same as compile-time TILE).
// printStats: if true, prints grid cell-count summary after init and final iter.
// =============================================================================
SimResult run_benchmark(cl_context context, cl_command_queue queue,
                        cl_kernel initKernel, cl_kernel spreadKernel,
                        int gridSize, int localSize, bool printStats)
{
    cl_int err;
    SimResult result;
    result.size = gridSize;

    const size_t numCells  = (size_t)gridSize * gridSize;
    const size_t bufSize   = numCells * sizeof(int);
    const size_t seedsSize = numCells * sizeof(unsigned int);
    const size_t tileSize  = (size_t)(localSize + 2) * (localSize + 2) * sizeof(int);

    // Deterministic seed generation: derive each cell's seed from SEED_BASE
    // and its linear index using one LCG step. This guarantees identical
    // initial conditions on every run and across CPU/GPU, so benchmark
    // variance is attributable solely to hardware, not differing grid states.
    std::vector<unsigned int> h_seeds(numCells);
    for (size_t i = 0; i < numCells; i++)
        h_seeds[i] = (unsigned int)((SEED_BASE + i) * 1103515245u + 12345u);

    cl_mem d_grid_a = clCreateBuffer(context, CL_MEM_READ_WRITE, bufSize, NULL, &err);
    checkError(err, "Create buffer A");
    cl_mem d_grid_b = clCreateBuffer(context, CL_MEM_READ_WRITE, bufSize, NULL, &err);
    checkError(err, "Create buffer B");
    cl_mem d_seeds  = clCreateBuffer(context, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR,
                                     seedsSize, h_seeds.data(), &err);
    checkError(err, "Create seeds buffer");

    const size_t localWork[2]  = { (size_t)localSize, (size_t)localSize };
    const size_t globalWork[2] = { roundUp(gridSize, localSize), roundUp(gridSize, localSize) };

    auto t_start = std::chrono::high_resolution_clock::now();

    // ---- Initialisation kernel (full pipeline profiling) ----
    clSetKernelArg(initKernel, 0, sizeof(cl_mem), &d_grid_a);
    clSetKernelArg(initKernel, 1, sizeof(cl_mem), &d_seeds);
    clSetKernelArg(initKernel, 2, sizeof(float),  &PROB_TREE);
    clSetKernelArg(initKernel, 3, sizeof(float),  &PROB_BURNING);
    clSetKernelArg(initKernel, 4, sizeof(int),    &gridSize);
    clSetKernelArg(initKernel, 5, sizeof(int),    &gridSize);

    cl_event initEvent;
    err = clEnqueueNDRangeKernel(queue, initKernel, 2, NULL, globalWork, localWork, 0, NULL, &initEvent);
    checkError(err, "Enqueue init_grid");
    clWaitForEvents(1, &initEvent);

    PipelineTime initPipeline    = getEventPipeline(initEvent);
    result.initTimeMs            = initPipeline.startToEndMs;      // Pure kernel execution time
    result.initQueuedToSubmitMs  = initPipeline.queuedToSubmitMs;  // Driver scheduling overhead
    result.initSubmitToStartMs   = initPipeline.submitToStartMs;   // Device dispatch overhead
    clReleaseEvent(initEvent);

    if (printStats) printGridStats(queue, d_grid_a, numCells, "After init:  ");

    // ---- Spread loop (each iteration profiled individually) ----
    double totalSpreadMs = 0.0;

    for (int i = 0; i < N_ITERATIONS; i++) {
        cl_mem input  = (i % 2 == 0) ? d_grid_a : d_grid_b;
        cl_mem output = (i % 2 == 0) ? d_grid_b : d_grid_a;

        clSetKernelArg(spreadKernel, 0, sizeof(cl_mem), &input);
        clSetKernelArg(spreadKernel, 1, sizeof(cl_mem), &output);
        clSetKernelArg(spreadKernel, 2, sizeof(cl_mem), &d_seeds);
        clSetKernelArg(spreadKernel, 3, sizeof(float),  &PROB_IMMUNE);
        clSetKernelArg(spreadKernel, 4, sizeof(float),  &PROB_LIGHTNING);
        clSetKernelArg(spreadKernel, 5, sizeof(int),    &gridSize);
        clSetKernelArg(spreadKernel, 6, sizeof(int),    &gridSize);
        clSetKernelArg(spreadKernel, 7, tileSize,       NULL);  // __local tile

        cl_event spreadEvent;
        err = clEnqueueNDRangeKernel(queue, spreadKernel, 2, NULL, globalWork, localWork,
                                     0, NULL, &spreadEvent);
        checkError(err, "Enqueue update_grid");
        clWaitForEvents(1, &spreadEvent);

        PipelineTime sp = getEventPipeline(spreadEvent);
        totalSpreadMs += sp.startToEndMs;  // Pure kernel execution time only
        clReleaseEvent(spreadEvent);
    }

    result.avgSpreadTimeMs = totalSpreadMs / N_ITERATIONS;

    auto t_end = std::chrono::high_resolution_clock::now();
    result.totalTimeSec = std::chrono::duration<double>(t_end - t_start).count();

    if (printStats) {
        cl_mem final_buf = (N_ITERATIONS % 2 == 0) ? d_grid_a : d_grid_b;
        printGridStats(queue, final_buf, numCells, "After 1000:  ");
    }

    clReleaseMemObject(d_grid_a);
    clReleaseMemObject(d_grid_b);
    clReleaseMemObject(d_seeds);

    return result;
}

// =============================================================================
// MULTI-RUN AVERAGING WITH WARMUP
//
// Runs N_RUNS + 1 iterations. The first (warmup) run is discarded to eliminate:
//   - GPU JIT (just-in-time) kernel compilation time on first invocation
//   - CPU/GPU cache cold-start effects
//   - OS scheduler startup effects
// Only the remaining N_RUNS results are averaged. This is standard practice
// in GPU microbenchmarking to obtain stable, reproducible measurements.
//
// Also prints a pipeline overhead breakdown (QUEUED->SUBMIT->START vs START->END)
// for the init kernel. This provides direct empirical evidence explaining why the
// GPU underperforms the CPU at small grid sizes — driver latency dominates.
// =============================================================================
AvgResult run_averaged_benchmark(cl_context context, cl_command_queue queue,
                                 cl_kernel initKernel, cl_kernel spreadKernel,
                                 int gridSize, int localSize)
{
    std::cout << "  Grid: " << gridSize << "x" << gridSize
              << "  [1 warmup + " << N_RUNS << " timed runs, tile=" << localSize << "x" << localSize << "]\n";

    std::vector<double> initTimes, spreadTimes, totalTimes;
    std::vector<double> queuedToSubmitTimes, submitToStartTimes;

    for (int run = 0; run <= N_RUNS; run++) {
        bool isWarmup   = (run == 0);
        bool printStats = (run == 1);  // Print grid stats on first timed run
        SimResult r = run_benchmark(context, queue, initKernel, spreadKernel,
                                    gridSize, localSize, printStats);
        if (isWarmup) {
            std::cout << "    [Warmup discarded]\n";
            continue;
        }
        initTimes.push_back(r.initTimeMs);
        spreadTimes.push_back(r.avgSpreadTimeMs);
        totalTimes.push_back(r.totalTimeSec);
        queuedToSubmitTimes.push_back(r.initQueuedToSubmitMs);
        submitToStartTimes.push_back(r.initSubmitToStartMs);
        std::cout << "    Run " << run << "/" << N_RUNS
                  << "  init=" << std::fixed << std::setprecision(4) << r.initTimeMs      << "ms"
                  << "  spread=" << r.avgSpreadTimeMs << "ms"
                  << "  total=" << r.totalTimeSec     << "s"
                  << "  [Q->S=" << r.initQueuedToSubmitMs << "ms  S->St="
                  << r.initSubmitToStartMs << "ms]\n";
    }

    AvgResult avg;
    avg.size = gridSize;
    computeStats(initTimes,          avg.initTimeMsMean,           avg.initTimeMsStd);
    computeStats(spreadTimes,        avg.avgSpreadTimeMsMean,       avg.avgSpreadTimeMsStd);
    computeStats(totalTimes,         avg.totalTimeSecMean,          avg.totalTimeSecStd);

    // Pipeline overhead means (std dev not stored but printed for transparency)
    double dummy;
    computeStats(queuedToSubmitTimes, avg.initQueuedToSubmitMsMean, dummy);
    computeStats(submitToStartTimes,  avg.initSubmitToStartMsMean,  dummy);

    std::cout << "    >> Mean: init=" << std::fixed << std::setprecision(4)
              << avg.initTimeMsMean      << "ms (+/-" << avg.initTimeMsStd      << ")"
              << "  spread=" << avg.avgSpreadTimeMsMean << "ms (+/-" << avg.avgSpreadTimeMsStd << ")"
              << "  total="  << avg.totalTimeSecMean    << "s (+/-"  << avg.totalTimeSecStd    << ")\n"
              << "    >> Pipeline overhead (init kernel mean):"
              << "  Q->Submit=" << avg.initQueuedToSubmitMsMean << "ms"
              << "  Submit->Start=" << avg.initSubmitToStartMsMean << "ms"
              << "  (kernel exec=" << avg.initTimeMsMean << "ms)\n\n";

    return avg;
}

// =============================================================================
// VISUALISATION
// Exports simulation frames as PPM images for both CPU and GPU runs.
// Uses OpenCL event profiling (same as benchmark) for frame-level timing
// consistency. Frames are saved at every iteration step.
// =============================================================================
void run_visualization(cl_context context, cl_command_queue queue,
                       cl_program program, int gridSize,
                       const std::string& outputFolder, int localSize)
{
    cl_int err;
    std::cout << "  Generating " << N_ITERATIONS + 1 << " frames for "
              << gridSize << "x" << gridSize << " -> " << outputFolder << "/ " << std::flush;

    cl_kernel initKernel   = clCreateKernel(program, "init_grid",   &err);
    checkError(err, "Create viz init kernel");
    cl_kernel spreadKernel = clCreateKernel(program, "update_grid", &err);
    checkError(err, "Create viz spread kernel");

    const size_t numCells  = (size_t)gridSize * gridSize;
    const size_t bufSize   = numCells * sizeof(int);
    const size_t seedsSize = numCells * sizeof(unsigned int);
    const size_t tileSize  = (size_t)(localSize + 2) * (localSize + 2) * sizeof(int);

    // Deterministic seeds — same SEED_BASE as benchmark so CPU and GPU
    // visualisations start from an identical forest state, making the
    // side-by-side comparison valid. Uses same LCG derivation as run_benchmark.
    std::vector<unsigned int> h_seeds(numCells);
    for (size_t i = 0; i < numCells; i++)
        h_seeds[i] = (unsigned int)((SEED_BASE + i) * 1103515245u + 12345u);

    cl_mem d_grid_a = clCreateBuffer(context, CL_MEM_READ_WRITE, bufSize, NULL, &err);
    checkError(err, "Viz buffer A");
    cl_mem d_grid_b = clCreateBuffer(context, CL_MEM_READ_WRITE, bufSize, NULL, &err);
    checkError(err, "Viz buffer B");
    cl_mem d_seeds  = clCreateBuffer(context, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR,
                                     seedsSize, h_seeds.data(), &err);
    checkError(err, "Viz seeds buffer");

    const size_t localWork[2]  = { (size_t)localSize, (size_t)localSize };
    const size_t globalWork[2] = { roundUp(gridSize, localSize), roundUp(gridSize, localSize) };
    std::vector<int> h_grid(numCells);

    clSetKernelArg(initKernel, 0, sizeof(cl_mem), &d_grid_a);
    clSetKernelArg(initKernel, 1, sizeof(cl_mem), &d_seeds);
    clSetKernelArg(initKernel, 2, sizeof(float),  &PROB_TREE);
    clSetKernelArg(initKernel, 3, sizeof(float),  &PROB_BURNING);
    clSetKernelArg(initKernel, 4, sizeof(int),    &gridSize);
    clSetKernelArg(initKernel, 5, sizeof(int),    &gridSize);

    // Use event for init — consistent with benchmark methodology
    cl_event initEv;
    err = clEnqueueNDRangeKernel(queue, initKernel, 2, NULL, globalWork, localWork, 0, NULL, &initEv);
    checkError(err, "Viz init kernel");
    clWaitForEvents(1, &initEv);
    clReleaseEvent(initEv);
    clEnqueueReadBuffer(queue, d_grid_a, CL_TRUE, 0, bufSize, h_grid.data(), 0, NULL, NULL);
    savePPM(h_grid.data(), gridSize, gridSize, 0, outputFolder);

    for (int i = 0; i < N_ITERATIONS; i++) {
        cl_mem input  = (i % 2 == 0) ? d_grid_a : d_grid_b;
        cl_mem output = (i % 2 == 0) ? d_grid_b : d_grid_a;

        clSetKernelArg(spreadKernel, 0, sizeof(cl_mem), &input);
        clSetKernelArg(spreadKernel, 1, sizeof(cl_mem), &output);
        clSetKernelArg(spreadKernel, 2, sizeof(cl_mem), &d_seeds);
        clSetKernelArg(spreadKernel, 3, sizeof(float),  &PROB_IMMUNE);
        clSetKernelArg(spreadKernel, 4, sizeof(float),  &PROB_LIGHTNING);
        clSetKernelArg(spreadKernel, 5, sizeof(int),    &gridSize);
        clSetKernelArg(spreadKernel, 6, sizeof(int),    &gridSize);
        clSetKernelArg(spreadKernel, 7, tileSize,       NULL);  // __local tile

        cl_event spreadEv;
        err = clEnqueueNDRangeKernel(queue, spreadKernel, 2, NULL, globalWork, localWork, 0, NULL, &spreadEv);
        checkError(err, "Viz spread kernel");
        clWaitForEvents(1, &spreadEv);
        clReleaseEvent(spreadEv);
        clEnqueueReadBuffer(queue, output, CL_TRUE, 0, bufSize, h_grid.data(), 0, NULL, NULL);
        savePPM(h_grid.data(), gridSize, gridSize, i + 1, outputFolder);
    }

    clReleaseMemObject(d_grid_a);
    clReleaseMemObject(d_grid_b);
    clReleaseMemObject(d_seeds);
    clReleaseKernel(initKernel);
    clReleaseKernel(spreadKernel);
    std::cout << "Done.\n\n";
}

// =============================================================================
// BATCH MANAGER
// =============================================================================
void run_benchmark_suite(cl_device_type deviceType, const std::string& label,
                         const std::string& csvFilename)
{
    cl_uint numPlatforms = 0;
    clGetPlatformIDs(0, NULL, &numPlatforms);
    std::vector<cl_platform_id> platforms(numPlatforms);
    clGetPlatformIDs(numPlatforms, platforms.data(), NULL);

    cl_device_id device = NULL;
    for (auto& p : platforms) {
        cl_uint numDevices = 0;
        clGetDeviceIDs(p, deviceType, 0, NULL, &numDevices);
        if (numDevices > 0) {
            std::vector<cl_device_id> devices(numDevices);
            clGetDeviceIDs(p, deviceType, numDevices, devices.data(), NULL);
            device = devices[0];
            break;
        }
    }

    if (!device) {
        std::cout << "  No " << label << " device found. Skipping.\n\n";
        return;
    }

    std::cout << "===================================================================\n"
              << "  " << label << " Device\n"
              << "===================================================================\n";
    printDeviceInfo(device);
    std::cout << "\n";

    cl_int err;
    cl_context       context = clCreateContext(NULL, 1, &device, NULL, NULL, &err);
    checkError(err, "Create context");
    cl_command_queue queue   = clCreateCommandQueue(context, device, CL_QUEUE_PROFILING_ENABLE, &err);
    checkError(err, "Create command queue");

    // -------------------------------------------------------------------------
    // Determine tile size ONCE: use sqrt(max work‑group size) clamped 4‑16.
    // This value will be used both for the -DTILE compile flag and as the
    // work‑group size at runtime, guaranteeing they match.
    // -------------------------------------------------------------------------
    size_t max_wg = 256;
    clGetDeviceInfo(device, CL_DEVICE_MAX_WORK_GROUP_SIZE, sizeof(max_wg), &max_wg, NULL);
    int localSize = (int)std::sqrt((double)std::min((size_t)256, max_wg));
    if (localSize < 4)  localSize = 4;
    if (localSize > 16) localSize = 16;

    std::cout << "  Device‑optimal tile size: " << localSize << "x" << localSize
              << " = " << localSize * localSize << " threads per work‑group\n\n";

    // Build program with -DTILE set to exactly that value.
    cl_program program = clCreateProgramWithSource(context, 1, &kernelSource, NULL, &err);
    checkError(err, "Create program");

    std::string buildFlags = "-DTILE=" + std::to_string(localSize);
    err = clBuildProgram(program, 1, &device, buildFlags.c_str(), NULL, NULL);
    if (err != CL_SUCCESS) {
        size_t logSize;
        clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, 0, NULL, &logSize);
        std::string log(logSize, '\0');
        clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, logSize, &log[0], NULL);
        std::cerr << "[Build Error]\n" << log << "\n";
        clReleaseProgram(program);
        clReleaseCommandQueue(queue);
        clReleaseContext(context);
        return;
    }

    cl_kernel initKernel   = clCreateKernel(program, "init_grid",   &err);
    checkError(err, "Create init kernel");
    cl_kernel spreadKernel = clCreateKernel(program, "update_grid", &err);
    checkError(err, "Create spread kernel");

    // --- Performance benchmarks (N_RUNS timed runs + 1 warmup per grid size) ---
    std::cout << "--- Performance Benchmarks ("
              << N_ITERATIONS << " iterations, 1 warmup + " << N_RUNS << " timed runs each) ---\n\n";

    const std::vector<int> sizes = {100, 400, 800, 1000, 1200};
    std::vector<AvgResult> results;

    for (int sz : sizes) {
        results.push_back(
            run_averaged_benchmark(context, queue, initKernel, spreadKernel, sz, localSize)
        );
    }

    writeCSV(csvFilename, results);
    std::cout << "  Results saved to " << csvFilename << "\n\n";

    // --- Visualisation frame export ---
    const std::string vizFolder = (label == "CPU") ? "frames_cpu" : "frames_gpu";
    std::cout << "--- Visualisation Frame Export (400x400) ---\n";
    std::filesystem::create_directories(vizFolder);
    run_visualization(context, queue, program, 400, vizFolder, localSize);

    clReleaseKernel(initKernel);
    clReleaseKernel(spreadKernel);
    clReleaseProgram(program);
    clReleaseCommandQueue(queue);
    clReleaseContext(context);
}

// =============================================================================
// MAIN
// =============================================================================
int main() {
    std::cout << "===================================================================\n"
              << "       FOREST FIRE SIMULATION - OpenCL Implementation\n"
              << "       CMP3752 Parallel Programming - Assessment 1\n"
              << "===================================================================\n\n"
              << "Simulation Parameters:\n"
              << "  probTree:      " << PROB_TREE      << "\n"
              << "  probBurning:   " << PROB_BURNING   << "\n"
              << "  probImmune:    " << PROB_IMMUNE    << "\n"
              << "  probLightning: " << PROB_LIGHTNING << "\n"
              << "  Iterations:    " << N_ITERATIONS   << "\n"
              << "  Benchmark:     1 warmup + " << N_RUNS << " timed runs (mean +/- sample std dev)\n"
              << "  Grid Sizes:    100, 400, 800, 1000, 1200\n"
              << "  Work-Group:    Device-derived square tile (clamped 4-16)\n"
              << "  Kernel opt:    Local memory tiling (TILE+2 halo, barrier-synchronised)\n"
              << "  Profiling:     Full pipeline (QUEUED/SUBMIT/START/END) per kernel event\n"
              << "  Seeding:       Deterministic (SEED_BASE=" << SEED_BASE << ") — reproducible\n\n";

    // No srand() call — all randomness is seeded deterministically via SEED_BASE
    // to ensure reproducible, comparable results across CPU and GPU runs.

    run_benchmark_suite(CL_DEVICE_TYPE_CPU, "CPU", "cpu_results.csv");
    run_benchmark_suite(CL_DEVICE_TYPE_GPU, "GPU", "gpu_results.csv");

    std::cout << "===================================================================\n"
              << "  Complete.\n"
              << "  -> Run performance_results.py to generate performance graphs\n"
              << "  -> Run make_video.py to view the CPU vs GPU side‑by‑side animation\n"
              << "===================================================================\n";

    return 0;
}