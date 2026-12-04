// launch-overhead: what an empty kernel costs, timed the same way as the scans.
//
// Every scan's time includes some fixed cost that has nothing to do with its
// data: getting each kernel launched, started and drained. This times empty
// kernels with bench::time_gpu (same warm-up, L2 flush and cudaEvents as the
// scans), so the numbers are directly comparable to the scans' small-N times.
//
//   1. 1-4 back-to-back launches of an empty <<<1, 256>>> kernel. The slope is
//      the cost of one more launch, i.e. what the three-launch scans pay over a
//      single-kernel scan.
//   2. A 4-byte cudaMemsetAsync followed by one launch, the pattern
//      inter-block-scan uses (it resets its counter and flags every run).
//   3. One launch with more and more empty 256-thread blocks, from 1 up to the
//      65,536 blocks scan-scan-add uses at N = 2^24, to see what handing out
//      blocks costs when they do nothing.
//
// Note: cudaEvents measure time on the GPU between the two events. If the CPU
// enqueues launches more slowly than the GPU runs them, the GPU waits and that
// wait is counted. The scans are timed the same way, so it is the right
// comparison, but it is not the GPU-side launch cost alone.
//
//   make && ./launch.out

#include <cstdio>
#include <vector>

#include "../bench.cuh"

#define BLOCK_DIM 256
#define MAX_LAUNCHES 4

__global__ void empty_kernel() {}

static bench::Stats time_it(const bench::Config &cfg, int launches,
                            unsigned int blocks, void *memset_target) {
  return bench::time_gpu(
      [&] {
        if (memset_target)
          CUDA_CHECK(cudaMemsetAsync(memset_target, 0, sizeof(unsigned int)));
        for (int i = 0; i < launches; ++i)
          empty_kernel<<<blocks, BLOCK_DIM>>>();
      },
      cfg);
}

static void print_row(const char *label, const bench::Stats &s) {
  std::printf("[launch] %-34s median %7.2f us  (min %6.2f, sd %5.2f, %d reps)\n",
              label, s.median_ms * 1e3, s.min_ms * 1e3, s.stddev_ms * 1e3,
              s.reps);
}

int main() {
  bench::print_device();

  // The runs are only microseconds, so take more of them than the scans do
  // for a steadier median. Warm-up and the L2 flush stay as the scans have it.
  bench::Config cfg;
  cfg.reps = 200;

  // 1. back-to-back launches
  std::vector<double> medians_us;
  for (int k = 1; k <= MAX_LAUNCHES; ++k) {
    bench::Stats s = time_it(cfg, k, 1, nullptr);
    char label[64];
    std::snprintf(label, sizeof label, "%d launch%s of <<<1, %d>>>", k,
                  k == 1 ? "" : "es", BLOCK_DIM);
    print_row(label, s);
    medians_us.push_back(s.median_ms * 1e3);
  }
  // least-squares slope of median against number of launches
  double mx = 0, my = 0;
  for (int k = 1; k <= MAX_LAUNCHES; ++k) {
    mx += k;
    my += medians_us[k - 1];
  }
  mx /= MAX_LAUNCHES;
  my /= MAX_LAUNCHES;
  double sxy = 0, sxx = 0;
  for (int k = 1; k <= MAX_LAUNCHES; ++k) {
    sxy += (k - mx) * (medians_us[k - 1] - my);
    sxx += (k - mx) * (k - mx);
  }
  double slope = sxy / sxx;
  std::printf("[launch] each extra launch: %.2f us (fit over 1-%d launches); "
              "one launch alone: %.2f us\n",
              slope, MAX_LAUNCHES, medians_us[0]);

  // 2. inter-block-scan's pattern: reset a counter, then one kernel
  unsigned int *flag_d = nullptr;
  CUDA_CHECK(cudaMalloc(&flag_d, sizeof(unsigned int)));
  bench::Stats ms = time_it(cfg, 1, 1, flag_d);
  print_row("4-byte memset + 1 launch", ms);
  std::printf("[launch] the memset adds: %.2f us\n",
              ms.median_ms * 1e3 - medians_us[0]);
  CUDA_CHECK(cudaFree(flag_d));

  // 3. one launch, growing grid of empty blocks. 26 and 156 are one and six
  // blocks per SM on the A2000; 65,536 is scan-scan-add's grid at N = 2^24.
  const unsigned int grids[] = {1, 26, 156, 1024, 8192, 65536};
  double one_block_us = 0;
  for (unsigned int g : grids) {
    bench::Stats s = time_it(cfg, 1, g, nullptr);
    char label[64];
    std::snprintf(label, sizeof label, "1 launch of <<<%u, %d>>>", g, BLOCK_DIM);
    print_row(label, s);
    if (g == 1)
      one_block_us = s.median_ms * 1e3;
    else
      std::printf("[launch]   %.1f ns per extra block\n",
                  (s.median_ms * 1e3 - one_block_us) * 1e3 / (g - 1));
  }
  return 0;
}
