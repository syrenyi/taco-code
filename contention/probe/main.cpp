/**
 * @file CPU memory-bandwidth probe (adapted from MC3's standalone receiver)
 *
 * Repeatedly streams a large buffer with non-temporal SIMD accesses and reports
 * the achieved bandwidth of every pass. While a victim (e.g. a DNN running on
 * the other cores) is hammering the shared DRAM, the probe's achievable
 * bandwidth drops - that dip over time is the side-channel trace.
 *
 * Usage:
 *   ./probe <mode: read|write|copy> <parallelism> <buffer_size_bytes>
 *           <duration_seconds> [warmup_iterations=8] [sample_gap_us=0]
 *
 * stdout (line-buffered, one CSV row per sample):
 *   start_us,end_us,bandwidth_gbps      (epoch microseconds via CLOCK_REALTIME)
 * warmup samples and the final statistics go to stderr, so stdout stays clean.
 *
 * Exits gracefully on SIGTERM/SIGINT (the experiment driver uses SIGTERM to
 * stop the probe once the victim has finished).
 */

#include <algorithm>
#include <chrono>
#include <csignal>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <iostream>
#include <vector>

#include "contention_generator.hpp"

namespace
{
  volatile std::sig_atomic_t g_stop = 0;

  void handle_signal(int)
  {
    g_stop = 1;
  }

  int64_t epoch_us()
  {
    return std::chrono::duration_cast<std::chrono::microseconds>(
               std::chrono::system_clock::now().time_since_epoch())
        .count();
  }
} // namespace

int main(int argc, char **argv)
{
  if (argc < 5 || argc > 7)
  {
    std::cerr << "Usage: " << argv[0]
              << " <mode: read|write|copy> <parallelism> <buffer_size_bytes> <duration_seconds>"
                 " [warmup_iterations=8] [sample_gap_us=0]"
              << std::endl;
    return 1;
  }

  covert_channel::contention_mode mode = covert_channel::contention_mode(argv[1]);
  std::size_t parallelism = strtoul(argv[2], nullptr, 0);
  std::size_t bufferSize = strtoul(argv[3], nullptr, 0);
  double durationSeconds = strtod(argv[4], nullptr);
  std::size_t warmupIterations = (argc > 5) ? strtoul(argv[5], nullptr, 0) : 8;
  long sampleGapUs = (argc > 6) ? strtol(argv[6], nullptr, 0) : 0;

  if (bufferSize == 0 || durationSeconds <= 0)
  {
    std::cerr << "Invalid arguments" << std::endl;
    return 1;
  }

  std::signal(SIGTERM, handle_signal);
  std::signal(SIGINT, handle_signal);

  // Line-buffered stdout so the driver can watch progress and nothing is lost
  // when we get SIGTERM'd mid-run.
  std::setvbuf(stdout, nullptr, _IOLBF, 0);

  covert_channel::contention_generator generator(parallelism, bufferSize);

  for (std::size_t i = 0; i < warmupIterations && !g_stop; i++)
  {
    std::cerr << "warmup " << generator.run(mode) << " GB/s" << std::endl;
  }

  std::cout << "start_us,end_us,bandwidth_gbps" << std::endl;

  std::vector<double> samples;
  const auto deadline = std::chrono::steady_clock::now() +
                        std::chrono::duration<double>(durationSeconds);

  while (!g_stop && std::chrono::steady_clock::now() < deadline)
  {
    int64_t startUs = epoch_us();
    double bandwidth = generator.run(mode);
    int64_t endUs = epoch_us();
    samples.push_back(bandwidth);
    std::cout << startUs << "," << endUs << "," << bandwidth << std::endl;

    if (sampleGapUs > 0)
    {
      // Optional idle gap between samples to control the sampling period.
      auto gapDeadline = std::chrono::steady_clock::now() +
                         std::chrono::microseconds(sampleGapUs);
      while (std::chrono::steady_clock::now() < gapDeadline)
      {
      }
    }
  }

  if (!samples.empty())
  {
    double mean = 0.0;
    for (double s : samples)
      mean += s;
    mean /= samples.size();
    double variance = 0.0;
    for (double s : samples)
      variance += (s - mean) * (s - mean);
    double stddev = std::sqrt(variance / samples.size());
    double minBw = *std::min_element(samples.begin(), samples.end());
    double maxBw = *std::max_element(samples.begin(), samples.end());
    std::cerr << "samples=" << samples.size() << " mean=" << mean << " min=" << minBw
              << " max=" << maxBw << " stddev=" << stddev << " GB/s" << std::endl;
  }

  return 0;
}
