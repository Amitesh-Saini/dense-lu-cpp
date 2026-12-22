# Experiments

Each prediction is written before the run and is not edited afterwards.

---

## Experiment 1: Single-core memory bandwidth (STREAM)

**Date:** 2026-12-21
**Code version:** `v0-baseline`

### Problem

My unblocked LU runs at about 7.2 GFLOP/s at n = 2048, around 14% of one
core's theoretical peak (51.2 GFLOP/s). I don't yet know whether it is limited
by how fast the core does math or by how fast data arrives from RAM.

### Question

How fast can one M1 performance core move data to and from RAM?

### Why it matters

The trailing update `a_ij -= m * a_kj` does 2 flops and moves about 16 bytes
per element, or 8 bytes per flop. For a matrix too big for cache:

    max GFLOP/s ≈ bandwidth (GB/s) / 8

If this limit is close to 7.2, the loop is waiting for data, and blocking
should come before SIMD.

### Assumptions

| Assumption | Value | Source |
|---|---|---|
| L1 data cache, performance core | 128 KB | measured (`sysctl`) |
| L2 cache, shared by 4 performance cores | 12 MB | measured (`sysctl`) |
| System-level cache | 8 or 16 MB | looked up, sources disagree |
| Peak bandwidth, whole chip | 68.25 GB/s | looked up (AnandTech) |
| Peak math, one performance core | 51.2 GFLOP/s | looked up (University of Jena) |
| Data moved by the LU update | 8 bytes per flop | counted from the code, not measured |
| STREAM runs on a performance core | yes | assumed, not checked |

### Prediction 1

**Slightly under 17 GB/s.**

The chip's peak is 68.25 GB/s. The 4 performance cores do the heavy work, so I
split it evenly: 68.25 / 4 ≈ 17.06 GB/s. The Air has no fan, so heat should
bring it a little lower.

**Main assumption:** each core gets a fixed quarter of the bandwidth, even when
the other cores are idle.

### Check against existing data

- LU limit if bandwidth is 17 GB/s: about 2.13 GFLOP/s
- Measured LU speed at n = 2048: about 7.2 GFLOP/s
- Do these agree? No. The LU ran over 3x faster than this limit allows, so one
  core must get more than a quarter of the bandwidth.

Cache does not explain the gap. The part of the factorization that fits in L2
is only about 23% of the work. The other 77% at 2.13 GFLOP/s would take about
2 seconds, but the whole run took 0.8 seconds.

### Prediction 2

**About 55 GB/s.**

My LU runs at 7.2 GFLOP/s and needs about 8 bytes per operation, so it must be
getting about 7.2 x 8 = 57.6 GB/s. I went slightly lower because part of the
work fits in cache and probably runs faster than the RAM part.

**What changed:** Prediction 1 assumed each core gets a fixed quarter of the
bandwidth. My LU data suggests one core can use most of it when the others are
idle.

### Setup

- Machine: MacBook Air, Late 2020, Apple M1, 8 GB
- Benchmark: STREAM (John McCalpin), 1 thread
- Array size: 20,000,000 doubles (160 MB per array, 480 MB total)
- Compiler and flags: AppleClang, `-O3 -DSTREAM_ARRAY_SIZE=20000000 -DNTIMES=20`
- Repetitions: 20 per run, 3 runs, 30 seconds apart
- Power: plugged in, Low Power Mode off
- Other programs: closed, including Docker Desktop

### Result

Best rate from each run, in GB/s:

| Kernel | Run 1 | Run 2 | Run 3 |
|---|---|---|---|
| Copy | | | |
| Scale | | | |
| Add | | | |
| Triad | | | |

### Explanation

___

### What this means for the LU

___