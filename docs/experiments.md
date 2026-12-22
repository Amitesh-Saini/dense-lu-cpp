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
| Copy | 61.02 | 61.05 | 60.93 |
| Scale | 59.54 | 59.48 | 59.54 |
| Add | 58.60 | 58.55 | 58.63 |
| Triad | 58.61 | 58.59 | 58.62 |

### Explanation

Prediction 1 was wrong as I assumed that the bandwidth would be evenly distributed across all 4 performence cores. In reality 1 core has much higher bandwidth of about 86% of the theoretical maximum when the other cores are idle. 

Prediction 2 was closer as it was based off a real measurement. My LU ran at 7.2 GFLOP/s at n = 2048 and then multiplying that by 8 bytes per FLOP giving 57.6 GB/s. I rounded down to 55, and STREAM measured 58.6. This only worked because the LU is limited by RAM at that size. When the matrix fits in cache, the same calculation does not measure RAM bandwidth.
___

### What this means for the LU

Two things limit the LU: How fast data moves between RAM and the core and how many FLOPs the core can do per second.

At n = 2048, the limit is RAM. STREAM measured 58.6 GB/s, and at 8 bytes per FLOP that allows about 7.3 GFLOP/s. My LU reaches 7.2. One core is already using about 86% of the chip's peak bandwidth, so there is little left to gain there. Meanwhile it uses only 14% of its peak math (51.2 GFLOP/s).

1. Blocked LU: does many updates on the same entries while they are in cache (temporal locality), so it needs far fewer trips to RAM.
2. SIMD: does more math per instruction, so one core gets closer to 51.2.
3. OpenMP: splits the work across the 4 performance cores. This comes last, because extra cores would only compete for the same RAM bandwidth today.

**Prediction for blocked LU without SIMD:** about 9 GFLOP/s at n = 2048, with
the best block size around 64.

With RAM no longer the limit, the speed should be close to what the same loop reaches when the matrix fits in cache (8.9 at n = 512 and n = 1024). Those sizes mostly use L2, so working from L1 may be slightly faster.

The full 2048 x 2048 matrix still lives in RAM, and pieces of it move through cache. The difference is that a 64 x 64 block stays in L1 and is reused, so each piece gets 64 updates per trip to RAM instead of 1. Blocks that are too small still go to RAM too often, and blocks that are too big don't fit in L1.

___