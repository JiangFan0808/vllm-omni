# PR #12229 · CPU video response encoding evidence

Source [9f58214](https://github.com/vllm-project/vllm-omni/pull/12229/commits/9f5821411246a5f641e9198f93a7ffc18359b784). No production files changed on this evidence branch.

Windows, Ryzen 9 8945HX (32 logical CPUs), Python 3.13.14, NumPy 2.5.3, PyAV 16.1.0. Shared laptop, no CPU pinning. Full direct-planar _encode_video_bytes call from in-memory RGB + float audio through MP4 bytes. Includes frame preparation, conversion, x264, AAC, flush and mux. Excludes synthesis, file I/O, decode checks, inference, server, network and MiniMax-H3 worker pre-encoding. No accelerator used.

The harness verifies the Git blob IDs of both full modules before loading them. It stubs unused model, HTTP, image, logging and import dependencies. It checks the opt-in flag at the mux boundary and overrides only parallel_audio per request. Same revision, same input, same options. Eight converter workers per request slot, default codec options. Warm converters are reused. One warmup per mode (pair -1), then 20 alternating AB/BA pairs per row. No outlier removal. Percentiles use NumPy linear interpolation over request times. Concurrency 2 submits two calls together to a pool, 40 measured calls per mode. Batch wall time includes dispatch and waiting for both calls. This is bounded contention, not sustained server traffic.

| Seconds | Concurrent | Serial P50 / P95 ms | Parallel P50 / P95 ms | P50 reduction | Faster parallel batches |
|---|---:|---:|---:|---:|---:|
|5|1|416.73 / 599.87|266.71 / 291.37|36.00%|20/20|
|10|1|758.04 / 800.89|507.46 / 530.51|33.06%|20/20|
|15|1|1126.89 / 1188.03|769.48 / 784.17|31.72%|20/20|
|5|2|468.26 / 663.12|293.38 / 438.42|37.35%|19/20|

The moving square over a gradient is easy for x264 to compress. This increases the fraction of work that AAC overlap can hide. These timings are workload-specific. At concurrency 2, the maximum batch wall time was **1072.50 ms serial** (pair 9) and **526.78 ms parallel** (pair 6), using `batch_ms` in [raw.json](raw.json). Only the serial batch exceeded one second. P95 is descriptive given the small sample.

**Regression on random RGB:** In the second run, parallel P50 rose from 2808.95 to 3469.30 ms. Parallel won only 4 of 10 pairs. See [both runs](#high-entropy-sensitivity-check) below.

## Artifacts and reproduction

- Six playable H.264/AAC MP4s from warmup and six corresponding decoded PCM WAVs. For each duration every measured result and warmup matched the saved bytes. Git deduplicates identical pairs. Decoded WAVs can include AAC padding. Compare serial with parallel, not lossy AAC with input PCM.
- inputs.zip contains the source stereo WAVs. Video is generated deterministically at 640x360, 24 fps. Audio is 32 kHz stereo test tones.
- raw.json contains chronological timings in ms, match flags, SHA-256 and PyAV decode hashes. FFmpeg 7.1 separately decoded both outputs and confirmed equal RGB24 hashes and PCM WAV bytes.
- From the evidence checkout with numpy==2.5.3, av==16.1.0 and ffmpeg on PATH, unzip evidence/inputs.zip inside evidence/ and run `python evidence/check.py` first to verify saved samples and summarize the saved measurements. Then `python evidence/run.py` and `python evidence/check.py` to regenerate. Use a scratch checkout as the scripts overwrite results. Extract inputs.zip first for check.py, or use run.py to generate inputs.
- Current head isolated Windows regression run, tests/diffusion/utils/test_chunked_mp4.py, 27 passed, eager-session [True] deselected because PyTorch was unavailable. Stubbed vllm.logger and chunked_video session import. Benchmark parity helper had 0 mismatches in 30 randomized trials. This does not cover Linux CPython 3.12, full integration or CI.

## High-entropy sensitivity check

Run `python evidence/noise.py` for a 5 s random RGB input using the PR benchmark's seed, dimensions and float test tones, explicitly sampled at 32 kHz. The same direct-planar path produced identical digests across modes. Timings and hashes only for this secondary workload. The large random outputs were not retained.

- noise-busy.json is the initial 6 pairs (same script with range(-1,6)), overlapping artifact handling. Serial vs parallel medians 2014 vs 1484 ms, 5/6 parallel wins.
- noise.json is a second 10-pair run. Medians 2809 vs 3469 ms, 4/10 parallel wins. The median paired difference (serial minus parallel) was -156 ms. Individual measurements ranged from 1.4 to 5.8 s with substantial runtime drift.

There is no consistent demonstrated speedup on noise. These runs do not validate the old percentages or establish performance on model outputs. A controlled host and representative clips would be needed for generalization.
