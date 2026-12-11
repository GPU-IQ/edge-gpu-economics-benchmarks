# Methodology & run conditions

## Hardware

All GPU-side measurements ran on `charter-bench`, 2x NVIDIA RTX PRO 6000
Blackwell (97,887 MiB each), inside the same Docker container
(`gpuiq-vlm-benchmark-dev-ncu`) used for the `physical-ai-benchmarks`
work, using GPU 0 unless noted. Confirmed free (0% util, 0 MiB used) on
both GPUs immediately before each run; one stray orphaned vLLM process
from a prior, already-completed benchmark run was found holding 47.8GB
on GPU 1 and killed before this work began (`sudo kill -15 358642`,
confirmed freed).

## Workload (`inspection_workload.py`)

- Model: `torchvision.models.resnet50`, `IMAGENET1K_V2` weights, `fc`
  layer replaced with `Identity()` to use as a 2048-dim feature
  extractor. BSD-licensed, genuinely pretrained, genuinely run on GPU --
  nothing about the model itself is synthetic.
- Input: synthetic 1920x1080 frames, `numpy` Gaussian noise fields
  (`loc=128, scale=12`), with ~5% of frames getting an injected
  higher-contrast patch (`loc=40, scale=20`, random 30-90px size and
  position) standing in for a defect region. 1920x1080 chosen as a
  realistic industrial machine-vision camera resolution.
- Anomaly threshold: **self-calibrated**, not an arbitrary constant --
  computed as mean + 3*std of leave-one-out embedding distances across a
  32-frame bank of known-normal synthetic frames.
- Timing: frames are pre-generated before the timed loop. An earlier
  version of this script timed frame generation inside the loop and
  produced a misleadingly low 12.4 req/s throughput figure, dominated by
  this benchmark's own synthetic-data-generation cost rather than real
  model-serving cost -- caught and fixed before any numbers were used
  anywhere else in this repo. See the corrected run below.
- Run (2026-12-11, GPU 0, 300 requests, synchronous single-stream, no
  batching/concurrency):
  - throughput: **154.13 req/s**
  - p50 / p95 / p99 latency: **6.46ms / 6.52ms / 6.60ms** (tight
    distribution -- expected for a synchronous single-stream run with no
    queuing)
  - raw uncompressed bytes/frame: 6,220,800 (1920x1080x3)
  - JPEG-compressed bytes/frame (quality 85): ~536,809
  - output JSON record bytes/frame: ~51.4
  - data-reduction ratio vs. realistic JPEG stream: **10,434x**
  - data-reduction ratio vs. raw uncompressed sensor bytes: 120,917x
    (reported for transparency; NOT the headline number, since no real
    camera streams uncompressed RGB)
  - Raw per-run output: `results/` (see repo for the exact JSON file)

## Benchmark #1: fleet-density utilization break-even

Compares renting one H100-class GPU on AWS on-demand against owning one
RTX PRO 6000 Blackwell-class GPU, as a function of sustained
utilization %.

**Edge cost model (deliberately narrow — GPU only):**
- Hardware: $13,250, amortized over 4 years. This is the NVIDIA
  Marketplace price for the RTX PRO 6000 Blackwell **Workstation**
  Edition (up from an $8,565 launch price less than a year earlier -- a
  55% increase), used as a proxy because the **Server** Edition (the
  part actually racked for this kind of workload) has no confirmed
  public price as of this research pass (NVIDIA's own page only offers
  a notify-me signup). This likely **understates** real edge hardware
  cost, since server-class parts typically carry a premium over
  workstation parts -- flagged, not hidden.
- Power: 450W sustained (mid-point of this project's own `nvidia-smi`
  readings under inference load across the `physical-ai-benchmarks`
  and this repo's work), at a 1.3x facility/cooling overhead multiplier
  (typical enterprise, not hyperscaler-grade efficiency), at $0.14/kWh
  (approximate US industrial average).
- Result: **$0.46/GPU-hour** all-in.

**Cloud cost model:**
- AWS H100 on-demand: $6.88/GPU-hour (most-corroborated figure across
  several pricing-aggregator sources as of 2026-12-11, derived from
  p5.48xlarge at $55.04/hr / 8 GPUs). Sources disagreed sharply --
  figures found ranged from $3.93 to $12.30/GPU-hour depending on
  region, date, and whether a figure predated AWS's June 2025 P5 price
  cut. The full range is carried through as a sensitivity band, not
  discarded in favor of a single falsely precise number.
- AWS H100 Capacity Block (reserved/prepaid): $5.97/GPU-hour, but
  requires a multi-year commitment with no cancellation -- itself one of
  the hyperscaler shortcomings the earlier research pass found, so the
  lower price is not reported without that caveat.

**Result: crossover utilization ≈ 6.7%** (range 3.7-11.7% across the
on-demand price disagreement; ≈7.7% against reserved pricing). Above
that sustained utilization, owning beats renting.

**Important limitation, stated directly rather than left implicit:**
this ~7% crossover is far lower than the 22-80% range found in the
earlier research pass's vendor TCO models (e.g. Lenovo's own published
figures). That's because this calculation prices *only* the bare GPU
(hardware + power) -- it omits server chassis/CPU/RAM/networking,
admin and support labor, facility overhead beyond electricity, and
redundancy/failover cost, all of which raise the real edge cost per
hour and would push the true crossover utilization meaningfully higher,
likely into that 22-80% range. This is reported as a deliberately
narrow GPU-only comparison, not a full system TCO, specifically so it
is not mistaken for one in a pitch conversation.

## Benchmark #5: data-reduction / egress-savings

Uses the measured per-frame byte counts above, plus AWS's
most-corroborated internet-egress pricing ($0.09/GB for the first
10TB/month, first 100GB/month free -- corroborated across multiple
independent pricing sources as of 2026-12-11), to compute the dollar
cost of streaming full JPEG-compressed video to the cloud vs. filtering
locally and sending only the tiny output record.

Worked example (5 fps, 16 hours/day, one site): streaming full JPEG
video costs **$417.41/month** in egress alone; filtering locally first
costs **$0.03/month**. Across a 20-site fleet, filtering locally saves
**$8,347.65/month** in egress charges alone -- before counting anything
else (cloud compute cost for running inference centrally, storage,
etc.).

## Benchmark #3: one-way latency profiler (WiFi/broadband only)

Per explicit scope decision, this pass covers WiFi/broadband only; no
cellular/5G numbers are claimed as measured anywhere in this repo.

- Server: `latency_server.py`, same model/threshold logic as
  `inspection_workload.py`, running inside the GPU container, bound to
  `0.0.0.0:8765`.
- Network path actually used: this machine (the researcher's local
  machine) -> SSH local port-forward (`ssh -L 8765:<container
  IP>:8765 charter-bench`) -> `charter-bench` host -> Docker bridge
  network -> container. This is a **real network path over the public
  internet to a remote host**, not localhost loopback -- but it is
  tunneled through SSH, which adds protocol overhead (encryption,
  TCP-over-TCP) that a raw HTTP deployment in a real telco edge
  configuration would not have. The measured numbers below are
  therefore a **conservative (upper-bound) estimate** of real network
  latency on this path, not a lower bound.
- Decomposition method: client measures wall-clock round-trip time;
  server returns its own measured processing time in the response body;
  `network_overhead = RTT - server_processing_time`. This is **not** a
  true one-way upload/download split -- that requires NTP/PTP
  clock-synchronized client and server machines (the PEERNet
  methodology cited in the earlier research pass), which this pass does
  not set up. What's real here is the RTT itself and the subtraction of
  a genuinely server-measured processing time, not an assumed one.
- Run (2026-12-11, 100 requests):
  - p50 / p95 / p99 RTT: **105.26ms / 128.88ms / 162.49ms**
  - p50 / p95 estimated network overhead: **89.37ms / 113.20ms**
- Context: this is dramatically higher than the model's own ~6.5ms p50
  inference time (above) -- almost all of the round-trip time here is
  network/protocol overhead (SSH tunnel + public internet path to the
  specific remote host used), not GPU compute. Do not read this as "the
  network adds 90ms on any WiFi/broadband path" -- it is specific to
  this exact path and tunnel method, and is explicitly flagged as an
  upper bound, not a general figure.
