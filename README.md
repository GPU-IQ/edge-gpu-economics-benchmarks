# Edge GPU Economics Benchmarks

Three benchmarks probing the economics of telco-provided edge GPU
capacity for a non-robotics workload class: continuous industrial
visual inspection (large-image-in, tiny-label-out, no action/control
loop). Companion to
[`physical-ai-benchmarks`](https://github.com/GPU-IQ/physical-ai-benchmarks),
which covers the robotics/VLA workload class. Built to the same rule as
that repo: every number here is either directly measured on real
hardware, or clearly labeled as a researched/external figure with its
source and date, or clearly labeled as a limitation/assumption. Nothing
is fabricated or rounded up to make a nicer-looking slide.

## Why this repo exists

[`physical-ai-benchmarks`](https://github.com/GPU-IQ/physical-ai-benchmarks)
built a correctness/latency/throughput benchmark for VLA robotics
inference. Three rounds of deep research built on top of that work found
that the "edge GPU for telco" case is narrower than it first looks:

- the latency case specifically for VLA/robotics control loops is weak
  (most robotics control loops don't need sub-50ms WAN round-trips, and
  where they do, the control loop runs on-device, not over any network)
- the data-sovereignty/security case mostly collapses under scrutiny,
  with one real exception (non-US-parent jurisdiction exposure)
- the strongest, best-evidenced case for edge GPU is economic and
  operational: hyperscaler pricing power and disclosed tiered capacity
  allocation, outage track records that exceed what a continuous
  operation can tolerate, and real manufacturer "data gravity" patterns
  (pre-filter locally, don't ship raw sensor data to the cloud)

That led to an 8-trait Ideal Customer Profile for telco edge GPU that is
**not robotics-specific**: a multi-site operator running continuous,
data-heavy, legacy-OT-entangled operations at a scale too small to
negotiate hyperscaler priority but too large and uptime-sensitive to
tolerate cloud unpredictability. This repo builds the three benchmarks
that profile implies, against a second workload type, to test whether
the economic case holds beyond robotics specifically.

## A note on the dataset choice

The obvious choice for an industrial visual-inspection workload is
**MVTec AD**, the standard public benchmark dataset for this task. It
was deliberately **not used here**: MVTec AD's license is CC BY-NC-SA
4.0, and MVTec's own dataset page states plainly that commercial use is
not allowed without contacting them directly. This repo's stated purpose
is a commercial pitch (positioning GPU IQ to telcos and to Black Forest
Labs Robotics), not academic research, so using MVTec AD here would be
exactly the kind of license violation this project's own "no bullshit"
standard exists to catch.

Instead, `scripts/inspection_workload.py` generates **synthetic**
camera frames on the fly (clearly labeled as such in every output file)
and runs them through a genuinely pretrained, permissively-licensed
model (`torchvision`'s ResNet50, ImageNet weights, BSD license) used as
a feature-distance anomaly scorer -- a standard, well-established
technique, not a novel detector. The three benchmarks in this repo
measure *system* properties -- latency, throughput, bytes-in vs.
bytes-out -- which depend on realistic image size and genuine inference
cost, not on the images being real defect photographs. They do **not**
measure defect-detection accuracy, and make no claim to.

## What's here

| Script | Benchmark | What it measures |
|---|---|---|
| `scripts/inspection_workload.py` | Workload foundation | Real single-stream throughput and latency of the anomaly-scoring model on one RTX PRO 6000 Blackwell GPU, plus raw/JPEG/output byte counts per frame |
| `scripts/breakeven_and_egress_calculator.py` | #1 Fleet-density break-even, #5 Data-reduction/egress-savings | Utilization % above which owning the GPU beats renting it on AWS on-demand; real cloud egress cost avoided by filtering locally vs. streaming full video |
| `scripts/latency_server.py` + `scripts/latency_client.py` | #3 One-way latency profiler (WiFi/broadband only) | Real round-trip latency over a real network path between a client machine and the GPU host, decomposed into network overhead vs. server-measured processing time. **See the correction below -- the original run's methodology mismeasured this.** |
| `scripts/latency_sliding_scale.py` | #3, corrected | A sliding scale of network latency by real physical distance: a computed physics floor, two real no-tunnel measurements (same-metro and cross-country), the original SSH-tunneled figure relabeled as a test-harness artifact, and one explicitly modeled (not measured) dedicated-MEC-backhaul estimate |
| `scripts/latency_maiaedge_validation.py` | #3, planned real validation | **Not yet run.** Written ahead of hardware landing (a MaiaEdge PBC 124-C + PBC 2000 pair) to turn the modeled dedicated-backhaul estimate into a real, falsifiable measurement -- same physical medium, same source machine, private SD-Ethernet routing vs. public-internet routing, isolating the one variable that matters |

See `docs/methodology.md` for exact run conditions, and `results/` for
the raw JSON output of every run.

## What this repo does NOT claim

- No enterprise discount is applied to the $0.09/GB egress rate.
  A follow-up deep-research pass found no credible source disclosing an
  actual negotiated commercial egress discount -- see
  `docs/methodology.md`'s benchmark #5 section for the full finding.
  Benchmark #5 computes two scenarios explicitly: edge-to-single-region
  (pure internet egress) and a hybrid scenario with cross-region DR
  replication stacked on top, since that's a very common real pattern
  the simpler scenario alone would miss.
- No cellular/5G numbers are real here. Per explicit scope decision,
  this pass is WiFi/broadband only. Any cellular/5G figures referenced
  elsewhere would need to come from `netem`-emulated profiles, clearly
  labeled as emulated, not measured -- none have been produced yet.
- **Correction:** the original one-way latency profiler's published
  89ms "network overhead" figure was mostly a measurement of its own
  test harness (SSH tunnel protocol overhead), not of network distance.
  A follow-up diagnostic found the real no-tunnel latency on the same
  physical path is 18-28ms. See `docs/methodology.md`'s "Correction"
  section for the full finding and the corrected sliding-scale table.
  The original figure is kept in the repo, relabeled, rather than
  deleted.
- The "dedicated telco MEC backhaul" latency tier (the few-miles,
  sub-10ms case) is a **modeled estimate, not a measurement** -- no real
  dedicated (non-consumer-ISP) link was available to test against.
  Stated as a gap, not papered over.
- The break-even calculator prices only the bare GPU (hardware
  amortization + power), not a full system TCO (chassis, networking,
  labor, facility overhead beyond electricity). See
  `docs/methodology.md` for why this makes the edge-ownership case look
  more favorable than a full TCO model would.
- The one-way latency profiler measures round-trip time decomposed by a
  server-reported processing time, not a true NTP/PTP-synced one-way
  upload/download split. That would require clock-synced machines, not
  set up in this pass.
- The anomaly-scoring model's detection accuracy is not evaluated or
  claimed. These benchmarks are about system economics, not model
  quality.
