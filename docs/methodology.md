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
  Edition, per [Tom's Hardware](https://www.tomshardware.com/pc-components/gpus/nvidia-raises-rtx-pro-6000-blackwell-gpu-pricing-to-usd13-250-55-percent-increase-over-msrp-in-a-years-time)
  (up from an $8,565 launch price less than a year earlier -- a
  55% increase), used as a proxy because the **Server** Edition (the
  part actually racked for this kind of workload) has no confirmed
  public price as of this research pass (NVIDIA's own page only offers
  a notify-me signup). This likely **understates** real edge hardware
  cost, since server-class parts typically carry a premium over
  workstation parts -- flagged, not hidden. **Unresolved uncertainty
  found 2026-12-11:** a direct fetch of NVIDIA's own marketplace page
  timed out, and some 2026 reporting suggests NVIDIA may have raised
  this further to ~$16,000 since $13,250 was recorded -- not
  independently confirmed either way. If true, this proxy understates
  current cost even more.
- Power: **105W, a real measured peak, corrected 2026-12-11** (previously
  450W, described as "mid-point of this project's own nvidia-smi
  readings" -- that description was false; no such readings existed
  anywhere in this project before this correction, making the original
  450W an unverified guess, not a measurement. A real power capture
  -- polling `nvidia-smi` during an actual `inspection_workload.py` run
  -- found: true idle ~29W, "model loaded, idle between synchronous
  single-stream requests" ~80-84W, and active compute peaking at
  ~92-105W. 105W is used as the conservative real ceiling for this
  specific workload. This figure is workload-specific to a lightweight,
  unbatched, single-stream inference workload -- a heavier production
  workload (larger batches, higher concurrency, video codec stages)
  would plausibly draw meaningfully more, and that ceiling has not been
  measured.), at a 1.3x facility/cooling overhead multiplier (typical
  enterprise, not hyperscaler-grade efficiency), at **$0.0952/kWh,
  corrected 2026-12-11** (previously $0.14/kWh, labeled "approximate US
  industrial average" with no citation anywhere -- a ~47% overstatement.
  CONFIRMED by direct fetch of [EIA's own table](https://www.eia.gov/electricity/monthly/epm_table_grapher.php?t=epmt_5_6_a),
  U.S. total industrial average, September 2026 preliminary = 9.52
  cents/kWh).
- Result: **$0.391/GPU-hour** all-in (previously $0.46/GPU-hour under
  the uncorrected 450W assumption, then $0.397/GPU-hour after the power
  correction alone, now $0.391/GPU-hour after the electricity-rate
  correction too).

**Why this correction is reported even though it makes edge look
*more* favorable, not less:** every other correction in this project so
far (the egress-discount research, the SSH-latency diagnosis) happened
to push a number toward being *less* favorable to the edge-GPU thesis.
This one pushes the opposite direction -- a lower, more accurate power
figure lowers the edge cost per hour, which lowers the crossover
utilization further. That asymmetry is exactly why it needed to be
checked rather than left alone: a standard that only audits numbers
favorable to its own conclusion isn't a standard, and this project's
credibility rests on catching errors regardless of which direction
they point.

**Cloud cost model:**
- AWS H100 on-demand: $6.88/GPU-hour, derived from p5.48xlarge at
  $55.04/hr / 8 GPUs. **Not independently confirmed on AWS's own
  pricing page** (aws.amazon.com/ec2/pricing/on-demand/ renders its
  rate table client-side, not in static HTML a fetch tool can read) --
  corroborated instead by multiple independent third-party trackers
  ([doit.com](https://www.doit.com/compute/spot/us-east-1/p5.48xlarge),
  [instances.vantage.sh](https://instances.vantage.sh/aws/ec2/p5.48xlarge)),
  all agreeing on $55.04/hr as of 2026-12-11. Other sources ranged
  $3.93-$12.30/GPU-hour depending on region, date, and whether a figure
  predated AWS's June 2025 P5 price cut. The full range is carried
  through as a sensitivity band, not discarded in favor of a single
  falsely precise number.
- AWS H100 Capacity Block (reserved/prepaid): **$5.970/GPU-hour,
  CONFIRMED** by direct fetch of AWS's own page,
  [aws.amazon.com/ec2/capacityblocks/pricing](https://aws.amazon.com/ec2/capacityblocks/pricing),
  2026-12-11 ($47.757/instance-hour / 8 GPUs = $5.970/GPU-hour exactly,
  for p5.48xlarge in US East, N. Virginia). Requires a multi-year
  commitment with no cancellation -- itself one of the hyperscaler
  shortcomings the earlier research pass found, so the lower price is
  not reported without that caveat.

**Result: crossover utilization ≈ 5.7%** (range 3.2-10.0% across the
on-demand price disagreement; ≈6.6% against reserved pricing) --
updated from ≈6.7% (power-draw correction alone) now that the
electricity-rate correction above is also applied. Above that
sustained utilization, owning beats renting.

**Important limitation, stated directly rather than left implicit:**
this ~6% crossover is far lower than the 22-80% range found in the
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

Uses the measured per-frame byte counts above, plus AWS's internet-egress
pricing ($0.09/GB for the first 10TB/month, first 100GB/month free --
**CONFIRMED by direct fetch of AWS's own page,
[aws.amazon.com/vpc/pricing/](https://aws.amazon.com/vpc/pricing/),
2026-12-11**, quoted directly in AWS's own NAT Gateway pricing example:
"the Data Transfer Out to Internet rate set at $0.09 per GB"), to
compute the dollar cost of streaming full JPEG-compressed video to the
cloud vs. filtering locally and sending only the tiny output record.

**No enterprise discount is applied to the $0.09/GB rate anywhere in
this benchmark.** A follow-up deep-research pass ("Enterprise cloud
egress discount reality," 2026-12-11, see `/research/reports/` in this
project's research workspace) looked specifically for a credible,
named source disclosing a real negotiated commercial-enterprise egress
discount, since large enterprises are commonly assumed to get one. It
found none: the 20-70% discount figures that circulate in procurement
blogs trace almost entirely to one unverified SEO/content-marketing
site with internally contradictory numbers, and committed-use discount
programs on all three hyperscalers structurally exclude or carve out
egress from their standard compute/storage discount terms (confirmed
directly in Google Cloud's own published SKU-exclusions page). The only
real, named, checkable egress concessions found (AWS's Global Data
Egress Waiver, Azure's EES waiver) are education-sector programs capped
at 15% of monthly bill -- not a commercial-enterprise precedent. $0.09/GB
is therefore used throughout as the honest list-price anchor, not a
quietly discounted number, and it is also market-representative rather
than an AWS-specific cherry-pick (Azure lists ~$0.087/GB, GCP
~$0.085-0.12/GB for comparable tiers).

That same research pass found a better-evidenced argument than a
discount guess: telco wholesale bandwidth cost basis (TeleGeography's
non-partisan wholesale IP transit pricing) runs roughly two to three
orders of magnitude below hyperscaler list egress pricing, and edge
processing's own data-volume reduction is a larger effect still
(roughly four to five orders of magnitude in one industry-analyst
illustrative example). Both of those are structural facts about where
the bytes go and what it costs to move them, not a contested percentage
any informed buyer could challenge on the spot -- which is why this
benchmark leans on data-reduction ratios and cost-basis comparisons
rather than a negotiated-rate assumption.

### Two deployment scenarios, not one

Internet egress ($0.09/GB) is the right rate for a telco edge site
(which sits outside any hyperscaler's own network) sending data to a
single cloud region. It is **not** the only real-world pattern, and a
common one it misses entirely is cross-region replication for
disaster recovery or compliance -- independent of whether the data
originated at the edge or was cloud-native to begin with. This
benchmark computes both explicitly, rather than presenting only the
simpler, more favorable-looking case:

- **Scenario A -- edge to a single region.** Pure internet egress, no
  replication. Worked example (5 fps, 16 hours/day, one site):
  streaming full JPEG video costs **$417.41/month**; filtering locally
  first costs **$0.03/month**. Across a 20-site fleet, filtering
  locally saves **$8,347.65/month**.
- **Scenario B -- hybrid with a DR/secondary-region replica.** The same
  edge site sends data to a primary region (internet egress, $0.09/GB),
  and that primary region also replicates the same data to a secondary
  region (cross-region, ~$0.02/GB, stacked on top) -- a very common
  enterprise DR/compliance pattern. Same worked example: streaming full
  JPEG video costs **$510.17/month**; filtering locally first costs
  **$0.04/month**. Across a 20-site fleet, filtering locally saves
  **$10,202.60/month** -- larger in absolute dollars than Scenario A,
  because the cross-region leg scales with the same byte-volume gap
  filtering already created. The *proportional* case for filtering is
  identical in both scenarios -- filtering reduces bytes before either
  leg of the hybrid path ever runs.

Cross-region transfer (~$0.02/GB) is a distinct AWS line item from
internet egress and from cross-AZ transfer (~$0.01/GB, not modeled
here since it applies to traffic between Availability Zones *within*
one region and isn't a pattern this benchmark's edge-to-cloud scenario
produces). Most published cloud TCO comparisons omit cross-region
replication costs entirely; this benchmark includes it explicitly as
Scenario B so the egress-savings case isn't presented only in its
simplest, most favorable form.

## Benchmark #3: one-way latency profiler (wired broadband only, corrected label)

Per explicit scope decision, this pass covers WiFi/broadband; no
cellular/5G numbers are claimed as measured anywhere in this repo.
**Correction, 2026-12-11:** the "WiFi" half of that label was never
actually true. A direct check (Windows `Get-NetAdapter`) found the
researcher's machine was on wired Ethernet (Realtek 2.5GbE) for every
measurement in this benchmark, not WiFi. This repo has only ever tested
wired broadband -- WiFi has not been tested, only assumed to be covered
by a label that didn't match what ran. Retitled above rather than
silently fixed.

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

### Correction: the 89ms figure above is mostly a test-harness artifact, not a distance measurement

A follow-up diagnostic (2026-12-11, `scripts/latency_sliding_scale.py`)
found that the figure above was dominated by something other than
network distance. Raw TCP connect timing to the same host, on the same
physical path, with **no SSH tunnel and no payload**, measured
**11.75-34.35ms (p50 24.61ms, n=30)** -- not 89-105ms. **Every raw
sample is saved to `results/raw_tcp_connect_results.json`, measured by
`scripts/raw_tcp_connect_test.py`** -- an earlier version of this
correction cited an 18-28ms range from an un-persisted command run
during analysis; it was real (the re-measured numbers land in the same
ballpark) but not independently checkable, which is why it was
re-measured and saved rather than left as a remembered figure.

**A second, more precise diagnostic then split the remaining gap into
two genuinely different things, not one.** Re-running the SSH-tunneled
request with a trivial 629-byte payload (instead of the realistic
~536KB JPEG frame) gave **54.11ms p50** -- already well above the
24.61ms no-tunnel baseline p50, confirming real SSH-tunnel protocol
overhead (fresh channel negotiation per connection) of roughly
**~30ms** (54.11ms minus the 24.61ms p50 no-tunnel baseline; using the
full min/max range instead gives ~20-42ms), which is a property of how
a researcher reached a private
dev box, not of the network or of any real production deployment. No
production system serves inference traffic through an SSH tunnel; a
real deployment would use a direct TLS endpoint or a telco's own
private network path, neither of which resembles what was measured.

But the realistic full-payload run (536,602 bytes) measured **99.50ms
p50** -- **45ms more than the tiny-payload run on the identical tunnel
and server**. That additional 45ms is NOT an SSH artifact: it's real
payload-transfer time for a ~536KB upload, a cost that exists on *any*
architecture moving that much data over a comparably constrained
uplink, tunnel or not. This is stated directly, correcting an earlier,
too-broad version of this finding that attributed the whole gap to the
tunnel -- roughly half of it is a genuine, non-tunnel-specific
bandwidth cost, and conflating the two would have been exactly the
kind of measurement error this project's own standards exist to catch.

The practical implication: this isn't a new problem competing with
benchmark #5's data-reduction argument -- it's the same conclusion
reached from the latency side. If a camera uploads a full-resolution
frame over a WAN link, that ~45ms (or worse, on a slower uplink) is
real and persists regardless of where the compute sits. What removes
it is filtering at the point of capture -- a short, high-bandwidth
local link from camera to GPU, with only the tiny output record ever
crossing the constrained uplink -- which is exactly what benchmark #5
already measures as a ~10,434x byte-volume reduction.

The corrected picture, built as an explicit sliding scale by real
distance rather than one number (full detail and reasoning in
`scripts/latency_sliding_scale.py` and
`results/latency_sliding_scale_results.json`):

| Tier | Distance | Status | RTT |
|---|---|---|---|
| Physics floor, same-metro | 74.8km / 46.4mi | computed (hard lower bound) | 0.745ms |
| Real same-metro, consumer ISP | 74.8km / 46.4mi | **measured, no tunnel, n=30** -- raw samples in `results/raw_tcp_connect_results.json` | 11.75-34.35ms (p50 24.61ms) |
| SSH-tunneled test-harness artifact | 74.8km / 46.4mi | measured, but of the wrong thing -- see above | 105.26ms p50 |
| Modeled dedicated **wired** edge backhaul (MaiaEdge scenario) | a few miles (typical siting) | **modeled, not measured** -- no real dedicated link was available to test | ~2-5ms (estimate, shown with its reasoning, not asserted as fact) |
| Real published private **5G radio-access** edge | a few miles (typical cell-to-MEC siting) | **cited from third-party published measurements** -- see note below | 11.36-20.4ms (field/lab), max 33.1ms observed |
| Physics floor, cross-country | 3613.2km / 2243.8mi | computed (hard lower bound) | 35.98ms |
| Real cross-country, public internet | 3613.2km / 2243.8mi | **measured, no tunnel, n=30, real AWS us-east-1 endpoint** -- raw samples in `results/raw_tcp_connect_results.json` | 71.08-93.87ms (p50 84.15ms) |

**On the 5G radio-access row, added 2026-12-11:** most telco-MEC pitches
mean a device reaching a nearby edge site over 5G radio, not wired
fiber -- and radio access has its own latency floor independent of
distance (scheduling intervals, TTI boundaries, HARQ retransmission),
so the "physics floor + small margin" reasoning used for the wired row
above does not apply to it. Real published figures: Helmut-Schmidt
University, Hamburg ([firecell.io](https://firecell.io/latency-benchmarks-private-5g-networks/),
Jul 2024, **real field trial**, private 5G standalone network,
industrial PLC use case, 20-hour test) measured 20.4ms average RTT;
Toshiba Europe, Bristol (2024, **lab test**, confirmed O-RAN 5G SA)
measured 11.36ms average / 33.1ms max. These are cited from
third-party sources, not re-verified by this project. **The
field-trial figure (20.4ms) is comparable to or worse than this
project's own measured same-metro wired consumer-ISP RTT (11.75-34.35ms,
p50 24.61ms) -- a genuinely private, dedicated 5G link does not
obviously beat ordinary wired broadband at the same distance.**
Separately, Song et al. 2025
([essex.ac.uk](https://repository.essex.ac.uk/40893/1/Unlocking%20the%20power%20of%204G.pdf),
London, public commercial 4G/5G) measured 37-150ms and reported failing
latency targets for autonomous-driving/AR-VR use cases, and Khan et al.
2025 (year-long, 8 cities) found 5G beat LTE in only 3 of 8 cities --
5G does not consistently beat LTE on latency at all.

Three things worth noting about this table. First, the same-metro
consumer-ISP measurement (p50 24.61ms) is **~33x its own physics
floor** (range ~16-46x across min/max), while the cross-country
measurement (p50 84.15ms) is only **~2.3x its own physics floor**
(range ~2.0-2.6x) -- backbone/transit routing between
major internet hubs is markedly more direct and better-provisioned
than last-mile residential ISP routing, a genuinely counterintuitive
finding worth stating plainly rather than assuming "closer is always
proportionally better." Second, a few miles of real distance on
**dedicated, non-consumer-ISP, WIRED** infrastructure (an actual telco
MEC backhaul link using fiber/Ethernet rather than radio) should
plausibly land under 10ms -- the physics backs that up completely --
but that specific claim remains a modeled estimate, not a measurement,
until a real dedicated link is available to test against (see Planned
validation, below). Third, and this revises an earlier version of this
document's reasoning: the real latency case for telco edge is **"short-
haul beats long-haul to a distant cloud region"** (physics floor 35.98ms
and measured 71.08-93.87ms for cross-country, vs. 0.745ms and
11.75-34.35ms for same-metro), not "dedicated radio access automatically beats wired
broadband at the same distance" -- the 5G citations above show that
claim doesn't hold once a device's last hop is radio rather than wire.

### Planned validation: a real private-Ethernet path, not another model

A real test of the "dedicated, non-consumer-ISP" tier is in progress,
not yet run. Hardware: a MaiaEdge PBC 124-C (customer-premises unit)
pairing with a PBC 2000 (operator point-of-presence / data-center unit)
-- MaiaEdge's "SD-Ethernet" architecture, which provisions a privately
orchestrated Layer 2 path across carrier infrastructure, explicitly
designed to run "over available transport without new fiber builds."

The precise, falsifiable thing this will test: **not** "does new wire
make it faster" -- the physical last-mile medium at the customer-premises
end is expected to be unchanged -- but whether privately-orchestrated
routing closes some or all of the gap this project already found
between the same-metro consumer-ISP measurement (11.75-34.35ms, p50
24.61ms, ~33x its own physics floor) and the physics floor itself
(0.745ms). That's a
real, isolatable variable: same physical medium, different routing
path, measured both ways on directly comparable endpoints.

**Test protocol, to run once hardware is live:**
1. Raw TCP connect timing (same method as the rest of this benchmark --
   no SSH tunnel, no application-layer overhead) from the
   customer-premises side to a host reachable through the PBC 2000's
   point-of-presence, repeated for a stable p50/p95/p99.
2. The same measurement, same physical source machine, over the
   existing public-internet path (already have this: 11.75-34.35ms,
   p50 24.61ms, raw samples logged in
   `results/raw_tcp_connect_results.json`), so the comparison is
   apples-to-apples on identical endpoints and identical measurement
   method -- the only variable that changes is the routing path.
3. Report both numbers side by side, labeled by what they actually are
   (private SD-Ethernet path vs. public-internet path, same physical
   medium), not as a distance comparison -- distance is not what's
   being tested here.
4. If the result lands close to the physics floor, that's real evidence
   for the "dedicated backhaul" tier this project has so far only
   modeled. If it doesn't, that's equally worth reporting -- this test
   is designed to be falsifiable, not to confirm what's already modeled.
