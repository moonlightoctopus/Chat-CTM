# READ ME FIRST - the $200 training board (status 2026-12-28, written before 10:00)
![block diagram](analog_board_200.png)

**Goal (yours):** one PCB, ~$200 of parts, that does the whole training faster than Spark.
**What is done, and what each piece proves**
| piece | result | file |
| required throughput | ~8.7e11 MAC/s (3 matmul passes of ~10.3M MAC/frame, 1.7e8 frames, Spark's ~6000 s) | analog200_calc.py |
| architecture | one analog tile (N x N triode FETs); forward W x, backward W^T g, update g x^T all as tile passes; weights streamed from cheap memory | this file, figure |
| speed (SPICE, ngspice 34) | settles in 2.6-32 ns for a 93-element column depending on element capacitance (1-12 pF); weak weights 3-5x slower | analog200_spice*.py |
| precision (SPICE) | 4.8-6.7 bits per multiply if row swing <= 50 mV and gate overdrive >= 1 V (1.2 bits if not) | analog200_precision2.py |
| tolerance of the trained model | weight mismatch to 5%, leak 0.5%/frame, state noise 0.03: no/small loss (-0.05 for all three together); beyond that it breaks | evalout/sc_analog.log, sc_noise.log |
| software | --axis_only (6-neighbour core) and --pipe_noise (analog training noise) built and smoke-tested; Spark runs queued 05:00 | pipes.py, stream.py, morning_queue.py |
**CORRECTION (00:50):** an element needs TWO FETs (compute FET + a sample switch that holds its weight on the gate capacitance), which I had priced as one; analog200_calc2.py has the corrected model. Full workload with found parts: ~$3.5k (cheap FETs, 31 MS/s) to ~$4.5k (ADG1211, 276 MS/s). The budget is reached only with BOTH a 10-20x cut in required MACs and ~$0.01 FETs (row 4-5 of the calc: ~$170-290). The MAC cut is a model question (smaller/sparser/4-bit model), being measured now (prune/quantise tests on the trained model, then Spark runs).
**What is NOT solved (the real gap):** cost. With real parts found (list prices): cheap dual FETs ~$0.05/element at ~12-20 pF -> ~31 MS/s -> ~28,000 elements -> ~$1.4k; ADG1211-class switches 1 pF ~$0.59 -> 276 MS/s -> ~3,200 elements -> ~$1.9k. Target is ~$120 for elements: a 12-15x gap. The levers (below) are cutting the MACs 3-10x (axis-only core, sparsity, 4-bit/ternary weights, smaller model) and finding a ~$0.005, <=3 pF element.
**Plan B if the analog gap stays open (digital, same board idea):** a used Kintex-7 XC7K410T FPGA core board is listed around $170 ([eBay](https://www.ebay.com/itm/116452083038)); it has ~1,540 DSP slices (my recollection of the Xilinx table - verify). At ~300 MHz with int8 double-packing that is ~9e11 MAC/s peak, i.e. roughly Spark's rate at best, realistically 0.5-0.8x with memory limits; plus carrier/power/memory it is ~$250-350. Not analog, but it is the one route I found where the numbers land near the budget.
**Path to the $200 (from the sweep below):** an 8-16x cut in multiplies per frame + ~100 MS/s tile rate (<=3 pF elements, plain-load readout) + FETs <= $0.02 lands at ~$140-230. Bits are not the problem (6-bit per-row weights ~free); the multiply cut is the work.
**Next experiments (Spark, 05:00 on):** noise-aware fine-tune of the trained model (does training with analog noise remove the -0.05 / -0.5 losses?) and the 6-neighbour core vs normal, two seeds.

---
# $200 training board — design target (2026-12-28)
Goal (user): a PCB that trains the whole model faster than Spark for ~$200. Everything below is an estimate; analog200_calc.py reproduces the numbers.

## What it must deliver
- Same job as Spark's ~6,000 s run: 17,000 steps x batch 20 x ~500 frames = 1.7e8 frames (frame length is a guess).
- Forward MAC per frame: motor GRU 3.64M + listening memory 2.18M + hearing area 1.85M + heads 0.7M + pipes core 1.9M = ~10.3M.
- Training = forward + backward + weight update = 3 matmul passes -> ~8.7e11 MAC/s sustained.

## Engine: one analog tile that does all three passes
- N x N elements. Each element = one FET in its triode region (variable resistor) with its weight held as a gate voltage on a small capacitor. Row drivers (DACs) put the activation vector on the rows; column currents sum on the columns; one ADC per column reads the result.
- Forward = W x. Backward = W^T g (drive the columns, read the rows: a crossbar does the transpose for free). Update = outer product, done as a third tile pass (load the gradients as the tile, stream the activations through).
- Big layers are tiled: master weights in cheap digital memory (8.7 MB: a few dollars), a tile loaded by DAC writes, then ~10,000 tokens (batch x frames) stream through it before the next tile. Weight loading is ~10% overhead.
- A small FPGA or MCU does feeding, tiling, the weight-master update, squash/gates (GRU nonlinearities) and the Spark link. Board, power, memory and FPGA ~$30-50.

## Cost model (analog200_calc.py)
| tile rate | element $ | converters (DAC+ADC) | base | N | total |
| 50 MS/s | 0.04 | 2.5 | 50 | 132 | ~$1,080 |
| 100 MS/s | 0.04 | 5 | 50 | 93 | ~$870 |
| 100 MS/s | 0.01 | 1.5 | 30 | 93 | ~$260 |
| 200 MS/s | 0.01 | 3 | 30 | 66 | ~$270 |
Gap to $200 at the optimistic row: ~1.3x. The elements dominate (N^2 x element cost).

## Levers that close the gap (each must be proven)
1. Element cost $0.04 -> $0.01 or less: quad/octal FET arrays (4-8 per package), reels of 100k, no per-element passive. Measure with a real part.
2. Converter cost: 6-bit parts or comparators plus PWM drive from the FPGA ($0.3-1 per row/column).
3. Lower precision: model tolerates 5% weight mismatch (sim); test 4-bit weights and 6-bit activations with noise-aware training on Spark (needs a --quant flag).
4. Fewer MACs: skip zero/near-zero weights; drop the 1.9M-multiply pipes core per frame to the axis-only core (~0.2M).
5. Higher tile rate: needs measured settling of a loaded column (pad C, FET Cgd); the ngspice cell test.
6. Reuse: 3 passes on one tile instead of 3 tiles (already assumed).

## Plan and gates
G1 (Spark): axis-only core, then 4-bit-weight / 6-bit-activation noise-aware training: ordinary chat, recall, bind vs normal.
G2 (ngspice, local): settling of a 64-element column at 100 MS/s with realistic C; element linearity in triode.
G3 (parts, ~$40): 16 x 16 tile on one board with an MCU: measure real MAC/s, precision and element cost.
G4 (scale): replicate the tile to N ~ 93; only then total cost is known.

## G2 result: real SPICE (ngspice 34 via PySpice; analog200_spice.py, analog200_spice2.py), 2026-12-28
Column of N=93 NMOS elements (triode, gate = weight) into R_load=200 ohm + 8 pF ADC pad; all rows step 0 -> 0.2 V; time to settle within 3%. Element drain capacitance is the swept part value (ASSUMED model, not a datasheet part).
| gate (weight strength) | element C | settle | tile rate |
| strong (1.4 V, Vt 1.0) | 12 pF | 32 ns | ~31 MS/s |
| strong | 3 pF | 7.9 ns | ~113 MS/s |
| strong | 1 pF | 2.6 ns | ~276 MS/s |
| medium (1.1 V) | 3 pF | 37.5 ns | ~26 MS/s |
| medium | 1 pF | 12.9 ns | ~72 MS/s |
| weak (1.03 V) | 3 pF | 72.8 ns | ~14 MS/s |
| weak | 1 pF | 25.3 ns | ~38 MS/s |
Reading: speed is set by column capacitance divided by the column's TOTAL conductance. So (1) element off-capacitance must be <=3 pF for 100 MS/s (cheap small FETs are ~10-25 pF: ~30 MS/s); (2) weak weights slow the column: design with strong gate drive everywhere and scale the result down after the sum (output divider / lower gain), so every column sees a high total conductance; (3) the cost model's 100 MS/s rows need low-C elements ($0.01-0.05?) — this is the key part to find. At 30 MS/s the 8.7e11 MAC/s target needs ~3x more elements (N ~ 170), i.e. ~$1,000.
Note the earlier first-order table (analog200_settle.py) is superseded: it assumed R_load sets the speed, which is wrong for strong weights.

## Parts found (web search 2026-12-28; list prices, NOT quotes; capacitances need datasheet check)
- Low capacitance: ADG1211 quad SPST analog switch, 1 pF off-cap, ~$2.35 @1ku = ~$0.59 per channel (analog.com/en/products/adg1211.html).
- Cheap: dual N-FETs in SOT-363: onsemi NVTJD4001N Coss ~20 pF ~$0.104 per dual (~$0.05/FET); 2N7002DW ~11 pF; NVJD4401N 33 pF ~$0.24.
Cost per element per MS/s from these: cheap FET ~1.6e-9 $/(MAC/s); ADG1211 ~2.1e-9. The budget (~$120 of elements for 8.7e11 MAC/s) needs ~1.4e-10: ~12-15x better than the parts found. So the optimistic $260 row in the table is NOT supported by any part found yet; with found parts the element bill is ~$1.4k (cheap FET, N~168, 31 MS/s) to ~$1.9k (ADG1211, N~56, 276 MS/s).
Levers now: (a) a part at ~$0.005 and <=3 pF (bare-die/array, e.g. octal arrays, or a custom chip later); (b) cut MACs: axis-only core, ternary/4-bit weights with sparsity (skip zeros) -> 3-10x fewer MACs; (c) forward-only training steps for the big frozen parts; (d) accept a smaller model whose total MACs/frame is ~1M (10x less).

## G3-sim result: precision of one column (SPICE .op, analog200_precision2.py)
64 triode NMOS elements, 15 random trials, signed row voltages, positive weights (signed weights = +/- column pair), error vs ideal sum(g*v):
| row swing | gate overdrive | precision |
| +-0.2 V | 0.05-0.4 V | ~1.2 bits (elements fall out of the triode region) |
| +-0.05 V | 0.3-1.0 V | ~4.8 bits |
| +-0.02 V | 0.3-1.0 V | ~6.7 bits |
| +-0.05 V | 1.0-2.0 V | ~6.3 bits |
Design rule: keep |Vds| <= ~50 mV and gate overdrive >= 1 V (so the weights' dynamic range sits in the upper range of the gate). Column full scale is then only a few mV -> a low-noise transimpedance stage before the ADC (thermal noise of 20 ohm over 100 MHz ~6 uV, fine for ~9 bits). The model tolerates ~5% weight error (~4-5 bits), so ~5-6 bits per multiply is enough.


## Path to $200: cost of the board vs MAC cut and FET price (analog200_calc2.py model; each cell 'at 31 MS/s | at 100 MS/s'; 2 FETs per element, $1.5 per converter, $50 base)
| MAC cut | FET $0.05 | $0.02 | $0.01 | $0.005 |
| 1x | 3,508 / 1,259 | 1,816 / 734 | 1,253 / 560 | 971 / 472 |
| 4x | 1,053 / 429 | 630 / 298 | 489 / 255 | 419 / 233 |
| 8x | 609 / 272 | 397 / 206 | 327 / 184 | 292 / 173 |
| 16x | 370 / 183 | 264 / 151 | 229 / 140 | 211 / 134 |
| 32x | 239 / 133 | 186 / 116 | 168 / 111 | 159 / 108 |
Reading: the budget closes at roughly an 8-16x cut in multiplies per frame, a tile rate near 100 MS/s (needs <=3 pF per element and a fast plain-load readout) and FETs at <=$0.02. A 4x cut (small GRU/hearing area + six-neighbour core) is not enough on its own.

## Model-side levers MEASURED tonight (trained model nIm1 / nIt1, ordinary-chat exact, 1 rep, same-call controls; no retraining)
| change | result |
| weight mismatch (multiplicative) | 2%: 0; 5%: +0.006; 10%: -0.116; 20%: -0.63 |
| rounding weights, per-TENSOR scale | 8 bit -0.025; 6 bit -0.11; 4 bit and 3 bit: collapse |
| rounding weights, per-ROW scale (each tile row/column has its own gain) | 8 bit +0.016; 6 bit -0.050 (nIm1), -0.013 (nIt1); 5 bit -0.12 / -0.15; 4 bit -0.63 / -0.54 |
| one-shot magnitude pruning of every big tensor | 50%, 75%, 90%: collapse (0.01 / 0 / 0) -> needs retraining (prune fine-tunes are queued for 05:00) |
| valve leak per frame | 0.5%: +0.003; 2%: -0.075; 30%: dead |
| noise added to every stored state per frame | 0.03: -0.028; 0.1: -0.203 |
| realistic mix (5% mismatch + 0.5% leak + 0.03 state noise) | -0.050 +- 0.022 |
Use: 6-bit weights per row and 6-bit converters are about free; 5 bits cost ~0.12-0.15 without training; pruning needs training. Per-row scaling matters (per-tensor 6 bit is 2-9x worse), so give every tile row its own gain (a per-row output scale in the ADC/FPGA stage costs nothing in analog).

## Low power (user request 2026-12-28) - analog200_calc2.py, estimates
- The elements themselves dissipate almost nothing: a triode FET carrying ~50 uA at 50 mV drops ~2.5 uW; even 28,000 of them are ~70 mW. Weights are held as gate charge, so holding costs ~0 (only refresh when a tile is reloaded).
- Power is dominated by the converters, TIAs and the FPGA/MCU: ~4-6 W total at full workload -> ~6 pJ/MAC, versus ~160 pJ/MAC for Spark (assuming ~140 W at the same rate). Cooling: a small passive heatsink; USB-C power (5 V, 2-3 A) is enough.
- Levers that lower power further: fewer converter bits (4-5 bit, power ~ 2^bits), slower tile rate with more elements (converter power ~ rate, but cost rises), time-domain / charge-domain readout instead of flash ADCs, FPGA clocked low (the heavy math is in the analog tile), and sleep between tile passes.
- The mismatch/noise tolerance results (5% weight error, 0.5%/frame leak) mean no heavy calibration circuitry is needed, which also saves power.

## G2b: reading a column through a transimpedance amplifier (analog200_tia.py, SPICE)
Virtual-ground readout (op-amp GBW 1 GHz assumed, Rf 200 ohm, Cf 10-30 pF): settle ~25-40 ns -> ~25-40 MS/s, almost independent of element capacitance (12 pF: 29-30 MS/s; 3 pF: 25-39 MS/s); Rf 1 kohm is 4x slower. So the 100-276 MS/s numbers above need a plain resistive load followed by a fast buffer; a TIA read is amplifier-limited (needs GBW of several GHz for 100 MS/s). Part choice for the column read is therefore a second critical component (op-amp GBW per $).

## Open issues found while writing this (not solved)
1. **Weight-hold droop.** The sample switch's off-leakage discharges the gate capacitance: at 1 nA and 5 pF a 0.3 ms tile pass loses ~60 mV of gate voltage (3-6% of a 1-2 V overdrive range). Needs <=100 pA switches or tile passes <= ~50 us (tokens per tile 10,000 -> ~1,500 at 31 MS/s).
2. **I/O bandwidth.** N=168 rows at 31 MS/s x 6 bit = 31 Gbit/s into DACs, and the same out of ADCs: ~60+ LVDS pairs at 1 Gbit/s each, i.e. a large FPGA and many converters with parallel interfaces. Not priced in the $ model beyond $1.5-2.5 per channel.
3. **Signed weights** need a +/- column pair (doubles columns/ADCs) or a differential element.
4. **Nonlinearities** (GRU gates, tanh) and the FPGA stay digital; per-frame round trips between tile and FPGA add latency.
5. **Weights fixed per tile pass** -> the 3.6M-weight GRU needs ~130 tile loads per frame-batch; the tile-load path (N row-selects x 100 ns) must be built.

## G3 prototype (16 x 16 tile, ~1 MS/s) - bill of materials from real listings (list prices, not quotes)
| item | qty | est. price | note |
| dual N-FET SOT-363, e.g. onsemi NVTJD4001N (~$0.10 per dual) | 256 | ~$27 | 1 dual = compute FET + sample switch of one element |
| 0402 hold/gate capacitors | 256 | ~$1 | |
| row DAC, octal 16-bit SPI, TI DAC8568 ([Digi-Key](https://www.digikey.com/en/products/detail/texas-instruments/DAC8568IAPW/2057580) ~$17.8-27) | 2 | ~$36-54 | 16 row drives |
| weight-write DAC (same part) | 2 | ~$36-54 | or share via analog muxes |
| column ADC, TI ADS7953 16-ch 12-bit 1 MS/s ([Digi-Key](https://www.digikey.com/en/products/detail/texas-instruments/ADS7953SBRHBR/2353291) ~$5.4-9.2) | 1 | ~$5-9 | |
| 16 TIA channels (op-amps + Rf/Cf) | 16 | ~$8-15 | |
| MCU (RP2040/STM32 class) | 1 | ~$4-10 | feeder + USB |
| 4-layer PCB 100x100 mm, small run + assembly | 1-5 | ~$25-50 | |
| passives, connectors, regulators | | ~$15 | |
Total roughly $130-230 (not the ~$40 I first guessed). The converters dominate: this is why the full board's converter budget is the quiet killer of the $200 target, not the FETs.
