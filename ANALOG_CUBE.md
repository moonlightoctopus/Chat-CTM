# Analog pipes-and-valves cube — design sketch (2026-12-27)

Status: paper design only. Nothing here has been simulated, fabricated or measured. Numbers marked (est.) are order-of-magnitude.

## 1. What the trained core actually is (from pipes.py / stream.py)
- Grid 8x8x8 = 512 cells (`--ca_g 8`), C = 12 signals per cell (`--ca_c 12`), kernel 3x3x3 (`--ca_k 3`), L = 6 pipe layers (`--pipe_l` default 6).
- Per layer, per cell and signal:  h_t = a_t * h_(t-1) + (1 - a_t) * in_t.  `a_t` = valve (0..1), `in_t` = inflow; both come from a weighted sum over the 3x3x3 neighbourhood of the layer below, then a squash between layers.
- **The weights are SHARED across all cells** (a depthwise 3x3x3 kernel per signal plus a 1x1 channel mix C -> 2C, i.e. conv kernels). Per layer about 12*27 + 12*24 = ~600 weights; whole core 3,888 weights incl. biases (6 x 648, verified in a checkpoint). Not millions, and not one per cell.
- The core is only part of the model: hearing area, speech GRU (1024) and recall memory are separate and are NOT in this chip.

Consequence: the "100 boards of 100x100 with a weight per cell" idea is ~2000x bigger than what we train (1,000,000 cells vs 512) and needs per-cell weights we do not use. The first chip should be the 8x8x8 core, with weights broadcast.

## 2. Chip architecture (one die, one analog layer stack)
```
sound-feature in (analog, 12 lines)  ->  [layer 1] -> squash -> [layer 2] -> ... -> [layer 6]  ->  12 x 512 outputs (ADC, multiplexed)
                                           ^  ^  ^
             global weight buses (gate voltages: ~600 per layer, shared by every cell)
```
- **Cell** (one per grid point per layer), contains for each of the 12 signals:
  1. *Pipe sum*: 27 neighbour voltages x shared kernel weight -> current summed on one wire (current-mode, Kirchhoff addition is free).
  2. *Channel mix*: 12 -> 2 outputs (valve, inflow) via 12 more weighted currents each.
  3. *Valve*: a MOS transistor in triode (a voltage-controlled **variable resistor**) in series with a capacitor: a leaky integrator. h relaxes toward `in` at a rate set by the valve. This is exactly h = a*h + (1-a)*in in continuous time (RC), so the recurrence costs no extra circuit.
  4. *Squash* between layers: a differential pair (tanh-like), 1 per signal.
- **Weights as variable resistors**: each shared weight is the conductance of a triode transistor (or a memristor/ReRAM element if the process offers it) whose gate voltage is held by a small analog memory cell (capacitor + refresh, or floating gate). Because weights are shared there are only ~600 per layer, not per cell: they sit in a row along the die edge and are routed to all cells as a bus. Writing them = ordinary row/column addressing (this is the addressing logic you described); a DAC per bus line is not needed if each weight cell holds its own analog value.
- **Learning** stays on Spark; weights are downloaded (calibrated, see 4). Later option: on-chip trial-and-error perturbation of the ~3,600 shared weights (cheap because they are few).

## 3. Size and cost (est.)
- Multipliers: per layer ~512 cells x (12*27 + 12*24) = ~300k analog multiplies; 6 layers = ~1.8M. At ~400 um^2 each in a 130 nm process = ~7 mm^2 of multipliers; with routing and memory ~25-40 mm^2 die.
- **$1-2 per BOARD is not reachable with discrete parts**: even 600 weights per layer as discrete variable resistors (SMD digital pots or trimmers) cost more than that, and the 512 x 12 x 6 integrator/multiplier circuits would need hundreds of thousands of transistors. It IS plausible only as a custom IC: a die this size is a few dollars at volume (10k+), and the PCB around it (bare board, connector, DAC/ADC, regulator) is ~$1-2. A first prototype run through a multi-project wafer service costs thousands to tens of thousands of dollars, not dollars.
- Discrete/breadboard proof of one cell: a handful of op-amps/OTAs, ~$10-20, tests the valve-integrator idea only.

## 4. Risks (these decide whether it works)
1. **Analog precision.** Real weights are 8-10 bits-equivalent at best, with mismatch (+-1-5% between supposedly equal transistors), noise and temperature drift. The valve near 1 holds memory for a long time; leak and drift will fight that. Needs: noise-aware training (inject matching noise in the PyTorch core during training) and per-chip calibration.
2. **Dynamic range** of the valve (a_t >= 0.05 was needed even in float32 for the scan).
3. **Time constants**: valves in the model are per time step; the chip must be clocked or run in continuous time with RC values chosen to match the frame rate (frames ~20-40 ms). Slow RC means large capacitors on-die; this probably forces sampled (switched-capacitor) cells.
4. It replaces only the core; the GRU speech area and recall memory still need digital hardware.
5. Speed: the analog core settles in microseconds, but the model is not limited by this core; training is. The real gain would be power and always-on listening, not research speed.

## 5. Next cheap steps (CPU only, no hardware)
1. Add `--noise` to the PyTorch core (weight mismatch + state noise + 8-bit weights) and test the existing trained model with it: how much noise can it take before ordinary chat drops? This answers risk 1 in an hour.
2. If it tolerates ~3-5% noise: retrain one run with noise-aware training and re-test.
3. Only then spend money: a 1-cell discrete prototype, then an MPW shuttle for the 8x8x8 core.

## 6. $200 PCB attempt — plan and gates (2026-12-28, estimates)
Goal: a board that trains a hardware-sized model faster than Spark, budget ~$200.
Honest limits: (a) the full model (8.7M weights, GRU 3.6M not shared) cannot be hardware for $200; only a much smaller model can; (b) $200 buys ~4-5k placed transistors, so the board is ONE layer (512 cells x ~9 multiplies = ~4.6k) reused for all layers via per-cell hold capacitors; realistic BOM $250-500; (c) speed claim rests on 0.1-1 us/frame settling, not yet simulated.
Design: axis-only 6-neighbour + self pipe (--axis_only, built 12-28, smoke-tested: 7 taps/signal, gradients masked), 1-2 signals per cell, 6 layers time-shared. Training = Spark proposes shared weights (tens to ~100 values), board runs N sequences, Spark updates by evolution strategy (no backprop). Estimate: batch of 20 x 500 frames ~12 ms/evaluation, 1e4-1e5 evaluations = 2-20 min vs ~85 min backprop on Spark for the same tiny model.
Gates (stop if a gate fails): G1 Spark: axis-only C=12, then C=2, C=1 vs normal core on ordinary chat/recall/bind. G2 software: evolution strategy can train the C=1/2 axis-only core on a small task. G3 ngspice: one valve cell settles in <1 us with pad capacitance, <5% error. G4 only then buy parts (1 cell ~$10, then 8x8 slice ~$50).
