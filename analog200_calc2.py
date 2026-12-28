"""$200 board v2 (2026-12-28 00:50): corrects v1 - an element is TWO FETs (compute FET + sample switch that holds its weight on the gate capacitance), adds tile-load overhead and POWER.
All prices/powers are assumptions printed below; nothing here is measured."""
import math
R0 = 8.74e11                                      # MAC/s to match Spark (3 passes, full model)
def design(name, rate, fet_price, fets_per_el, conv_cost, conv_pj_step, bits=6, base=50, mac_cut=1.0, tokens=10000, tia_mw=5, fpga_w=3.0):
    R = R0 / mac_cut; n2 = R / rate; n = math.sqrt(n2)
    parts = n2 * (fet_price * fets_per_el + 0.003) + n * conv_cost * 2 + n * 0.3 + base      # + 1 cap/element, DAC+ADC per row/col, TIA per column
    load_us = n * 0.1; compute_us = tokens / rate * 1e6                                  # tile write: N row selects x 100 ns; stream: tokens / rate
    p_conv = 2 * n * conv_pj_step * 1e-12 * (2 ** bits) * rate                           # DAC + ADC, W
    p_el = n2 * 1e-3 * 0.05 ** 2 * 0.5                                                    # g v^2, avg 0.5 mS, 50 mV
    p = p_conv + p_el + n * tia_mw * 1e-3 + fpga_w + 0.5
    print(f"{name:44s} N={n:4.0f} elements={n2:7,.0f} cost=${parts:7,.0f} load/compute={load_us/compute_us*100:4.0f}% power={p:5.1f} W  ({p/R*1e12:4.1f} pJ/MAC)")
print(f"target {R0:.2e} MAC/s; Spark ~140 W (assumed) -> ~{140/R0*1e12:.0f} pJ/MAC")
design("cheap dual FET (20pF, $0.05) 31 MS/s", 31e6, .05, 2, 1.5, 1.0)
design("ADG1211 (1pF, $0.59/sw, 2 per el) 276 MS/s", 276e6, .59, 2, 6, 1.0)
design("cheap FET, MACs cut 5x (axis-only, sparse, small)", 31e6, .05, 2, 1.5, 1.0, mac_cut=5)
design("cheap FET, MACs cut 10x + $0.01 FET", 31e6, .01, 2, 1.5, 1.0, mac_cut=10)
design("cheap FET, MACs cut 20x + $0.01 FET + 4-bit", 31e6, .01, 2, 1.0, 1.0, bits=4, mac_cut=20)
