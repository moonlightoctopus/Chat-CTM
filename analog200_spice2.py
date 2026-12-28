"""G2 with real SPICE (ngspice 34 via PySpice): settling of one tile column.  N analog elements (NMOS in triode, gate set = weight) share a column node that sees a load R and an ADC pad C.
All N rows step 0 -> 0.2 V; the column voltage settles to its final value; we report the time to come within 3% and the implied tile rate (1 / (settle + 1 ns reset margin)).
Element parasitic C (drain-bulk + gate-drain) is the swept parameter.  Model values are ASSUMED, not datasheet-fitted."""
import sys, numpy as np
from PySpice.Spice.NgSpice.Shared import NgSpiceShared
GATE = 1.4
def run(N, c_el, r_load, c_pad=8e-12):
    lines = ["* column", f".model nm nmos level=1 vto=1.0 kp=0.005 cbd={c_el:.3e} cgdo=0 cgso=0 lambda=0.02"]
    for i in range(N):
        lines.append(f"V{i} s{i} 0 PWL(0 0 1n 0 1.5n 0.2)")
        lines.append(f"M{i} col g s{i} 0 nm w=1 l=1")
    lines += [f"Vg g 0 {GATE}", f"Rl col 0 {r_load}", f"Cp col 0 {c_pad:.3e}", ".tran 0.05n 600n", ".end"]
    ng = NgSpiceShared.new_instance(); ng.load_circuit("\n".join(lines)); ng.run()
    pl = ng.plot(simulation=None, plot_name=ng.last_plot); t = np.array(pl["time"]._data).real; v = np.array(pl["col"]._data).real
    vf = v[-1]; ok = np.where(abs(v - vf) > 0.03 * abs(vf))[0]; ts = (t[ok[-1]] - 1.5e-9) if len(ok) else 0.0
    return vf, ts
N = int(sys.argv[1]) if len(sys.argv) > 1 else 93
print(f"N={N} elements per column, gate 1.4 V (Vt 1.0 V), rows step to 0.2 V")
print(f"{'C_el pF':>8} {'R_load':>7} {'V_final':>8} {'settle(ns)':>10} {'tile MS/s':>10}")
import sys
for GATE in (1.4, 1.1, 1.03):
  print('gate',GATE,'(weight strength: higher = more conductance)')
  for c in (3e-12, 1e-12):
    for r in (200,):
        vf, ts = run(N, c, r); print(f"{c*1e12:>8.0f} {r:>7} {vf:>8.3f} {ts*1e9:>10.1f} {1/(ts+1e-9)/1e6:>10.0f}", flush=True)
