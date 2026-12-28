"""G3-sim: how exact is one analog tile column (SPICE .op)?  N triode NMOS elements, signed row voltages in +-0.2 V, positive weights (gate overdrive 0.05-0.4 V; signed weights = a +/- column pair),
column held near virtual ground by R_load small.  Compare column voltage with the ideal sum(g_i * v_i) and report the error in bits of the full scale.   (ASSUMED NMOS model, same as analog200_spice.py)"""
import sys, numpy as np
from PySpice.Spice.NgSpice.Shared import NgSpiceShared
N = int(sys.argv[1]) if len(sys.argv) > 1 else 64
VT, KP, LAM = 1.0, 0.005, 0.02
rng = np.random.default_rng(1)
def trial(rload):
    v = rng.uniform(-VM, VM, N); ov = rng.uniform(OV0, OV1, N)
    lines = ["* column op", f".model nm nmos level=1 vto={VT} kp={KP} lambda={LAM}"]
    for i in range(N):
        lines += [f"V{i} s{i} 0 DC {v[i]:.6f}", f"Vg{i} g{i} 0 DC {VT + ov[i]:.6f}", f"M{i} col g{i} s{i} 0 nm w=1 l=1"]
    lines += [f"Rl col 0 {rload}", ".op", ".end"]
    ng = NgSpiceShared.new_instance(); ng.load_circuit("\n".join(lines)); ng.run()
    pl = ng.plot(simulation=None, plot_name=ng.last_plot); out = float(np.array(pl["col"]._data).real[-1])
    g = KP * ov                                           # ideal small-signal conductance of each element
    ideal = rload * np.sum(g * v) / (1 + rload * np.sum(g))     # linear column response including the load divider
    return out, ideal, np.sum(g)
for VM, OV0, OV1 in ((0.2, .05, .4), (0.05, .3, 1.0), (0.02, .3, 1.0), (0.05, 1.0, 2.0)):
  print(f'row swing +-{VM} V, overdrive {OV0}-{OV1} V')
  for rl in (20,):
      res = np.array([trial(rl)[:2] for _ in range(15)]); err = res[:, 0] - res[:, 1]; fs = np.abs(res[:, 1]).max()
      print(f"R_load {rl:>3} ohm: full scale {fs*1e3:.1f} mV, rms error {err.std()*1e3:.3f} mV = {np.log2(fs/ (err.std()*np.sqrt(12)+1e-12)):.1f} bits, max |err| {np.abs(err).max()*1e3:.3f} mV", flush=True)
