"""G2b: same column but read by a transimpedance amplifier (virtual ground) instead of a plain load: op-amp = 1 GHz GBW single pole (assumed), Rf/Cf feedback.
The column capacitance then sits at ~0 V, so speed is set by the amplifier loop, not Coff*N*R.  Step response, 3% settling."""
import numpy as np
from PySpice.Spice.NgSpice.Shared import NgSpiceShared
def run(N, c_el, rf, cf, gate=1.4, gbw=1e9):
    a0 = 1e5; fp = gbw / a0; cp = 1e-9; rp = 1 / (2 * np.pi * fp * cp)
    L = ["* tia column", f".model nm nmos level=1 vto=1.0 kp=0.005 cbd={c_el:.3e} lambda=0.02"]
    for i in range(N): L += [f"V{i} s{i} 0 PWL(0 0 1n 0 1.5n 0.05)", f"M{i} inv g s{i} 0 nm w=1 l=1"]
    L += [f"Vg g 0 {gate}", f"E1 n1 0 0 inv {a0}", f"Rp n1 n2 {rp:.4e}", f"Cp n2 0 {cp:.3e}", "E2 out 0 n2 0 1", f"Rf inv out {rf}", f"Cf inv out {cf:.3e}", ".tran 0.05n 400n", ".end"]
    ng = NgSpiceShared.new_instance(); ng.load_circuit("\n".join(L)); ng.run()
    pl = ng.plot(simulation=None, plot_name=ng.last_plot); t = np.array(pl["time"]._data).real; v = np.array(pl["out"]._data).real
    vf = v[-1]; ok = np.where(abs(v - vf) > 0.03 * abs(vf))[0]; return vf, (t[ok[-1]] - 1.5e-9) if len(ok) else 0.0, np.abs(v - vf).max() / abs(vf)
print("N=93, row step 50 mV, strong gate; TIA GBW 1 GHz (assumed)")
print(f"{'C_el pF':>8} {'Rf':>6} {'Cf pF':>6} {'Vout(V)':>8} {'settle ns':>10} {'MS/s':>6} {'overshoot':>10}")
for c in (12e-12, 3e-12):
    for rf, cf in ((200, 10e-12), (200, 30e-12), (200, 60e-12), (1000, 10e-12)):
        vf, ts, ov = run(93, c, rf, cf); print(f"{c*1e12:>8.0f} {rf:>6} {cf*1e12:>6.0f} {vf:>8.3f} {ts*1e9:>10.1f} {1/(ts+1e-9)/1e6:>6.0f} {ov*100-100 if False else ov:>10.2f}", flush=True)
