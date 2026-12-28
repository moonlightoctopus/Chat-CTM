"""G2 first-order check (no SPICE installed): how fast can a column of N analog elements settle?  Column node = N x element off-capacitance + trace + ADC input, driven through the column load R.
Settle to 5% needs ~3 tau (one-pole); 3% error budget here.  tile rate ~ 1 / (3 tau).  ASSUMED part values, not datasheet-verified."""
import math
print("N=93 elements per column; trace+ADC input 8 pF; tile rate = 1/(3 tau), tau = R_load x C_column")
print(f"{'element C (pF)':>15} {'R_load (ohm)':>13} {'C_col (pF)':>11} {'tau (ns)':>9} {'tile rate (MS/s)':>17} {'column signal (V)':>18}")
for c_el, price in ((12, "small FET e.g. BSS138-class"), (3, "low-C FET"), (1, "RF dual-gate / JFET class")):
    for r in (50, 200, 1000):
        cc = 93 * c_el + 8; tau = r * cc * 1e-12; rate = 1 / (3 * tau) / 1e6
        v = 93 * 0.2e-3 * r * 0.25                      # ~0.2 mA x 25% average weight x 93 elements into R_load
        print(f"{c_el:>15} {r:>13} {cc:>11.0f} {tau*1e9:>9.1f} {rate:>17.0f} {v:>18.2f}   {price if r == 50 else ''}")
