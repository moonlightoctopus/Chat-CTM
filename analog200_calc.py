"""$200 training board: design-space calculator (2026-12-28).  All prices/rates are ASSUMPTIONS (printed), not quotes.
Workload = full model training, same job as Spark's ~6000 s run.  Engine = analog tile (N x N FET multipliers, row DACs, column ADCs) doing fwd, bwd and update as matmuls."""
import math
FRAMES = 17000 * 20 * 500                     # steps x batch x mean frames (guess)
W = dict(motor_gru=3.64e6, listen=2.18e6, hear_area=1.85e6, motor_out=.26e6, small=.45e6, core=1.9e6)   # MAC per frame, forward (core = 1.9M shared-weight MACs)
fwd = sum(W.values()); R = 3 * fwd * FRAMES / 6000      # fwd + bwd + update = 3x forward, in Spark's 6000 s
print(f"forward MAC/frame {fwd/1e6:.1f}M, frames {FRAMES:.2e}, required sustained {R:.2e} MAC/s")
def cost(f, el, dac, adc, base, quad=1):
    n2 = R / f; n = math.sqrt(n2); return n, n2 * el / quad + n * (dac + adc) + base
print("\n tile rate  element$ conv$(dac+adc)  base$   -> N   total$")
for f, el, d, a, base in [(50e6, .04, 1, 1.5, 50), (100e6, .04, 2, 3, 50), (200e6, .04, 3, 6, 50), (50e6, .01, 1, 1.5, 50), (50e6, .01, .5, 1.0, 30), (100e6, .01, .5, 1.0, 30), (200e6, .01, 1, 2, 30)]:
    n, c = cost(f, el, d, a, base); print(f" {f/1e6:6.0f}M   {el:7.3f}  {d+a:9.1f}   {base:5.0f}  -> {n:5.0f}  {c:8.0f}")
print("\nlevers: element $0.04->0.01 (quad-FET arrays, 100k lots); converters via 6-bit parts; 4-bit weights/acts; reuse tile 3 passes")
