//! Binary cellular automaton: every cell holds 64 on/off signals packed in one u64.
//! A connection is an AND: signal j of a cell looks at each neighbour's 64 signals through two 64-bit masks
//! (excite / inhibit) per neighbour offset, counts the 1s (popcount), and fires if excite - inhibit >= its threshold.
//! Step 1 of the prototype: how many grid moments per second can we simulate?
use std::time::Instant;
use rayon::prelude::*;

const W: usize = 64; // signals per cell (bits in a u64)

struct Grid { g: usize, offs: Vec<(isize, isize, isize)>, exc: Vec<u64>, inh: Vec<u64>, thr: Vec<i32>,
              fexc: Vec<u64>, finh: Vec<u64>, tplane: Vec<u64> }   // f*: transposed masks: [offset][input bit] -> which OUTPUT signals it reaches

fn rng(s: &mut u64) -> u64 { *s ^= *s << 13; *s ^= *s >> 7; *s ^= *s << 17; *s }

impl Grid {
    fn new(g: usize, radius: isize, seed: u64) -> Grid {
        let mut offs = vec![];
        for dz in -radius..=radius { for dy in -radius..=radius { for dx in -radius..=radius { offs.push((dz, dy, dx)); } } }
        let n = offs.len() * W; let mut s = seed | 1;
        let exc = (0..n).map(|_| rng(&mut s) & rng(&mut s) & rng(&mut s)).collect();      // sparse random masks (~1/8 of bits)
        let inh = (0..n).map(|_| rng(&mut s) & rng(&mut s) & rng(&mut s)).collect();
        let thr = (0..W).map(|_| std::env::var("THR").ok().and_then(|v| v.parse().ok()).unwrap_or(2)).collect();
        let mut g2 = Grid { g, offs, exc, inh, thr, fexc: vec![], finh: vec![], tplane: vec![] };
        g2.transpose(); g2
    }
    fn planes(&mut self) {                                          // thresholds as bit planes (two's complement over 14 planes)
        self.tplane = (0..14).map(|k| { let mut p = 0u64; for j in 0..W { if ((self.thr[j] as i64) >> k) & 1 == 1 { p |= 1 << j; } } p }).collect();
    }
    fn transpose(&mut self) {
        self.planes();
        let n = self.offs.len();
        self.fexc = vec![0; n * W]; self.finh = vec![0; n * W];
        for o in 0..n { for j in 0..W { for i in 0..W {
            if self.exc[o * W + j] >> i & 1 == 1 { self.fexc[o * W + i] |= 1 << j; }
            if self.inh[o * W + j] >> i & 1 == 1 { self.finh[o * W + i] |= 1 << j; }
        }}}
    }
    /// fast moment: bit-sliced counters (all 64 output signals counted at once with AND/XOR), cells in parallel
    fn step_fast(&self, st: &[u64], nx: &mut [u64], ear: &[u64]) {
        let g = self.g as isize; const P: usize = 12;               // counter bit planes (counts up to 4095)
        nx.par_iter_mut().enumerate().for_each(|(ci, out)| {
            let ci = ci as isize; let z = ci / (g * g); let y = (ci / g) % g; let x = ci % g;
            let mut ce = [0u64; P]; let mut cn = [0u64; P];
            for (oi, &(dz, dy, dx)) in self.offs.iter().enumerate() {
                let (zz, yy, xx) = (z + dz, y + dy, x + dx);
                if zz < 0 || yy < 0 || xx < 0 || zz >= g || yy >= g || xx >= g { continue; }
                let mut v = st[((zz * g + yy) * g + xx) as usize];
                let base = oi * W;
                while v != 0 {
                    let i = v.trailing_zeros() as usize; v &= v - 1;
                    let mut c = self.fexc[base + i]; let mut k = 0;
                    while c != 0 { let t = ce[k] & c; ce[k] ^= c; c = t; k += 1; }
                    let mut c = self.finh[base + i]; let mut k = 0;
                    while c != 0 { let t = cn[k] & c; cn[k] ^= c; c = t; k += 1; }
                }
            }
            // fire if exc - inh - thr >= 0, for all 64 signals at once (bit-sliced two's-complement arithmetic, ~100 ops instead of ~1500)
            const Q: usize = P + 2;
            let mut a = [0u64; Q]; let mut b = [0u64; Q];
            for k in 0..Q { a[k] = if k < P { ce[k] } else { 0 }; b[k] = !(if k < P { cn[k] } else { 0 }); }
            let mut carry = !0u64;                                   // +1 -> a + ~n + 1 = e - n
            for k in 0..Q { let s = a[k] ^ b[k] ^ carry; carry = (a[k] & b[k]) | (carry & (a[k] ^ b[k])); a[k] = s; }
            let mut carry = !0u64;                                   // - thr = + ~thr + 1
            for k in 0..Q { let t = !self.tplane[k]; let s = a[k] ^ t ^ carry; carry = (a[k] & t) | (carry & (a[k] ^ t)); a[k] = s; }
            let mut o = !a[Q - 1];                                     // sign bit 0 -> non-negative -> fire
            if z == 0 { o ^= ear[(y * g + x) as usize]; }
            *out = o;
        });
    }
    /// one moment for the whole grid: state -> next (shared rule for every cell, like a convolution)
    fn step(&self, st: &[u64], nx: &mut [u64], ear: &[u64]) {
        let g = self.g as isize;
        for z in 0..g { for y in 0..g { for x in 0..g {
            let mut acc = [0i32; W];
            for (oi, &(dz, dy, dx)) in self.offs.iter().enumerate() {
                let (zz, yy, xx) = (z + dz, y + dy, x + dx);
                if zz < 0 || yy < 0 || xx < 0 || zz >= g || yy >= g || xx >= g { continue; }
                let v = st[((zz * g + yy) * g + xx) as usize];
                if v == 0 { continue; }
                let base = oi * W;
                for j in 0..W {
                    acc[j] += (v & self.exc[base + j]).count_ones() as i32 - (v & self.inh[base + j]).count_ones() as i32;
                }
            }
            let mut out = 0u64;
            for j in 0..W { if acc[j] >= self.thr[j] { out |= 1 << j; } }
            if z == 0 { out ^= ear[(y * g + x) as usize]; }                                  // the ear face gets the sound bits
            nx[((z * g + y) * g + x) as usize] = out;
        }}}
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let g: usize = args.get(1).map(|a| a.parse().unwrap()).unwrap_or(12);
    let r: isize = args.get(2).map(|a| a.parse().unwrap()).unwrap_or(1);
    let grid = Grid::new(g, r, 7);
    let n = g * g * g; let mut st = vec![0u64; n]; let mut nx = vec![0u64; n]; let mut s = 99u64;
    let ear: Vec<u64> = (0..g * g).map(|_| rng(&mut s) & rng(&mut s)).collect();
    let steps = 300; let t = Instant::now();
    for _ in 0..steps { grid.step(&st, &mut nx, &ear); std::mem::swap(&mut st, &mut nx); }
    let dt0 = t.elapsed().as_secs_f64(); let check0: u32 = st.iter().map(|v| v.count_ones()).sum();
    let mut st2 = vec![0u64; n]; let mut nx2 = vec![0u64; n]; let t = Instant::now();
    for _ in 0..steps { grid.step_fast(&st2, &mut nx2, &ear); std::mem::swap(&mut st2, &mut nx2); }
    let dt = t.elapsed().as_secs_f64();
    let active: u32 = st2.iter().map(|v| v.count_ones()).sum();
    println!("simple: {:.3} ms/moment (check {}), fast: same result {}", dt0 / steps as f64 * 1000.0, check0, check0 == active && st == st2);
    println!("grid {}^3 x {} signals, neighbourhood {} cells: {:.3} ms per moment ({:.0} moments/s, fast, all cores); active signals at end {}",
             g, W, grid.offs.len(), dt / steps as f64 * 1000.0, steps as f64 / dt, active);
}
