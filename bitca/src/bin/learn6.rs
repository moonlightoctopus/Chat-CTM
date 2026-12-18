//! The binary brain LEARNING the always-on chat task.
//! Grid: G^3 cells x 64 on/off signals, 3x3x3 AND/popcount bonds (shared rule), sparse firing.
//! Ear  : face z=0 gets the sound (fixed random projection of each mel frame to sparse bits) + the code of the letter it just said.
//! Mouth: face z=G-1; each class (QUIET or a letter) has a prototype bit set; the class whose prototype overlaps the mouth most is said.
//! Learning, in two parts that need no gradients at all:
//!   1. mouth: Hebbian counting - which mouth bits are on when each class should be said -> prototypes (one pass over the data);
//!   2. grid : trial and error - flip a few random connection bits; keep the flips if free-running answers get better on FRESH streams (paired: old and new brain judged on the same new streams each try), confirmed on a second independent fresh set.
//! Usage: learn data.bin [minutes] [out.bin]
use rayon::prelude::*;
use std::io::{Read, Write};
use std::time::Instant;

const W: usize = 64;
const G: usize = 10;
const CELLS: usize = G * G * G;
const FACE: usize = G * G;
const S: usize = 4;
const LAT: usize = 24;
const NOFF: usize = 27;
const K: usize = 160; // prototype size (bits)

fn xs(s: &mut u64) -> u64 { *s ^= *s << 13; *s ^= *s >> 7; *s ^= *s << 17; *s }
fn unif(s: &mut u64) -> f32 { (xs(s) >> 40) as f32 / (1u64 << 24) as f32 }

struct Item { mel: Vec<[f32; 40]>, tag: u8, reply: Vec<u8> }

fn load(path: &str) -> Vec<Item> {
    let mut b = vec![]; std::fs::File::open(path).unwrap().read_to_end(&mut b).unwrap();
    let mut p = 0usize;
    let u32r = |b: &[u8], p: &mut usize| { let v = u32::from_le_bytes(b[*p..*p + 4].try_into().unwrap()); *p += 4; v };
    let n = u32r(&b, &mut p) as usize; let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let nf = u32r(&b, &mut p) as usize; let mut mel = Vec::with_capacity(nf);
        for _ in 0..nf { let mut f = [0f32; 40]; for k in 0..40 { f[k] = f32::from_le_bytes(b[p..p + 4].try_into().unwrap()); p += 4; } mel.push(f); }
        let tag = b[p]; p += 1; let rl = u16::from_le_bytes(b[p..p + 2].try_into().unwrap()) as usize; p += 2;
        out.push(Item { mel, tag, reply: b[p..p + rl].to_vec() }); p += rl;
    }
    out
}

#[derive(Clone)]
struct Brain { exc: Vec<u64>, inh: Vec<u64>, thr: [i32; W], lmask: u64, lres: usize }   // lmask: LATCHING signals (binary valves): stay on until reset by >= 2^lres inhibitory inputs

struct Fixed { proj: Vec<[(u8, f32); 3]>, fb: Vec<Vec<u64>>, silence: [f32; 40] } // ear projection per ear bit; letter codes (FACE words)

impl Brain {
    fn new(seed: u64) -> Brain {
        let mut s = seed | 1; let n = NOFF * W;
        let ed: u32 = std::env::var("EXC_AND").ok().and_then(|v| v.parse().ok()).unwrap_or(5);   // mask density 1/2^ed
        let id: u32 = std::env::var("INH_AND").ok().and_then(|v| v.parse().ok()).unwrap_or(4);
        let th: i32 = std::env::var("THR0").ok().and_then(|v| v.parse().ok()).unwrap_or(3);
        let mut m = |d: u32, s: &mut u64| { let mut v = !0u64; for _ in 0..d { v &= xs(s); } v };
        let exc = (0..n).map(|_| m(ed, &mut s)).collect();
        let inh = (0..n).map(|_| m(id, &mut s)).collect();
        let nl: u32 = std::env::var("LATCH").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
        let lres: usize = std::env::var("LRES").ok().and_then(|v| v.parse().ok()).unwrap_or(2);
        let lmask = if nl == 0 { 0 } else if nl >= 64 { !0 } else { !0u64 << (64 - nl) };
        Brain { exc, inh, thr: [th; W], lmask, lres }
    }
    /// one moment for one stream (single thread): transposed masks given
    fn step(&self, ft: &(Vec<u64>, Vec<u64>, Vec<u64>), st: &[u64], nx: &mut [u64], ear: &[u64], hz: &[i32; G]) {
        let (fe, fi, _) = ft;
        // homeostasis: each layer z has its own threshold offset hz[z] (like inhibitory neurons keeping activity in range)
        let tps: Vec<[u64; 14]> = (0..G).map(|z| { let mut t = [0u64; 14]; for k in 0..14 { for j in 0..W { if (((self.thr[j] + hz[z]).max(1) as i64) >> k) & 1 == 1 { t[k] |= 1 << j; } } } t }).collect(); let g = G as isize; const P: usize = 12; const Q: usize = P + 2;
        for ci in 0..CELLS {
            let z = (ci / FACE) as isize; let y = ((ci / G) % G) as isize; let x = (ci % G) as isize;
            let mut ce = [0u64; P]; let mut cn = [0u64; P];
            let mut oi = 0;
            for dz in -1..=1isize { for dy in -1..=1isize { for dx in -1..=1isize {
                let (zz, yy, xx) = (z + dz, y + dy, x + dx);
                if zz >= 0 && yy >= 0 && xx >= 0 && zz < g && yy < g && xx < g {
                    let mut v = st[((zz * g + yy) * g + xx) as usize]; let base = oi * W;
                    while v != 0 {
                        let i = v.trailing_zeros() as usize; v &= v - 1;
                        let mut c = fe[base + i]; let mut k = 0; while c != 0 { let t = ce[k] & c; ce[k] ^= c; c = t; k += 1; }
                        let mut c = fi[base + i]; let mut k = 0; while c != 0 { let t = cn[k] & c; cn[k] ^= c; c = t; k += 1; }
                    }
                }
                oi += 1;
            }}}
            let mut a = [0u64; Q]; let mut b = [0u64; Q];
            for k in 0..Q { a[k] = if k < P { ce[k] } else { 0 }; b[k] = !(if k < P { cn[k] } else { 0 }); }
            let mut carry = !0u64; for k in 0..Q { let s = a[k] ^ b[k] ^ carry; carry = (a[k] & b[k]) | (carry & (a[k] ^ b[k])); a[k] = s; }
            let tp = &tps[z as usize];
            let mut carry = !0u64; for k in 0..Q { let t = !tp[k]; let s = a[k] ^ t ^ carry; carry = (a[k] & t) | (carry & (a[k] ^ t)); a[k] = s; }
            let mut o = !a[Q - 1];
            if self.lmask != 0 {                                                    // binary valve: a latched signal holds unless strongly inhibited
                let mut reset = 0u64; for k in self.lres..P { reset |= cn[k]; }
                o |= st[ci] & self.lmask & !reset;
            }
            if z == 0 { o |= ear[ci]; }
            nx[ci] = o;
        }
    }
    fn transposed(&self) -> (Vec<u64>, Vec<u64>, Vec<u64>) {
        let mut fe = vec![0u64; NOFF * W]; let mut fi = vec![0u64; NOFF * W];
        for o in 0..NOFF { for j in 0..W { for i in 0..W {
            if self.exc[o * W + j] >> i & 1 == 1 { fe[o * W + i] |= 1 << j; }
            if self.inh[o * W + j] >> i & 1 == 1 { fi[o * W + i] |= 1 << j; }
        }}}
        let tp = (0..14).map(|k| { let mut p = 0u64; for j in 0..W { if ((self.thr[j] as i64) >> k) & 1 == 1 { p |= 1 << j; } } p }).collect();
        (fe, fi, tp)
    }
}

/// a stream of k exchanges: frames, target class per moment (0 = QUIET, else letter byte), teacher feedback letter per moment (NONE = 0xFFFF)
struct Stream { frames: Vec<[f32; 40]>, target: Vec<u16>, fb: Vec<u16>, wins: Vec<(usize, usize, Vec<u8>)> }

fn make_stream(items: &[&Item], fx: &Fixed, k: usize, s: &mut u64) -> Stream {
    let (mut frames, mut target, mut fb, mut wins) = (vec![], vec![], vec![], vec![]);
    let noise = |s: &mut u64, f: &[f32; 40]| { let mut o = *f; for v in o.iter_mut() { *v += (unif(s) - 0.5) * 0.6; } o };
    for _ in 0..k {
        let it = items[(xs(s) % items.len() as u64) as usize];
        let gap = 20 + (xs(s) % 70) as usize;
        for _ in 0..gap { frames.push(noise(s, &fx.silence)); target.push(0); fb.push(0xFFFF); }
        for f in &it.mel { frames.push(*f); target.push(0); fb.push(0xFFFF); }
        let pend = frames.len(); let n = LAT + it.reply.len() * S + 8;
        let base = frames.len();
        for _ in 0..n { frames.push(noise(s, &fx.silence)); target.push(0); fb.push(0xFFFF); }
        for (i, &c) in it.reply.iter().enumerate() {
            let s0 = base + LAT + i * S;
            for t in s0..s0 + S - 1 { target[t] = c as u16; }
            for t in s0 + 1..s0 + 1 + S { fb[t] = c as u16; }
        }
        wins.push((pend, frames.len(), it.reply.clone()));
    }
    Stream { frames, target, fb, wins }
}

fn ear_bits(fx: &Fixed, f: &[f32; 40], fbc: u16) -> Vec<u64> {
    let mut e = vec![0u64; CELLS];
    for c in 0..FACE { let mut w = 0u64; for j in 0..W {
        let p = &fx.proj[c * W + j]; let v: f32 = p.iter().map(|&(i, sgn)| f[i as usize] * sgn).sum();
        if v > 2.2 { w |= 1 << j; }
    } e[c] = w; }
    if fbc != 0xFFFF { for c in 0..FACE { e[c] |= fx.fb[fbc as usize][c]; } }
    e
}

static MZ: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(1);   // how many top layers the mouth readout looks at
static HN: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);   // how many delayed copies of the mouth the readout also sees
static HD: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(8);   // delay step in moments
fn feat(hist: &[Vec<u64>], t: usize) -> Vec<u64> {
    let (hn, hd) = (HN.load(std::sync::atomic::Ordering::Relaxed), HD.load(std::sync::atomic::Ordering::Relaxed));
    let mut v = hist[t].clone();
    for k in 1..=hn { if t >= k * hd { v.extend_from_slice(&hist[t - k * hd]); } else { v.extend(std::iter::repeat(0u64).take(hist[t].len())); } }
    v
}
fn mouth(st: &[u64]) -> &[u64] { &st[CELLS - FACE * MZ.load(std::sync::atomic::Ordering::Relaxed)..] }

/// keep each layer's activity between ~2% and ~6% of its signals by nudging that layer's threshold
fn homeo(st: &[u64], hz: &mut [i32; G]) {
    for z in 1..G {
        let on: u32 = st[z * FACE..(z + 1) * FACE].iter().map(|v| v.count_ones()).sum();
        let frac = on as f32 / (FACE * W) as f32;
        if frac > 0.06 { hz[z] += 1; } else if frac < 0.02 { hz[z] -= 1; }
        hz[z] = hz[z].clamp(-40, 40);
    }
}

/// run one stream; teacher=true -> fb from the stream and return per-moment (target, mouth bits); teacher=false -> free running, return what it said
fn run(br: &Brain, ft: &(Vec<u64>, Vec<u64>, Vec<u64>), fx: &Fixed, sm: &Stream, protos: Option<&Readout>, classes: &[u16])
       -> (Vec<(u16, Vec<u64>)>, Vec<(usize, u8)>) {
    let mut st = vec![0u64; CELLS]; let mut nx = vec![0u64; CELLS];
    let (mut rec, mut said) = (vec![], vec![]);
    let (mut fbc, mut left, mut prev) = (0xFFFFu16, 0usize, 0u16);
    let mut hz = [0i32; G]; let mut hist: Vec<Vec<u64>> = Vec::with_capacity(sm.frames.len());
    for t in 0..sm.frames.len() {
        let f = if protos.is_none() { sm.fb[t] } else if left > 0 { fbc } else { 0xFFFF };
        if left > 0 { left -= 1; }
        let e = ear_bits(fx, &sm.frames[t], f);
        br.step(ft, &st, &mut nx, &e, &hz); std::mem::swap(&mut st, &mut nx);
        homeo(&st, &mut hz); hist.push(mouth(&st).to_vec());
        match protos {
            None => { if t % 2 == 0 || sm.target[t] != 0 { rec.push((sm.target[t], feat(&hist, t))); } }
            Some(pr) => {
                let m = feat(&hist, t); let mut best = (0usize, f32::MIN);
                for (ci, (prior, bits)) in pr.iter().enumerate() {
                    let sc: f32 = prior + bits.iter().filter(|(b, _)| m[b / W] >> (b % W) & 1 == 1).map(|(_, w)| w).sum::<f32>();
                    if sc > best.1 { best = (ci, sc); } }
                let c = classes[best.0];
                if c != 0 && c != prev { said.push((t, c as u8)); fbc = c; left = S; }
                prev = c;
            }
        }
    }
    (rec, said)
}

type Readout = Vec<(f32, Vec<(usize, f32)>)>;   // per class: bias, [(bit, weight)] for bits with non-zero weight

/// the mouth learns which active mouth signals mean which class: an averaged perceptron (add the signals to the right class, take them from the
/// wrongly chosen one) - a simple error-driven rule, no gradients through the brain
fn fit_readout(recs: &[(u16, Vec<u64>)], classes: &[u16]) -> Readout {
    let nb = FACE * MZ.load(std::sync::atomic::Ordering::Relaxed) * W * (1 + HN.load(std::sync::atomic::Ordering::Relaxed)); let nc = classes.len();
    let mut w = vec![vec![0f32; nb + 1]; nc]; let mut wsum = vec![vec![0f32; nb + 1]; nc]; let mut cnt = 1f32;
    let idx: Vec<(usize, Vec<usize>)> = recs.iter().map(|(tg, m)| {
        let ci = classes.iter().position(|c| c == tg).unwrap_or(0);
        let mut on = vec![]; for (wi, &v0) in m.iter().enumerate() { let mut v = v0; while v != 0 { let b = v.trailing_zeros() as usize; v &= v - 1; on.push(wi * W + b); } }
        on.push(nb); (ci, on) }).collect();                                      // last 'bit' = always on (bias)
    let rw: f32 = std::env::var("RWEIGHT").ok().and_then(|v| v.parse().ok()).unwrap_or(1.0); let reps: usize = std::env::var("REPS").ok().and_then(|v| v.parse().ok()).unwrap_or(4);
    for _ in 0..reps {
        for (ci, on) in &idx {
            let mut best = (0usize, f32::MIN);
            for c in 0..nc { let s: f32 = on.iter().map(|&b| w[c][b]).sum(); if s > best.1 { best = (c, s); } }
            if best.0 != *ci {
                let u = if classes[*ci] != 0 { rw } else { 1.0 };                      // missing a letter costs more than a false alarm
                for &b in on { w[*ci][b] += u; w[best.0][b] -= u; wsum[*ci][b] += cnt * u; wsum[best.0][b] -= cnt * u; }
            }
            cnt += 1.0;
        }
    }
    (0..nc).map(|c| {                                                           // averaged weights = w - wsum/cnt
        let avg: Vec<f32> = (0..=nb).map(|b| w[c][b] - wsum[c][b] / cnt).collect();
        (avg[nb], (0..nb).filter(|&b| avg[b] != 0.0).map(|b| (b, avg[b])).collect())
    }).collect()
}

fn sim(a: &[u8], b: &[u8]) -> f32 { // letter-match similarity (2*matches/(len a + len b)) via LCS
    if a.is_empty() && b.is_empty() { return 1.0; }
    let mut dp = vec![vec![0usize; b.len() + 1]; a.len() + 1];
    for i in 1..=a.len() { for j in 1..=b.len() { dp[i][j] = if a[i - 1] == b[j - 1] { dp[i - 1][j - 1] + 1 } else { dp[i - 1][j].max(dp[i][j - 1]) }; } }
    2.0 * dp[a.len()][b.len()] as f32 / (a.len() + b.len()) as f32
}

/// fit the mouth on `fit` streams (teacher forced), then score free running on `test` streams: mean letter-match, example
fn evaluate(br: &Brain, fx: &Fixed, fit: &[Stream], test: &[Stream], classes: &[u16]) -> (f32, Readout, String) {
    let ft = br.transposed();
    let recs: Vec<(u16, Vec<u64>)> = fit.par_iter().flat_map(|sm| run(br, &ft, fx, sm, None, classes).0).collect();
    let protos = fit_readout(&recs, classes);
    let res: Vec<(f32, String)> = test.par_iter().map(|sm| {
        let (_, said) = run(br, &ft, fx, sm, Some(&protos), classes);
        let mut tot = 0f32; let mut eg = String::new();
        for (a, b, reply) in &sm.wins { let got: Vec<u8> = said.iter().filter(|(t, _)| *t >= *a && *t < *b).map(|x| x.1).collect();
            tot += sim(&got, reply); if eg.len() < 60 { eg += &format!("'{}'->'{}' ", String::from_utf8_lossy(reply), String::from_utf8_lossy(&got)); } }
        (tot / sm.wins.len() as f32, eg)
    }).collect();
    let mean = res.iter().map(|r| r.0).sum::<f32>() / res.len() as f32;
    (mean, protos, res[0].1.clone())
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let items = load(&a[1]); let minutes: f64 = a.get(2).map(|x| x.parse().unwrap()).unwrap_or(30.0);
    let out = a.get(3).cloned().unwrap_or("brain.bin".into());
    let train: Vec<&Item> = items.iter().filter(|i| i.tag != 7).collect(); let test: Vec<&Item> = items.iter().filter(|i| i.tag == 7).collect();
    let mut s = 12345u64;
    let mut silence = [9f32; 40]; for it in &items { for f in &it.mel { for k in 0..40 { silence[k] = silence[k].min(f[k]); } } }
    let proj = (0..FACE * W).map(|_| { let mut p = [(0u8, 0f32); 3]; for q in p.iter_mut() { *q = ((xs(&mut s) % 40) as u8, if xs(&mut s) & 1 == 1 { 1.0 } else { -1.0 }); } p }).collect();
    let fb = (0..256).map(|_| (0..FACE).map(|_| xs(&mut s) & xs(&mut s) & xs(&mut s) & xs(&mut s) & xs(&mut s)).collect()).collect();
    let fx = Fixed { proj, fb, silence };
    let mut classes: Vec<u16> = vec![0]; for it in &items { for &c in &it.reply { if !classes.contains(&(c as u16)) { classes.push(c as u16); } } }
    println!("{} items ({} train renderings, {} held-out rendering); {} classes; grid {}^3 x {} signals", items.len(), train.len(), test.len(), classes.len(), G, W);
    let mk = |n: usize, its: &[&Item], seed: u64| { let mut s = seed; (0..n).map(|_| make_stream(its, &fx, 3, &mut s)).collect::<Vec<_>>() };
    let fit = mk(48, &train, 1); let guard = mk(12, &train, 2); let held = mk(12, &test, 3);
    MZ.store(std::env::var("MOUTHZ").ok().and_then(|v| v.parse().ok()).unwrap_or(1), std::sync::atomic::Ordering::Relaxed);
    HN.store(std::env::var("HIST").ok().and_then(|v| v.parse().ok()).unwrap_or(0), std::sync::atomic::Ordering::Relaxed); HD.store(std::env::var("HDELAY").ok().and_then(|v| v.parse().ok()).unwrap_or(8), std::sync::atomic::Ordering::Relaxed);
    let mut br = Brain::new(7); println!("LATCH {} latching signals per cell, reset at >= {} inhibitory inputs", br.lmask.count_ones(), 1 << br.lres);
    if std::env::var("PROBE").is_ok() {                                                    // activity + speed of one stream
        let ft = br.transposed(); let sm = &held[0]; let mut st = vec![0u64; CELLS]; let mut nx = vec![0u64; CELLS]; let t = Instant::now(); let mut act = 0u64; let mut mact = 0u64;
        let mut hz = [0i32; G];
        for t2 in 0..sm.frames.len() { let e = ear_bits(&fx, &sm.frames[t2], 0xFFFF); br.step(&ft, &st, &mut nx, &e, &hz); std::mem::swap(&mut st, &mut nx); homeo(&st, &mut hz);
            act += st.iter().map(|v| v.count_ones() as u64).sum::<u64>(); mact += mouth(&st).iter().map(|v| v.count_ones() as u64).sum::<u64>(); }
        let m = sm.frames.len() as f64; let ear: u64 = ear_bits(&fx, &sm.frames[100], 0xFFFF).iter().map(|v| v.count_ones() as u64).sum();
        println!("PROBE: {:.2} ms/moment, mean active {:.1}% of signals, mouth face {:.2}%, ear bits on {:.1}% of the ear face", t.elapsed().as_secs_f64() * 1000.0 / m, act as f64 / m / (CELLS * W) as f64 * 100.0, mact as f64 / m / (FACE * W) as f64 * 100.0, ear as f64 / (FACE * W) as f64 * 100.0);
        return;
    }
    let t0 = Instant::now();
    let (mut best, _, eg) = evaluate(&br, &fx, &fit, &guard, &classes);
    let (h, _, egh) = evaluate(&br, &fx, &fit, &held, &classes);
    println!("start: trained-rendering streams {:.3}  held-out rendering {:.3}   e.g. {} | {}   [{:.1}s]", best, h, eg, egh, t0.elapsed().as_secs_f64());
    let (mut tries, mut kept) = (0, 0); let mut run_avg = best;
    while t0.elapsed().as_secs_f64() < minutes * 60.0 {
        tries += 1; let mut cand = br.clone();
        for _ in 0..1 + xs(&mut s) % 8 {                                                  // flip a few random connection bits
            let w = (xs(&mut s) % (NOFF * W) as u64) as usize; let bit = 1u64 << (xs(&mut s) % 64);
            if xs(&mut s) & 1 == 1 { cand.exc[w] ^= bit; } else { cand.inh[w] ^= bit; }
        }
        if xs(&mut s) % 10 == 0 { let j = (xs(&mut s) % W as u64) as usize; cand.thr[j] = (cand.thr[j] + if xs(&mut s) & 1 == 1 { 1 } else { -1 }).clamp(1, 30); }
        // paired judgement on FRESH streams every try: both brains see the same new streams, so a flip only survives if it really helps
        let nf: usize = std::env::var("NFRESH").ok().and_then(|v| v.parse().ok()).unwrap_or(24);
        let fs = mk(nf, &train, 100_000 + 2 * tries as u64); let es = mk(nf, &train, 100_001 + 2 * tries as u64);
        let (sc, _, _) = evaluate(&cand, &fx, &fs, &es, &classes); let (cur, _, _) = evaluate(&br, &fx, &fs, &es, &classes);
        run_avg = 0.95 * run_avg + 0.05 * cur;
        if sc > cur + 0.003 {                                                              // stage 2: must ALSO win on a second, independent set of fresh streams
            let fs2 = mk(nf, &train, 900_000 + 2 * tries as u64); let es2 = mk(nf, &train, 900_001 + 2 * tries as u64);
            let (sc2, _, _) = evaluate(&cand, &fx, &fs2, &es2, &classes); let (cur2, _, _) = evaluate(&br, &fx, &fs2, &es2, &classes);
            if sc2 > cur2 + 0.003 { br = cand; best = run_avg; kept += 1; }
        }
        if tries % 20 == 0 {
            let (h, _, egh) = evaluate(&br, &fx, &fit, &held, &classes);
            println!("try {:5} kept {:4}  fresh trained-rendering streams (avg) {:.3}  held-out rendering {:.3}  e.g. {}  [{:.1} min]", tries, kept, best, h, egh, t0.elapsed().as_secs_f64() / 60.0);
            let mut f = std::fs::File::create(&out).unwrap();
            for v in br.exc.iter().chain(br.inh.iter()) { f.write_all(&v.to_le_bytes()).unwrap(); }
            for v in br.thr.iter() { f.write_all(&v.to_le_bytes()).unwrap(); }
        }
    }
    println!("done: {} tries, {} kept", tries, kept);
}
