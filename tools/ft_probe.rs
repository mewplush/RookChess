//! M0a (Rook Elite Phase 0): FT accumulator update cost probe.
//! Simulates incremental NNUE accumulator updates at several widths:
//! one move = 2 feature updates (remove-from + add-to) per accumulator.
//! Dual-perspective nets update two accumulators per move.
//! Run: rustc -O tools/ft_probe.rs -o ft_probe && ./ft_probe
use std::hint::black_box;
use std::time::Instant;

fn bench(dim: usize, accumulators: usize, moves: u32) -> (f64, f64) {
    // Fake weight table: 8192 features x dim i16, pseudo-random.
    let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 32) as u16
    };
    let feats = 8192usize;
    let mut w = vec![0i16; feats * dim];
    for v in w.iter_mut() {
        *v = (next() % 200) as i16 - 100;
    }
    let mut accs = vec![vec![0i16; dim]; accumulators];
    let t0 = Instant::now();
    for _ in 0..moves {
        for a in accs.iter_mut() {
            for _ in 0..2 {
                let f = (next() as usize) % feats;
                let row = &w[f * dim..(f + 1) * dim];
                for i in 0..dim {
                    a[i] = a[i].wrapping_add(row[i]);
                }
                black_box(&*a);
            }
        }
    }
    let dt = t0.elapsed().as_secs_f64();
    let rows = moves as f64 * 2.0 * accumulators as f64;
    (dt * 1e9 / rows, dt)
}

fn main() {
    let moves = 400_000u32;
    for (label, dim, accs) in [
        ("single H256 (current)", 256usize, 1usize),
        ("single H512", 512, 1),
        ("dual 1024 (SF19 L1)", 1024, 2),
        ("dual 512 (Tier A scaled)", 512, 2),
    ] {
        let (ns_per_row, secs) = bench(dim, accs, moves);
        let ns_per_move = ns_per_row * 2.0 * accs as f64;
        println!(
            "{label:26} {ns_per_row:7.1} ns/row  {ns_per_move:8.1} ns/move  ({secs:.2}s for {moves} moves)"
        );
    }
}
