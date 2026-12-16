# RookChess net lineage — promotions and recipes

All shipped nets are format `RKNUE4` (magic `RKNUE4\0\0`), HalfKA, `H=256`
unless noted. A net must run in a folder with a matching-`H` `rookchess.exe`
(wrong H = silent classical-eval fallback; verify with `bench`).

Promotion rule (current): SPRT vs reigning champion; promote only on
H1 acceptance or 95% CI excluding 0, confirmed on a **fresh seed**, and
non-negative at 100 ms (H8 both-TC rule).

## The promotion chain

| Version | Net file | SHA256 (16) | How it was made (recipe) | Evidence |
|---|---|---|---|---|
| base | `base256_true.bin` | `01493C6D1C24C3C6` | Reference base net. Pre-finetune starting point for most recipes. | — |
| (step) | `warm_oldpos.bin` | `A66EC97A5D411610` | 1 epoch cross-entropy on `oldposv8.tsv` from base. | +87 @20ms, +98 @100ms vs base (H1) |
| **RKNUE6** | `bake_sf.bin` | `1C095DCB069C2660` | 2 epochs, SF loss, lambda 0.9, lr 1e-4, seed 7, init base256_true. Sources: `oldposv8` + `lichess.tsv` (134k rows). | +24 vs `bake_xent` control; +32 vs `warm_oldpos`; +88.7 @100ms vs base (H1). **Champion.** Lambda 0.5 variant lost −57; 4 epochs lost −15.6 (overfit). |
| **RKNUE7** | `mix_lic2018_chess_lr4.bin` | `375806326D4159E6` | RKNUE6 recipe, init `base256_true`, lr 1e-4 x2ep. Sources: `oldposv8` + lichess 2018-01 `[%eval]` 3.50M + `chessmont_sf` 1.19M (SF-labelled games). | +37.4 @20ms @560 (H1), +33.1 @100ms @400 vs RKNUE6. Decisive adds measured individually: lich2018-only-at-lr1e-4 +21.1 (H1), chessmont-only +24.4. At the trainer-default lr 1e-3 the same data *loses* (−29…−40). **Champion.** |
| **RKNUE8** | `mix_3src_t80_lr4.bin` | `6D796C168909956E` | RKNUE7 recipe + test80 8.0M rows @1.0 (init base256_true, lr 1e-4 x2ep, seed 7). | +19.8 @20ms @1320 (H1), +8.0 @100ms @1040 vs RKNUE7. **Champion.** |
| **RKNUE9** | `camp_t9b_endpoint.bin` | `F509CAF26A55EF0A` | RKNUE8 fine-tuned on `deep_elite_sf.tsv` ONLY (1.2M positions: July-2018 games, both Elo>=2000, TC>=180s, no time-forfeits, SF16 @20,000 nodes), lr 1e-4 x2ep, init RKNUE8. | +23.5 @400 → +13.0 @1040 → fresh-seed 3000 **+9.6 CI [+0.6,+18.7]**; pooled @4040 **+10.5**; @100ms pooled 1400 **+6.2**. Promoted 2026-12-15. **Current champion, live on the lichess bot.** Bench (clean folder): 561113 nodes / `5d5b17e29b0f090a`; exe `E3A333A0408D4F2A`. |

Estimated Elo chain @20ms (not one direct match): RKNUE6 ≈ +139.5 vs base
(RKNUE7 measured +37.4 over it, RKNUE8 +19.8 over RKNUE7, RKNUE9 +10.5 pooled
over RKNUE8) → **RKNUE9 ≈ +207 vs `base256_true`**.

## Champion recipes, verbatim

Common trainer settings (all promotions): `--batch 4096 --loss sf --lambda 0.9
--seed 7 --threads 3 --force-save`. LR is the single most sensitive knob:
1e-4 optimum; 1e-3 catastrophic (−29…−57); 5e-5/1e-5 worse; 2e-4 tie.

- **RKNUE7**: `--init nets/base256_true.bin --lr 1e-4 --epochs 2`, sources
  `data/tsv/oldposv8.tsv`, `lich2018_eval.tsv@1.0` (3.5M), `chessmont_sf.tsv@1.0` (1.19M).
- **RKNUE8**: RKNUE7 + `t80_real.tsv@1.0` (8.0M Stockfish test80 binpack rows).
- **RKNUE9**: `--init nets/mix_3src_t80_lr4.bin --lr 1e-4 --epochs 2`, source
  `deep_elite_sf.tsv@1.0` only (1.2M, July-2018 elite games labelled SF16@20k).

Trainer determinism: same recipe + seed retrains **bit-identically**
(verified: retrain hash = champion hash). Seed variance is real (seed42 ≈ −13).

## Dead ends (measured; do not repeat without new evidence)

- **More lichess months stacked**: Feb +5.7, Mar 0.0, Apr 0.0, May −16.5, Jun −6.9 @20ms — saturated.
- **test80 dose**: 24M rows −19.1 vs 8M; full 40M +0.9 (inconclusive). 8M is the dose.
- **Lichess eval DB** (analysis positions): fine-tune −48.6, stacked@0.5 −18.3, @0.1 inconclusive-positive-then-null, @0.03 −8.7. Distribution poisons play despite accurate evals.
- **Gensfen (nodchip depth-8 self-play)**: stacked +1.7, fine-tune −49.0. Positions+weak labels don't help.
- **Puzzles** (SF20k, stacked @0.3): 0.0.
- **Hyperparameter dials** (C12–C23, ~20 nets): all within noise of RKNUE8 except epochs=3 (−26.1, rejected) and gentle continuation (−23.5). Lambda/batch/wd/target tweaks: null.
- **SPSA search tuning**: washed out twice (+0.4 @800, −5.2 @400). Hand defaults are a local optimum.
- **Hybrid NNUE/HCE switch** (SF 2020 trick): −49.6, H0 accepted. Our classical eval is too weak to inherit SF's trick.
- **Global output rescale** (x1.1: −9.6; x0.9: −2.6; per-bucket: −52.5): scale optimum is at 1.0.
- **Soup of same-recipe nets**: +3.3 @2000 — faded to ~0.
- **Curricula**: G1a forward +6.9@400 (noise), G1b reverse +13.0@1040 on seed7 but **−12.1/−30.1 on fresh seeds** (H0) — opening-pool luck. Deep-elite finisher on G1b: −9.6. E4 (both elite months from RKNUE8): −13.0. E3 (second elite round on RKNUE9): −0.0 exact tie. **The E recipe is a one-shot.**
- **Label hygiene**: clip1000 −3.5 (null); drop |cp|>1000 −24.4 (hurts); drop-check/drop-cp2000 are no-ops (the labeller already excludes those rows).
- **Search features**: continuation history −16.5, capture history −5.2 (both parked default-off; countermove already existed). Hybrid eval and SPSA: dead.

## Width (H384/H512) — measured, currently closed

- Warm-expansion (zero-insert new units, bench-exact at init) + fine-tune:
  loses to its H256 base at fixed depth in every form (unfrozen, frozen-old-units,
  pure-freeze with frozen head): −3.5…−41.9 depending on recipe/TC.
- From-scratch H384 (lr 7e-4 × 8ep, all SF game data): −115 @depth8 vs RKNUE9 —
  lands ~halfway; our compute/data scale can't finish a scratch wide net.
- Speed tax (interleaved probe, middlegame depth10): per-node cost
  H256 ≈ 1.44 µs, H384 ≈ 1.70 µs (**+18–20% speed needed**), H512 ≈ 1.92 µs (+33%).
  Explicit AVX2 accumulator updates buy only ~+2% (already auto-vectorized);
  the tax is FT memory traffic. i8 FT weights is the untested lever.
- B8 note: H384 from the *old* champion beat it at fixed depth (+19.1/+10.4)
  — width quality is real, but it loses to RKNUE9 even at fixed depth (−17.4).

## Threads (free Elo, already applied)

Fixed-depth bench scaling is 1.00×, but at fixed movetime Threads4-vs-1 =
**+211 Elo @100ms** (isolated, workers=1): nodes/move 194k vs 46k, depth +1.0.
Bot config: Threads=3, concurrency=3 (1 game reserved for humans) — captures
most of the gain; T3→T4 adds nodes but no depth and oversubscription risk.

## Measurement rules (learned the hard way)

- 400 games @20ms ≈ ±24 Elo CI; resolving +5–8 needs ~3,000–5,000 games.
- Always confirm on a **fresh seed** — same-seed samples flatter by ~+10–20
  (G1b seed7 +13.0 → fresh −12.1; identical-net +39.3 fluke).
- SPRT resume-file segment totals can mislead: verify cumulative counts.
- Bench in the engine's own folder (cwd) — repo-root `nnue.bin` loads first otherwise.
- Wrong-H nets silently fall back to classical eval; bench-check after staging.

## Key files

- `lab.txt` — full experiment backlog (A–L) with status marks and the MAIN MISSION
  analysis (α/β/γ theory, T7–T9 tests).
- `discoveries.txt` — per-experiment verdict log (canonical results).
- `nets/MANIFEST.md` — every net's hash, recipe, and match log.
- `engines/RKNUE9/` — current champion exe+net. Rollbacks: `engines/RKNUE8/`,
  `engines/RKNUE7/`, `engines/RKNUE6/` kept intact.
- Bot: `RookLichess/lichess-bot/engines/` (synced 2026-12-15, gm2001 book untouched,
  backups `*.bak-616A70E7` / `*.bak-6D796C16`).
