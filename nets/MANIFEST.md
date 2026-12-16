# Net manifest

All nets are RKNUE4, `H=256` unless noted. Always run a net in a folder with a
matching-`H` `rookchess.exe`, because a wrong-`H` binary silently falls back to
the classical eval.

| File | SHA256 (16) | Size | Role / result |
|---|---|---|---|
| `base256_true.bin` | `01493C6D1C24C3C6` | 11.71 MB | Reference base (pre-finetune). Target to beat. |
| `warm_oldpos.bin` | `A66EC97A5D411610` | 11.71 MB | 1 epoch xent on `oldposv8`. Beat base256 by **+87 Elo @20ms** and **+98 Elo @100ms** (accepted). |
| `bake_sf.bin` | `1C095DCB069C2660` | 11.71 MB | 2 epochs, SF loss, lambda 0.9, lr 1e-4, seed 7, init base256, `oldposv8` + `lichess.tsv` (134k rows). Beat `bake_xent` +24 Elo and `warm_oldpos` **+32 Elo**. **Current champion.** |
| `bake_xent.bin` | `25D8AD9CDF374495` | 11.71 MB | 2 epochs, cross-entropy, lambda 0.9, same recipe as `bake_sf`. Control arm. |
| `bake_sf_l05.bin` | `3128E98F312392E8` | 11.71 MB | SF loss, lambda 0.5. **Lost to `bake_sf` by ~57 Elo** (H0 accepted). Do not reuse. |
| `bake_sf_e4.bin` | `D30ACB24D17C950F` | 11.71 MB | SF loss, 4 epochs. **Lost to 2-epoch `bake_sf` by ~15.6 Elo** (overfits). |
| `mix_sf.bin` | `770796A5BE98FCDF` | 11.71 MB | **Misnamed**: continuation of `bake_sf`, 2 more epochs on `oldposv8` + 8.5 MB `lichess` (i.e. 4 epochs, not mixed data). −13 Elo at N=160, CI [−48,+22]; consistent with `bake_sf_e4` overfitting. |
| `nnue_v2.bin` | `B6E326012C191F48` | 11.71 MB | Earlier net B. |
| `256rev.bin` | `F62EB9F647B6EA19` | 11.71 MB | Reverse/experiment net. |
| `base256_rev.bin` | `0768E7B4607A5B27` | 11.71 MB | Reverse/experiment net. |
| `base128_rev.bin` | `0BA94CE21EBE5155` | 6.20 MB | `H=128` experiment. |
| `lic256_nnue.bin` | `F52AFC70D264351D` | 11.71 MB | Lichess-only experiment. |
| `mix256_k05.bin` | `C32A5CDECE4CEAA8` | 11.71 MB | Rejected mix experiment. |
| `mix256_lr03.bin` | `B24D80CAC348873D` | 11.71 MB | Rejected mix experiment. |
| `mix_t80.bin` | `812B610DF1513031` | 11.71 MB | 2 epochs, SF loss, lambda 0.9, `oldposv8` + 8.0M Stockfish `test80` binpack rows @1.0. **+6.1 Elo vs `bake_sf` @20ms**, CI [-17.9,+30.2], LOS 69%, no decision. Not promoted. |
| `mix_t80x3.bin` | `4D1902770F65EAB0` | 11.71 MB | Same recipe with 24.0M `test80` rows (3x). **+4.3 Elo vs `bake_sf` @20ms**, CI [-20.4,+29.1], LOS 63.5%. More test80 data does not help. Not promoted. |
| `mix_lic2018.bin` | `4BD46686AD059FD8` | 11.71 MB | `oldposv8` + 3.50M lichess 2018-01 `[%eval]`-extracted rows @1.0, SF loss lambda 0.9, 2 epochs. **-29.2 Elo vs `bake_sf` @20ms**, CI [-48.4,-10.2], H0 accepted @680 games. Not promoted. |
| `lich2018only.bin` | `4A36FEF2E41A3C99` | 11.71 MB | lichess 2018-01 `[%eval]` corpus alone (same recipe). **-28.7 Elo vs `bake_sf` @20ms**, CI [-53.4,-4.3] @400 games. Corpus itself is weaker than `oldposv8`; not promoted. |
| `mix_lic2018f.bin` | `F22AEBB2C8F2EB82` | 11.71 MB | `oldposv8` + 2.50M lichess 2018-01 `[%eval]` rows filtered (no bullet, no time-forfeit, every=4). **-40.5 Elo vs `bake_sf` @20ms**, CI [-64.3,-17.0], H0 accepted @440 games. Not promoted. |
| `mix_lic2018e2k.bin` | `1CACA1E4ECDBE588` | 11.71 MB | `oldposv8` + 961k lichess 2018-01 `[%eval]` rows, both Elo>=2000, no bullet/flag, every=2. **-38.9 Elo vs `bake_sf` @20ms**, CI [-62.1,-16.0], H0 accepted @440 games. Not promoted. |
| `mix_lic2018_lr4.bin` | `C45E5AC4A7FA1FB3` | 11.71 MB | `oldposv8` + 3.50M lichess 2018-01 `[%eval]` @1.0, SF loss, lambda 0.9, **lr 1e-4** (true bake_sf recipe), seed 7. **+21.1 Elo vs `bake_sf` @20ms @1040 games**, CI [+6.7,+35.6], H1 accepted. **Champion candidate.** |
| `mix_chessmont_lr4.bin` | `77A1AA17BB9B02C8` | 11.71 MB | `oldposv8` + 1.19M chessmont SF-labeled @1.0, lr 1e-4 recipe. **+24.4 Elo vs `bake_sf` @20ms @400**, CI [+0.6,+48.3], LOS 97.7%. |
| `mix_lic2018_chess_lr4.bin` | `375806326D4159E6` | 11.71 MB | `oldposv8` + lich2018 `[%eval]` 3.50M + chessmont_sf 1.19M, lr 1e-4 recipe. **+37.4 Elo vs `bake_sf` @20ms @560 games**, CI [+17.2,+57.8], H1 accepted. **Champion candidate.** |
| `mix_4src_lr4.bin` | `8EBB5AB0B1004EDB` | 11.71 MB | `oldposv8` + lich2018-01 + lich2018-02 `[%eval]` (3.5M ea) + chessmont_sf, lr 1e-4. **+5.7 Elo vs 3-source @20ms @1040**, CI [-9.3,+20.7], no decision. Feb increment inconclusive. |
| `mix_3src_lr2.bin` | `E3CA978AD6897CC2` | 11.71 MB | 3-source recipe at lr 2e-4. **-3.5 Elo vs lr1e-4 candidate @20ms @400**, CI [-27.2,+20.3]. No gain from higher lr. |
| `mix_3src_lr05.bin` | `47ED6B987677BCFF` | 11.71 MB | 3-source recipe at lr 5e-5. **-14.8 Elo vs lr1e-4 candidate @20ms @400**, CI [-38.3,+8.6]. lr 1e-4 is the optimum neighborhood. |
| `mix_5src_lr4.bin` | `150A646B1A5AFB9A` | 11.71 MB | `oldposv8` + lich2018-01/02/03 `[%eval]` (3.5M ea) + chessmont_sf, lr 1e-4. **0.0 Elo vs 3-source @20ms @1040**, CI [-14.9,+14.9]. Extra months add nothing; keep 3-source. |
| `mix_6src_lr4.bin` | `484D051963D55392` | 11.71 MB | 5-source + lich2018-04 `[%eval]` 3.53M, lr 1e-4. **+3.5 Elo vs RKNUE7 @20ms @400**, CI [-22.3,+29.2]. Month scaling saturated. |
| `mix_3src_lic2_lr4.bin` | `01980DA9325152D8` | 11.71 MB | RKNUE7 recipe + repo `lichess2.tsv` (227k chessmont SF labels), lr 1e-4. **+0.9 Elo vs RKNUE7 @20ms @400**. No gain. |
| `mix_t80_lr4.bin` | `9C86A00BFC8D15BB` | 11.71 MB | `oldposv8` + test80 binpack 8.0M rows @1.0, lr 1e-4. **+23.5 Elo vs `bake_sf` @20ms @800**, CI [+6.4,+40.7], LOS 99.6%. (At lr 1e-3 it was +6.1.) |
| `mix_3src_t80_lr4.bin` | `6D796C168909956E` | 11.71 MB | RKNUE7 recipe + test80 8.0M @1.0, lr 1e-4. **+19.8 Elo vs RKNUE7 @20ms**, CI [+6.4,+33.2], H1 accepted @1320 games. @100ms: +8.0 @1040, CI [-5.6,+21.6]. **Champion candidate (RKNUE8).** |
| `mix_3src_t80_apr_lr4.bin` | `841323EC74D80348` | 11.71 MB | Stacked candidate + lich2018-04, lr 1e-4. **0.0 Elo vs stacked @20ms @400**, CI [-23.9,+23.9]. April adds nothing on stack. |
| `mix_3src_t80_may_lr4.bin` | `20CD7B166DB67C5B` | 11.71 MB | Stacked candidate + lich2018-05, lr 1e-4. **-16.5 Elo vs stacked @20ms @400**, CI [-41.5,+8.3]. Months saturated. |
| `mix_3src_t80_lr1e5e10.bin` | `1ABEAFAF1E5410D3` | 11.71 MB | Stacked recipe at lr 1e-5 x 10 epochs. **-6.1 Elo vs stacked candidate @20ms @400**, CI [-29.9,+17.7]. No gain. |
| `mix_3src_t80_lr05e4.bin` | `11E931BE095289EC` | 11.71 MB | Stacked recipe at lr 5e-5 x 4 epochs. **-8.7 Elo vs stacked candidate @20ms @400**, CI [-32.0,+14.5]. lr sweep complete: 1e-4 x2 is optimum. |
| `mix_3src_t80_jun_lr4.bin` | `16A4C8A2CA6FC921` | 11.71 MB | Stacked candidate + lich2018-06, lr 1e-4. **-6.9 Elo vs stacked @20ms @400**, CI [-31.2,+17.3]. Months saturated. |
| `ft_evaldb_lr05.bin` | `BD282CCF08049037` | 11.71 MB | Fine-tune FROM RKNUE8 net on lichess eval-DB prefix (3.04M depth>=20 quiet positions), lambda 1.0, lr 5e-5, 1 epoch. **-48.6 Elo vs RKNUE8 @20ms**, H0 accepted @360 games. Eval-DB distribution hurts play. |
| `mix_stack_evaldb_lr4.bin` | `82F8DA3F14E9BA27` | 11.71 MB | Stacked recipe + evaldb.tsv@0.5 from base256, lr 1e-4. **-18.3 Elo vs RKNUE8 @20ms @400**, CI [-41.8,+5.1]. Eval DB harmful as source too. |
| `camp_*` (batch 1, 10 nets) | see discoveries.txt | 11.71 MB | Hyperparameter dials on stacked recipe vs RKNUE8: seed42 -13.0, lambda.95 +8.7, lambda.8 +8.7, epochs3 -26.1, lr1.5e-4 +6.0@1040, batch2048 +2.6, batch8192 -4.3, wd0 0.0, wd3e-4 +2.0@1040, target-mat.18 -9.6 (all @400 unless noted). None promotable; noise floor ~±13-25. |
| `camp_a6_evaldb01.bin` | `a515dc4ac8cbe21c` | 11.71 MB | Stacked recipe + evaldb.tsv@0.1 (290k rows), lr 1e-4. **+3.9 Elo vs RKNUE8 @20ms @1680 reported games** (extension-phase sample), CI [-7.8,+15.7]. Inconclusive micro-dose. |
| `camp_a6d03.bin` | `5E82EB4C594FD0AC` | 11.71 MB | Stacked + evaldb@0.03 (87k rows), lr 1e-4. **-8.7 Elo vs RKNUE8 @20ms @400**, CI [-33.6,+16.1]. |
| `camp_may03.bin` | `2746AE467BB39704` | 11.71 MB | Stacked + lich2018-05@0.03 (103k rows), lr 1e-4. **-6.1 Elo vs RKNUE8 @20ms @400**, CI [-29.0,+16.8]. Micro-dose months do not help. |
| `camp_combo_l95lr15.bin` | `3A838977E63D5DF2` | 11.71 MB | Stacked with lambda 0.95 + lr 1.5e-4 combo. **-4.3 Elo vs RKNUE8 @20ms @400**, CI [-28.4,+19.7]. Both single-dial positives were noise. |
| `camp_g2b_lamsched.bin` | `30C9D631157CC08E` | 11.71 MB | Stacked with lambda schedule 1.0->0.7 (--lambda-start/end), lr 1e-4. **-0.9 Elo vs RKNUE8 @20ms @400**, CI [-25.9,+24.1]. No gain. |
| `camp_a3_t80full.bin` | `115770114FDFD3FB` | 11.71 MB | Stacked with full-file test80 40M rows, lr 1e-4. **+0.9 Elo vs RKNUE8 @20ms @400**, CI [-23.1,+24.8]. Data scale alone does not help at H256. |
| `camp_g1a_phase2.bin` | `C704DA5686A8C58F` | 11.71 MB | Sequential curriculum: test80/oldpos pretrain -> Jan+chess finetune lr5e-5 x1. **+6.9 Elo vs RKNUE8 @20ms @400**, CI [-17.5,+31.5]. Sub-threshold. |
| `camp_hybrid` (exe only) | `27d2c64` src | — | RKNUE8 net + hybrid_mat=300 (HCE when material imbalance >300cp). **-49.6 Elo vs RKNUE8 @20ms @360**, H0 accepted. Hybrid rejected at this threshold. |
| `camp_a4_deepelite.bin` | `3CB0CE031A1DC2AD` | 11.71 MB | Champion stack + deep_elite_sf@1.0 (1.2M pos, SF16@20k nodes, July2018 elite ≥2000 TC≥180). **+1.0 Elo vs RKNUE8 @20ms @1040** (full 1040-game run), CI [-14.2,+16.2]; segments +17.4@400 / +5.2@400. No decision. Not promoted. |
| `camp_f34_gensfen.bin` | `20168138EF154CA8` | 11.71 MB | Champion stack with gensfen3m@1.0 replacing chessmont_sf (3M nodchip-gensfen self-play pos, depth8 leaf evals, decisive games only; gen 942 rec/s). **+1.7 Elo vs RKNUE8 @20ms @400**, CI [-23.1,+26.6]. No detectable gain. |
| `camp_f37_gensfen_ft.bin` | `5C4B757C2E8E281D` | 11.71 MB | Fine-tune RKNUE8 on gensfen3m ONLY (lr5e-5 x1ep). **-49.0 Elo vs RKNUE8 @20ms @400**, CI [-74.9,-23.5]. Rejected: late single-source fine-tunes drag eval distribution (cf. evaldb ft -48, C23 cont -23.5). |
| `camp_b8_h384.bin` | `2D7FF05B86867F95` | 17.21 MB | H384 warm-expanded from champion (bench-exact at init), finetuned lr1e-4 x2ep on A3 pool (t80_full). **-41.9 @20ms / -24.4 @100ms vs RKNUE8**, both CI excl 0. Rejected as candidate; T7 R1 valley datapoint. K2 fixed-depth test pending. |
| `camp_b7_h512.bin` | `774C1359768AA31C` | 22.72 MB | H512 warm-expanded from champion (bench-exact at init, NPS 224k vs 277k), finetuned lr1e-4 x2ep on A3 pool. **-46.6 @20ms vs RKNUE8**, CI [-72.6,-21.1]. Rejected. T7 R2: held-out MAE 49.8 ≈ champion 49.0 — warm-expansion width buys no SF fidelity in 2 epochs. |
| `camp_t8_lr15.bin` | `65C919E49AB390A5` | 11.71 MB | T8b dose: champion finetune deep_elite-only lr1e-5 x1ep. **-1.7 @20ms @400** (seed31). Inert (MAE 48.8). |
| `camp_t8_lr25.bin` | `353BDA01D8B98FF7` | 11.71 MB | T8b dose lr2e-5 x1ep. **+2.6 @20ms @400**. Inert (MAE 48.9). |
| `camp_t8_lr5.bin` | `ECBD68AA5E60390A` | 11.71 MB | T8b dose lr5e-5 x1ep. **+6.1 @20ms @400**. Inert (MAE 48.7). Gentle SF-label finetune on game positions neither hurts (cf F37 -49) nor moves MAE. |
| `camp_t9b_endpoint.bin` | `F509CAF26A55EF0A` | 11.71 MB | SF-ward endpoint E: champion finetune deep_elite-only lr1e-4 x2ep (SF16 labels, game positions). **+13.0 @20ms @1040** CI [-2.2,+28.3] (first 400: +23.5); **+5.2 @100ms @400** CI [-18.9,+29.4]. Not promoted yet (CIs include 0); fresh-seed resolution (3000@20ms + 1000@100ms) running stage15. |
| `camp_t9b_w50.bin` | `67FA364195F91697` | 11.71 MB | Interp midpoint alpha<->E (w0.5). **+10.4 @20ms @400**. MAE path 49.0/48.5/45.2/43.2/43.2 (w0/.25/.5/.75/1) monotone with Elo rising — no dip on game-position SF path. |
| `camp_soup4.bin` | `7A8AAA9B3886F9C3` | 11.71 MB | K1 uniform soup champion+seed42+c15+c19. **+3.3 @20ms @2000** CI [-7.8,+14.4] (first 1000: +9.0; extension segment -2.4). MAE 48.9 = champion. Soup effect faded — likely ~0-3 true. |
| `camp_e2_febmar.bin` | `4ABCF1B3162FC392` | 11.71 MB | E2a: E finetune Feb+Mar lichess-eval game positions lr1e-4 x1ep. +0.9 @20ms @400 vs E — inert. |
| `camp_g1b_rev.bin` | `32C9E24E0570006A` | 11.71 MB | G1b reverse curriculum: Jan+chessmont (lr1e-4 x2) -> test80 (lr5e-5 x1). **+13.0 @20ms @1040** vs E on seed7 (CI -2.4..+28.5) BUT fresh-seed resolution REJECTED it: seed99 -12.1 @20ms (H0 @1120) and seed100 -30.1 @100ms (H0 @520). Seed7 sample was opening-pool luck. Not promoted. |
| `camp_g1b_deep.bin` | `94D32F1DF7D97190` | 11.71 MB | G1b + deep_elite finisher (lr1e-4 x2). **-9.6 @20ms @400** vs E. Rejected — deep finisher does not stack on G1b (E's edge was recipe+init specific). |
| `camp_e2_scaled.bin` | `C35369C3E27F0C63` | 11.71 MB | K6b per-bucket output rescale (stage21) — DESIGN BUG: fitted slope vs Elo-logit reference (wrong class) shrank output x0.079. **-214.8 @20ms @160** H0-stop. Discarded; corrected slope-ratio version = camp_e2_scaled2 (stage22). |
| `camp_e2_scaled2.bin` | `05B7EBAF2CE9D616` | 11.71 MB | K6c slope-ratio rescale (engine vs SF slopes on identical self-play positions; overall ratio 1.099). **-52.5 @20ms @360** H0-stop vs E. REJECTED — per-bucket factors noise-dominated (bucket0 degenerate clamp x0.5, opening buckets x1.5-1.9) + margin disruption. K6 closed: engine cp scale already sane. |
| `camp_e3_deep2.bin` | `E5458B56EE7AB4CA` | 11.71 MB | E3: RKNUE9 finetune deep_elite2 (Aug2018) lr1e-4 x2ep. **-0.0 @20ms @400** vs RKNUE9 (102-196-102 exact symmetry). Inert — E recipe saturates after one deep_elite round. |
| `camp_e2_scale110.bin` | `4CEA64B8FBC004B3` | 11.71 MB | E output scaled x1.1 (measured slope ratio 1.099). **-9.6 @20ms @400** vs E. Rejected (margin disruption). |
| `camp_e2_scale090.bin` | `F84A3EA6242C067A` | 11.71 MB | E output scaled x0.9 (opposite direction). **-2.6 @20ms @400** vs E. Rejected — scale optimum is at 1.0 (D24 closed). |
| `camp_k4_clip1000.bin` | `D8514D9BB5A7725B` | 11.71 MB | K4 clip1000 full E-pipeline (base+stack -> deep_elite, --clip-cp 1000 both stages). **-3.5 @20ms @400** vs E. Null. |
| `camp_k4_dropcp1000.bin` | `80655506B317D8CC` | 11.71 MB | K4 dropcp1000 full E-pipeline (--drop-cp 1000 both stages). **-24.4 @20ms @400** vs E (penta CI excl 0). Rejected — dropping extreme-cp rows hurts. Stage33 first attempt invalid (operator kill), rerun stage35 valid. |
| `camp_e4_bothdeep.bin` | `D0EA2CF8D43DC98B` | 11.71 MB | E4: RKNUE8 init + deep_elite+deep_elite2 combined lr1e-4 x2ep. **-13.0 @20ms @400** vs E. Rejected (combined-dose from RKNUE8 underperforms sequential E). |
| `camp_e2_deep2.bin` | `E8D980FB3274ED02` | 11.71 MB | E2b: E finetune deep_elite again lr5e-5 x1ep. +3.5 @20ms @400 vs E — inert. E recipe saturated at this data/dose. |
| `camp_w3_h384e6.bin` | `D5A828650231BC6E` | 17.21 MB | H384 from E (warm-expanded, bench-exact), x6ep lr1e-4 on A3 pool WITHOUT deep_elite. depth8 -15.6 / nodes30k -20.0 / 100ms -41.9 vs E; MAE 51.0 (E 43.4). Rejected — wash-out confound (pool erased E specialization). W3b (deep_elite in pool) queued stage17. |
| `camp_w3b_h384e3.bin` | `67F43FCA390E4CA5` | 17.21 MB | H384 from E, x3ep lr1e-4 on A3 pool + deep_elite@1.0. depth8 -31.4 / nodes30k -13.0 / 100ms -34.0 vs E; MAE 48.0 (E 43.1). Rejected — even corrected pool, expansion+finetune damages E more than new units gain at these doses. |
| `camp_w3c_frozen.bin` | `EBC9F144060985ED` | 17.21 MB | H384 from E, old units FROZEN (snapshot+restore verified), head free, x3ep A3+deep_elite. depth8 -13.0 / nodes30k -7.8 / 100ms -45.6 vs E; MAE 46.9. Rejected — free shared head drift is the damage channel (W3d pure-freeze queued stage36). |
| `camp_w3d_frozenhead.bin` | `8A337A7E49260836` | 17.21 MB | H384 from E, PURE freeze (old units + entire head frozen, verified exact), x3ep A3+deep_elite. depth8 -3.5 / nodes30k -8.7 / 100ms -52.5@280 vs E; MAE 46.0. Rejected — expansion path to width closed in all forms; from-scratch test queued stage37. |
| `camp_w5_scratch384.bin` | `46EBE9177BEF5064` | 17.21 MB | H384 FROM SCRATCH, lr7e-4 x8ep on A3+both deeps. depth8 -115 / nodes30k -137 vs E; MAE 54.9. Rejected — scratch recipe at our compute scale lands ~halfway (base+80 est). Width programme CLOSED pending speed breakthrough or programme-scale training. |
| `mix_stack_puz_lr4.bin` | `9FB5758E8C69483B` | 11.71 MB | Stacked recipe + puzzles_sf.tsv@0.3 (295k lichess puzzles labelled SF16@20k nodes), lr 1e-4. **0.0 Elo vs RKNUE8 @20ms @400**, CI [-23.0,+23.0]. Puzzles add nothing. |
| `mix_3src_t80x3_lr4.bin` | `AC74AD3DBF1DEC64` | 11.71 MB | Stacked recipe with test80 24.0M rows (vs 8.0M), lr 1e-4. **-19.1 Elo vs stacked candidate @20ms @400**, CI [-43.8,+5.4]. More test80 rows hurt. |

## Proven match log

| Match | Time | Games | Result |
|---|---|---|---|
| `warm_oldpos` vs `base256_true` | 20 ms | 280 | **+87 Elo**, H1 accepted |
| `warm_oldpos` vs `base256_true` | 100 ms | 240 | **+98 Elo**, H1 accepted |
| `bake_sf` vs `bake_xent` | 20 ms | 400 | **+24 Elo**, no decision (LLR 1.22) |
| `bake_sf` vs `bake_xent` (ext) | 20 ms | 480 | **+19 Elo**, no decision (stopped) |
| `bake_sf_l05` vs `bake_sf` | 20 ms | 320 | **−57 Elo**, H0 accepted |
| `bake_sf_e4` vs `bake_sf` | 20 ms | 400 | **−15.6 Elo**, no decision |
| `bake_sf` vs `warm_oldpos` | 20 ms | 400 | **+32 Elo**, no decision (LLR 1.72) |
| `bake_sf` vs `base256_true` | 100 ms | 240 | **+88.7 Elo**, H1 accepted (LLR 3.49) |
| `warm_oldpos` vs BotEval (`ACA05BFA` + netA) | 20 ms | 400 | **+58 Elo**, no decision (LLR 2.87) |
| `mix_sf` vs `bake_sf` | 20 ms | 160 | **−13 Elo**, CI [−48,+22]; first run invalid (relative exe paths → 240 fake draws) |

| `mix_t80` vs `bake_sf` | 20 ms | 400 | **+6.1 Elo**, CI [-17.9,+30.2], LOS 69%; no decision at max games. |
| `mix_t80` vs `bake_sf` (invalid run) | 20 ms | 240 | Discarded: relative exe paths -> all-`FileNotFound` fake draws. |

| `mix_t80x3` vs `bake_sf` | 20 ms | 400 | **+4.3 Elo**, CI [-20.4,+29.1], LOS 63.5%; no decision at max games. |
| `spsa_run2` theta vs `bake_sf` | 20 ms | 800 | **+0.4 Elo**, CI [-16.4,+17.3], LOS 52%; SPSA drift did not transfer. Defaults stay. |
| `spsa_rknue8_quick` theta vs `RKNUE8` | 20 ms | 400 | **-5.2 Elo**, CI [-30.0,+19.5]; drift does not transfer on the new net either. Defaults stay. |
| `mix_lic2018` vs `bake_sf` | 20 ms | 680 | **-29.2 Elo**, CI [-48.4,-10.2], LOS 0.1%; H0 accepted. |
| `lich2018only` vs `bake_sf` | 20 ms | 400 | **-28.7 Elo**, CI [-53.4,-4.3]; corpus itself weaker (not dilution). |
| `mix_chessmont_lr4` vs `bake_sf` | 20 ms | 400 | **+24.4 Elo**, CI [+0.6,+48.3], LOS 97.7%; no decision at max games. |
| `mix_lic2018_chess_lr4` vs `bake_sf` | 20 ms | 560 | **+37.4 Elo**, CI [+17.2,+57.8], LOS 100%; H1 accepted. |
| `mix_lic2018_chess_lr4` vs `bake_sf` | 100 ms | 400 | **+33.1 Elo**, CI [+12.3,+54.2], LOS 99.9%; no decision at max games (consistent). |
| `mix_4src_lr4` vs `mix_lic2018_chess_lr4` | 20 ms | 1040 | **+5.7 Elo**, CI [-9.3,+20.7], LOS 77.1%; no decision. |
| `mix_5src_lr4` vs `mix_lic2018_chess_lr4` | 20 ms | 1040 | **0.0 Elo**, CI [-14.9,+14.9]; no decision. Extra months saturated. |
| `mix_6src_lr4` vs `RKNUE7` | 20 ms | 400 | **+3.5 Elo**, CI [-22.3,+29.2], LOS 60.4%; no decision. |
| `mix_t80_lr4` vs `bake_sf` | 20 ms | 800 | **+23.5 Elo**, CI [+6.4,+40.7], LOS 99.6%; no decision at max games. |
| `mix_3src_t80_lr4` vs `RKNUE7` | 20 ms | 1040 | **+18.4 Elo**, CI [+3.1,+33.7], LOS 99.1%; no decision (LLR +2.20). |
| `mix_3src_t80_lr4` vs `RKNUE7` (ext) | 20 ms | 1320 | **+19.8 Elo**, CI [+6.4,+33.2], LOS 99.8%; H1 accepted. |
| `mix_3src_t80_lr4` vs `RKNUE7` | 100 ms | 400 | **-0.9 Elo**, CI [-22.2,+20.5]; no decision. Extension running. |
| `mix_3src_t80_lr4` vs `RKNUE7` (ext) | 100 ms | 1040 | **+8.0 Elo**, CI [-5.6,+21.6], LOS 87.6%; no decision. |
| `mix_3src_t80_apr_lr4` vs `mix_3src_t80_lr4` | 20 ms | 400 | **0.0 Elo**, CI [-23.9,+23.9]; no decision. |
| `mix_3src_t80_may_lr4` vs `mix_3src_t80_lr4` | 20 ms | 400 | **-16.5 Elo**, CI [-41.5,+8.3], LOS 9.6%; no decision. |
| `mix_3src_t80_lr1e5e10` vs `mix_3src_t80_lr4` | 20 ms | 400 | **-6.1 Elo**, CI [-29.9,+17.7]; no decision. |
| `mix_3src_t80_lr05e4` vs `mix_3src_t80_lr4` | 20 ms | 400 | **-8.7 Elo**, CI [-32.0,+14.5]; no decision. |
| `mix_3src_t80_jun_lr4` vs `mix_3src_t80_lr4` | 20 ms | 400 | **-6.9 Elo**, CI [-31.2,+17.3]; no decision. |
| `ft_evaldb_lr05` vs `RKNUE8` | 20 ms | 360 | **-48.6 Elo**, CI [-74.8,-22.8], LOS 0.0%; H0 accepted. |
| `mix_stack_evaldb_lr4` vs `RKNUE8` | 20 ms | 400 | **-18.3 Elo**, CI [-41.8,+5.1]; no decision. |
| campaign batch1 (10 experiments) | 20 ms | 400-1040 | All noise vs RKNUE8 stack except epochs3 -26.1. See discoveries.txt. |
| campaign batch2 (C21/C23/A6) | 20 ms | 400-1040 | draw25 +1.7, gentle continuation -23.5, evaldb@0.1 +14.7@1040. |
| `camp_a6_evaldb01` vs `RKNUE8` (ext) | 20 ms | 1680 reported | **+3.9 Elo**, CI [-7.8,+15.7]; no decision. |
| `camp_a6d03` vs `RKNUE8` | 20 ms | 400 | **-8.7 Elo**, CI [-33.6,+16.1]; no decision. |
| `camp_may03` vs `RKNUE8` | 20 ms | 400 | **-6.1 Elo**, CI [-29.0,+16.8]; no decision. |
| `camp_combo_l95lr15` vs `RKNUE8` | 20 ms | 400 | **-4.3 Elo**, CI [-28.4,+19.7]; no decision. |
| `camp_g2b_lamsched` vs `RKNUE8` | 20 ms | 400 | **-0.9 Elo**, CI [-25.9,+24.1]; no decision. |
| `camp_a3_t80full` vs `RKNUE8` | 20 ms | 400 | **+0.9 Elo**, CI [-23.1,+24.8]; no decision. |
| `camp_g1a_phase2` vs `RKNUE8` | 20 ms | 400 | **+6.9 Elo**, CI [-17.5,+31.5]; no decision. |
| `camp_hybrid` (mat300) vs `RKNUE8` | 20 ms | 360 | **-49.6 Elo**, CI [-76.2,-23.5], LOS 0.0%; H0 accepted. |
| `camp_a4_deepelite` vs `RKNUE8` | 20 ms | 1040 | **+1.0 Elo**, CI [-14.2,+16.2]; no decision (max games). Segments +17.4@400 / +5.2@400. |
| `camp_f34_gensfen` vs `RKNUE8` | 20 ms | 400 | **+1.7 Elo**, CI [-23.1,+26.6]; no decision. |
| `camp_f37_gensfen_ft` vs `RKNUE8` | 20 ms | 400 | **-49.0 Elo**, CI [-74.9,-23.5]; rejected. |
| `camp_b8_h384` vs `RKNUE8` | 20 ms | 400 | **-41.9 Elo**, CI [-66.7,-17.5]; rejected. |
| `camp_b8_h384` vs `RKNUE8` | 100 ms | 400 | **-24.4 Elo**, CI [-47.3,-1.6]; rejected (ladder narrows with TC). |
| `camp_b8_h384` vs `RKNUE8` | depth 8 fixed | 400 | **+19.1 Elo**, CI [-4.3,+42.7] (penta [-2.2,+40.6]); inconclusive-positive. |
| `camp_b8_h384` vs `RKNUE8` | depth 10 fixed | 400 | **+10.4 Elo**, CI [-12.4,+33.3] (penta [-10.8,+31.8]); inconclusive-positive. |
| `camp_b7_h512` vs `RKNUE8` | 20 ms | 400 | **-46.6 Elo**, CI [-72.6,-21.1]; rejected. |
| `camp_t8_lr15` vs `RKNUE8` | 20 ms | 400 | **-1.7 Elo**, CI [-25.6,+22.1]; inert (T8b dose). |
| `camp_t8_lr25` vs `RKNUE8` | 20 ms | 400 | **+2.6 Elo**, CI [-21.2,+26.4]; inert (T8b dose). |
| `camp_t8_lr5` vs `RKNUE8` | 20 ms | 400 | **+6.1 Elo**, CI [-17.7,+29.9]; inert (T8b dose). |
| `camp_t9b_endpoint` vs `RKNUE8` | 20 ms | 1040 | **+13.0 Elo**, CI [-2.2,+28.3]; no decision (first 400: +23.5). |
| `camp_t9b_endpoint` vs `RKNUE8` | 100 ms | 400 | **+5.2 Elo**, CI [-18.9,+29.4]; no decision. |
| `camp_t9b_w50` vs `RKNUE8` | 20 ms | 400 | **+10.4 Elo**, CI [-14.2,+35.2]; interp midpoint. |
| `camp_soup4` vs `RKNUE8` | 20 ms | 2000 | **+3.3 Elo**, CI [-7.8,+14.4]; no decision (first 1000: +9.0). |
| `camp_e2_febmar` vs `camp_t9b_endpoint` | 20 ms | 400 | **+0.9 Elo**, CI [-23.4,+25.2]; inert. |
| `camp_g1b_rev` vs `camp_t9b_endpoint` | 20 ms | 1040 | **+13.0 Elo**, CI [-2.4,+28.5] on seed7; fresh-seed99 -12.1 @1120 H0 — REJECTED (seed7 luck). |
| `camp_g1b_rev` vs `camp_t9b_endpoint` | 100 ms | 520 | **-30.1 Elo**, CI [-50.2,-10.2]; H0. |
| `camp_g1b_deep` vs `camp_t9b_endpoint` | 20 ms | 400 | **-9.6 Elo**, CI [-34.0,+14.8]; rejected. |
| `camp_e2_scaled` vs `camp_t9b_endpoint` | 20 ms | 160 | **-214.8 Elo**, CI [-265,-171]; H0 early stop (design bug, see discoveries). |
| `camp_e2_scaled2` vs `camp_t9b_endpoint` | 20 ms | 360 | **-52.5 Elo**, CI [-78.1,-27.5]; H0 early stop. K6 closed. |
| `camp_e3_deep2` vs `camp_t9b_endpoint` | 20 ms | 400 | **-0.0 Elo**, CI [-24.4,+24.4]; exact tie/inert. |
| `camp_e2_scale110` vs `camp_t9b_endpoint` | 20 ms | 400 | **-9.6 Elo**, CI [-33.0,+13.8]; rejected. |
| `camp_e2_scale090` vs `camp_t9b_endpoint` | 20 ms | 400 | **-2.6 Elo**, CI [-27.2,+21.9]; rejected (scale optimum at 1.0). |
| `camp_k4_clip1000` vs `camp_t9b_endpoint` | 20 ms | 400 | **-3.5 Elo**, CI [-26.6,+19.6]; clip1000 null. |
| `camp_k4_dropcp1000` vs `camp_t9b_endpoint` | 20 ms | 400 | **-24.4 Elo**, CI [-48.6,-0.4] (penta [-46.9,-2.1]); rejected. |
| `camp_k3_caphist` (E net, w=1) vs control exe | 20 ms | 400 | **-5.2 Elo**, CI [-31.1,+20.6]; caphist null (exe-only). |
| `camp_k4_clip1000` vs `camp_t9b_endpoint` | 20 ms | 400 | **-3.5 Elo**, CI [-26.6,+19.6]; clip1000 null. |
| `camp_k4_dropcp2000` (=E net) vs `camp_t9b_endpoint` | 20 ms | 400 | **+39.3 Elo** CI [+15.9,+63.0] — ARTIFACT: identical nets (filter no-op on corpora), exe A/B anomaly under replication stage30. |
| `camp_e4_bothdeep` vs `camp_t9b_endpoint` | 20 ms | 400 | **-13.0 Elo**, CI [-37.2,+11.0]; rejected. |
| `camp_e2_deep2` vs `camp_t9b_endpoint` | 20 ms | 400 | **+3.5 Elo**, CI [-20.5,+27.5]; inert. |
| `camp_w3_h384e6` vs `camp_t9b_endpoint` | depth 8 fixed | 400 | **-15.6 Elo**, CI [-40.2,+8.8]; wash-out recipe. |
| `camp_w3_h384e6` vs `camp_t9b_endpoint` | nodes 30000 fixed | 400 | **-20.0 Elo**, CI [-43.8,+3.6]; wash-out. |
| `camp_w3_h384e6` vs `camp_t9b_endpoint` | 100 ms | 400 | **-41.9 Elo**, CI [-66.3,-17.9]; rejected. |
| `camp_b8_h384` vs `camp_t9b_endpoint` | 250 ms | 400 | **-30.5 Elo**, CI [-51.0,-10.1]; crossover >250ms vs E (B8 lineage: old champ). |
| `camp_w3b_h384e3` vs `camp_t9b_endpoint` | depth 8 fixed | 400 | **-31.4 Elo**, CI [-55.6,-7.4]; rejected. |
| `camp_w3b_h384e3` vs `camp_t9b_endpoint` | nodes 30000 fixed | 400 | **-13.0 Elo**, CI [-35.4,+9.2]; rejected (point). |
| `camp_w3b_h384e3` vs `camp_t9b_endpoint` | 100 ms | 400 | **-34.0 Elo**, CI [-56.5,-11.7]; rejected. |
| `camp_w3c_frozen` vs `camp_t9b_endpoint` | depth 8 fixed | 400 | **-13.0 Elo**, CI [-36.2,+10.0]; frozen-old rejected. |
| `camp_w3c_frozen` vs `camp_t9b_endpoint` | nodes 30000 fixed | 400 | **-7.8 Elo**, CI [-30.9,+15.2]; frozen-old rejected. |
| `camp_w3c_frozen` vs `camp_t9b_endpoint` | 100 ms | 360 | **-45.6 Elo**, CI [-70.1,-21.5]; H0 early stop. |
| `camp_w3d_frozenhead` vs `camp_t9b_endpoint` | depth 8 fixed | 400 | **-3.5 Elo**, CI [-25.8,+18.9]; pure-freeze rejected. |
| `camp_w3d_frozenhead` vs `camp_t9b_endpoint` | nodes 30000 fixed | 400 | **-8.7 Elo**, CI [-31.6,+14.1]; pure-freeze rejected. |
| `camp_w3d_frozenhead` vs `camp_t9b_endpoint` | 100 ms | 280 | **-52.5 Elo**, CI [-79.9,-25.8]; H0 early stop. |
| `camp_w5_scratch384` vs `camp_t9b_endpoint` | depth 8 fixed | 400 | **-115.2 Elo**, CI [-155.8,-77.5]; scratch insufficient. |
| `camp_w5_scratch384` vs `camp_t9b_endpoint` | nodes 30000 fixed | 400 | **-137.0 Elo**, CI [-180.5,-97.2]; scratch insufficient. |
| `camp_b8_h384` vs `camp_t9b_endpoint` | depth 8 fixed | 400 | **-17.4 Elo**, CI [-39.8,+4.9]; B8 depth edge was vs old champ only. |
| `camp_b8_h384` vs `camp_t9b_endpoint` | nodes 30000 fixed | 400 | **+3.5 Elo**, CI [-20.0,+27.0]; inconclusive. |
| `camp_c13_lambda08` vs `camp_t9b_endpoint` | 100 ms | 400 | **-14.8 Elo**, CI [-36.0,+6.4]; K8 ladder. |
| `camp_c12_lambda095` vs `camp_t9b_endpoint` | 100 ms | 400 | **-21.7 Elo**, CI [-43.6,-0.1]; K8 ladder. |
| `camp_g1a_phase2` vs `camp_t9b_endpoint` | 100 ms | 400 | **-6.1 Elo**, CI [-28.7,+16.4]; K8 ladder. |
| `camp_b8_h384` (old exe) vs `camp_t9b_endpoint` | 100 ms | 320 | **-42.6 Elo**, CI [-66.9,-18.6]; H0 early stop. |
| `camp_b8_fast` (AVX2 exe, same net) vs `camp_t9b_endpoint` | 100 ms | 280 | **-50.0 Elo**, CI [-76.6,-23.9]; H0 early stop. AVX2 = +2% speed only. |
| `mix_stack_puz_lr4` vs `RKNUE8` | 20 ms | 400 | **0.0 Elo**, CI [-23.0,+23.0]; no decision. |
| `mix_3src_t80x3_lr4` vs `mix_3src_t80_lr4` | 20 ms | 400 | **-19.1 Elo**, CI [-43.8,+5.4]; no decision. |
| `mix_3src_lic2_lr4` vs `RKNUE7` | 20 ms | 400 | **+0.9 Elo**, CI [-23.4,+25.2]; lichess2.tsv extra source adds nothing. |
| `mix_lic2018f` vs `bake_sf` | 20 ms | 440 | **-40.5 Elo**, CI [-64.3,-17.0], LOS 0.0%; H0 accepted. Filters/spacing did not help. |
| `mix_lic2018_lr4` vs `bake_sf` | 20 ms | 1040 | **+21.1 Elo**, CI [+6.7,+35.6], LOS 99.8%; H1 accepted. |

## Search parameters

Every search constant in `src/search.rs` is a runtime knob exposed through
`setoption name Params value name=value,...`; the `params` UCI command dumps the
current values, and `tools/spsa.py` tunes them. SPSA run 2 (14 knobs, 24 x 240
games, sign updates) converged to `rfp_margin 66`, `razor_margin 236`,
`nmp_eval_div 100`, `lmp_base 4`, ... but that theta scored **+0.4 Elo vs RKNUE6
over 800 games** (CI [-16.4, +17.3]) — not promoted. Defaults remain.
A quick re-check on RKNUE8 (12 x 240 games, seed 999) drifted to
`futility_slope 63`, `see_quiet_margin 16`, `aspiration_max 351`, ... and scored
**-5.2 Elo vs stock RKNUE8 @20ms @400 games** — also not promoted. The hand-set
defaults are at a local optimum for both nets; SPSA self-play drift is noise.

Hybrid NNUE/HCE switch by material imbalance (H4, same net both sides): **-49.6 Elo @360 games**, CI [-76.2,-23.5], H0 accepted. Dead end.

## Shipping

**RKNUE9** ships `camp_t9b_endpoint.bin` (`F509CAF26A55EF0A`): champion RKNUE8
fine-tuned on deep_elite_sf (SF16@20k labels on July-2018 elite game positions,
1.2M) at lr1e-4 x2ep. The UCI ID is `RookChess-RKNUE9`; the file magic stays
`RKNUE4` for compatibility.
`engines/RKNUE9/` holds the release exe (`E3A333A0408D4F2A`) and `nnue.bin`
(bench 561113 nodes, signature `5d5b17e29b0f090a` clean folder; bot-dir bench
548581/`14b54e4d48abf601` with book/TB); a copy of the net sits at
the repo root as `nnue.bin`. The lichess bot (`RookLichess/lichess-bot/engines/`)
is synced to the same exe+net, gm2001 book untouched; previous bot files are
backed up as `*.bak-616A70E7` / `*.bak-6D796C16`.
RKNUE9 beat RKNUE8 **+10.5 Elo @20ms pooled @4040** (fresh-seed 3000 alone
+9.6, CI [+0.6,+18.7] excl 0) and **+6.2 @100ms pooled @1400** (non-negative).
Promoted 2026-12-15.

**RKNUE8** (`mix_3src_t80_lr4.bin`, `6D796C168909956E`, `engines/RKNUE8/`) is
kept intact as rollback. It beat RKNUE7 **+19.8 Elo @20ms** (H1 accepted @1320
games) and +8.0 @100ms (@1040).

**RKNUE6** (`bake_sf.bin`, `1C095DCB069C2660`, `engines/RKNUE6/`) is kept intact
as rollback. RKNUE7 beat it **+37.4 Elo @20ms** (H1 @560 games) and **+33.1 @100ms** (@400).
`engines/RKNUE7/` is likewise kept intact as rollback.
