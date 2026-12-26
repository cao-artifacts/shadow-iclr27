# T6: projected-only correction and sink controls for Section 4.4

Round-2 Task 6 (brief: `docs/planning/task6_brief.md`). Test split, 5120 windows (2240 Llama-3.2-3B, 2880 Qwen3-8B-Base), 20 task:seq clusters per model. All statistics follow the S21/S22 conventions: b4 cluster means (clusters equal within task, tasks equal) with 95% cluster-bootstrap intervals (2000 resamples, seed 202609102); closures and shares are ratios of cluster means with jointly resampled intervals; paired differences are per-window differences. Rules were frozen in `results/round2/T6/rules.frozen.json` (sha256 `771e61ef22fe1a58...`) before the pilot and were not changed. Errors are mean L2/Vmax over the 32 rows of a window against dense attention unless stated. Notation: H = top N/128 history keys by anchor mass (the S21 gate set); S = sequence positions 0-3; H' = top N/128 keys among positions >= 4; closure g(X) = (E[P2] - E[X]) / (E[P2] - E[diag]); g_ee uses the arm 'full logits on H, e^t elsewhere' (gate128_exactexp) as the endpoint.

## 1. Reproduction check

- **Pilot, before any new arm was trusted.** Both copied analyzers were run on 160 test windows drawn at random over all tasks, sequences and layers (`capsweep --sample-windows 160 --sample-seed 20260925`; 80 Llama + 80 Qwen windows), with the full-sweep settings.
  - `t6a_projected` (float64) against `results/round1/S21/e3_kernels/<model>/summary.jsonl`: for `diag`, `p2`, `gate128_p2`, `gate128_exactexp` and `gate128_zero`, the largest relative difference of the per-window `err_mean` and `err_median` is 0.0e+00 and 0.0e+00 (tolerance 1e-10), and every per-row error equals the archived per-row npz (`<archive>/results/round1/S21/e3_kernels`, read only) bit for bit. `h_dense`, `h_diag` and the error of P2 against the diagnostic are also bitwise equal; the anchor-weighted kernel errors agree to 4.2e-16 relative (window means; the archived values were summed over the two signs of t separately). Pilot: PASSED.
  - `t6b_basis` (float32 attention, float64 spectra, S22 settings) against `results/round1/S22/b6_subspace/test`: `local.r8`, `global.r8`, `anchor_only.r0` and the restricted bases at N/128 and N/64 give identical `err_mean`, and `J_trace`, `J_gap8_rel`, the anchor masses, captures, energy shares and angles are identical (largest difference 0.0e+00). Pilot: PASSED.
- **Full sweeps.** The same comparisons hold on all 5120 windows of each sweep (sweep A: largest relative `err_mean` difference 0.0e+00, per-row errors bitwise equal; sweep B: largest difference 0.0e+00). At the aggregate level, the cluster means and intervals of `p2`, `diag`, `gate128_p2`, `gate128_exactexp`, `gate128_zero` and the closure of `gate128_p2` (.95357 / .94414) equal `results/round1/S21/e3_kernels/aggregate.json` exactly, and the S22 cluster means (restricted .0223/.0289, full-history .0205/.0268, global .0430/.0487) and median captures (.978/.985) are reproduced. Aggregate checks PASSED.
- **Same key sets in both sweeps.** H and H' chosen with float64 anchor weights (sweep A) and float32 weights (sweep B, as S22) coincide in every window (largest anchor-mass difference 0.0e+00).
- **Indexing of positions 0-3.** `capsweep.Ctx.dense` takes the history keys as `kh = k[:start]`, and the captures hold Q/K/V for every position of the input from its first token (`code/main_campaign/code/runpod_capture.py`: one native prefill of the whole sequence; `input_tokens = n`). On six capture files the key tensor has exactly as many rows as the input ids whose sha256 matches the capture plan (llama.niah_4: K has 16384 rows = input_tokens 16384 = 16384 input ids, first ids [128000, 4518, 279, 21765]; llama.fwe_5: K has 16384 rows = input_tokens 16384 = 16384 input ids, first ids [128000, 2568, 4339, 1193]; ...; `results/round2/T6/tmp/indexing_check.json`). History index j is therefore sequence position j. Position 0 is the Llama BOS token (id 128000); Qwen3-8B-Base inputs have no BOS token, so on Qwen positions 0-3 are the first four text tokens. As a data check, the pooled median over rows of the dense history-conditional mass of positions 0-3 is .827 (Llama) and .356 (Qwen), the values .83 and .36 that the paper quotes from S25.
- **Weighted-kernel bound (implementation check).** Proposition 'Weighted kernel error' holds in every row of every arm and window, in the dense version (error vs dense) and the projected version (error vs diagnostic): 0 violations.
- **Unit tests.** `code/round2/T6/tests_t6.py` (synthetic windows): 10/10 checks pass.

## 2. T6a: projected-only correction

Same window, anchor decomposition, local rank-8 basis, H, normalization and in-block keys as S21. Arms A-E follow the review's notation (review.md F.1).

| arm | on H | elsewhere | Llama error [CI] | vs diag | g [CI] | g_ee | Qwen error [CI] | vs diag | g [CI] | g_ee |
|---|---|---|---|---|---|---|---|---|---|---|
| A `p2` | P2(t) | P2(t) | .0695 [.0669, .0723] | .0626 | - | - | .0653 [.0625, .0679] | .0523 | - | - |
| B `gate128_p2_projexact` (new) | e^t | P2(t) | .0259 [.0248, .0272] | .0108 | .890 [.885, .894] | .832 | .0339 [.0329, .0350] | .0133 | .815 [.803, .825] | .717 |
| C `gate128_p2` | e^x (full logits) | P2(t) | .0228 [.0218, .0238] | .0147 | .954 [.947, .962] | .892 | .0290 [.0278, .0301] | .0195 | .944 [.930, .958] | .832 |
| D `diag` | e^t | e^t | .0205 [.0197, .0215] | .0000 | - | - | .0268 [.0259, .0278] | .0000 | - | - |
| E `gate128_exactexp` | e^x | e^t | .0172 [.0164, .0180] | .0065 | 1.069 [1.064, 1.075] | 1.000 | .0216 [.0206, .0226] | .0098 | 1.135 [1.124, 1.148] | 1.000 |
| `gate128_zero` | e^x | 1 (zero order) | .0272 [.0261, .0282] | .0186 | .865 [.853, .877] | .809 | .0338 [.0326, .0350] | .0242 | .819 [.802, .834] | .721 |

| model | closure of B | closure of C | share of C's reduction reproduced by B | E[B] - E[C] | E[B] - E[C], vs diag | g_ee of B | g_ee of C |
|---|---|---|---|---|---|---|---|
| Llama-3.2-3B | .890 [.885, .894] | .954 [.947, .962] | .933 [.927, .938] | +.0031 [+.0028, +.0035] | -.0039 [-.0043, -.0036] | .832 [.827, .837] | .892 [.888, .896] |
| Qwen3-8B-Base | .815 [.803, .825] | .944 [.930, .958] | .863 [.851, .874] | +.0050 [+.0047, +.0053] | -.0062 [-.0066, -.0059] | .717 [.703, .731] | .832 [.822, .840] |

Share of C's reduction reproduced by B = (E[A] - E[B]) / (E[A] - E[C]). Anchor-weighted kernel error Gamma_i/M_i of the weighted-kernel proposition (cluster means of the window mean over rows 1-31; 'dense' against e^{u^T w}, 'projected' against e^t; 'on H' is the part over the keys of H):

| arm | Llama dense | dense, on H | projected | projected, on H | Qwen dense | dense, on H | projected | projected, on H |
|---|---|---|---|---|---|---|---|---|
| A p2 | .447 | .280 | .355 | .284 | .556 | .292 | .414 | .288 |
| B projexact | .210 | .043 | .071 | .000 | .364 | .099 | .126 | .000 |
| C gate128_p2 | .167 | .000 | .135 | .064 | .265 | .000 | .335 | .208 |
| D diag | .185 | .043 | .000 | .000 | .357 | .099 | .000 | .000 |
| E gate128_exactexp | .142 | .000 | .064 | .064 | .258 | .000 | .208 | .208 |

## 3. T6b-1: sink controls (positions 0-3)

Every arm keeps P2 on the keys it does not make exact. 'Full logits' makes its exact set exact with e^x (the paper's intervention); 'projected' uses e^t there. survival = (E[sink only] - E[H u S]) / (E[P2] - E[H]): the share of the gate's measured reduction that remains when positions 0-3 are exact in both arms; incremental closure = the same numerator over E[P2] - E[diag]; sink share = (E[P2] - E[sink only]) / (E[P2] - E[H]); sink-controlled closure = (E[sink only] - E[H u S]) / (E[sink only] - E[endpoint]) with positions 0-3 exact in the endpoint too (full logits: e^x on S and e^t elsewhere; projected: diag).

**Full logits on the exact set (primary)**

| model | error: sink only | H | H u S | H minus S | endpoint | closure: sink only | H | H u S | H minus S |
|---|---|---|---|---|---|---|---|---|---|
| Llama-3.2-3B | .0540 | .0228 | .0226 | .0372 | .0200 | .316 [.294, .340] | .954 | .958 | .660 [.639, .681] |
| Qwen3-8B-Base | .0492 | .0290 | .0287 | .0403 | .0262 | .418 [.396, .446] | .944 | .951 | .651 [.629, .673] |

| model | E[sink only] - E[H u S] | incremental closure | survival | sink share | sink-controlled closure |
|---|---|---|---|---|---|
| Llama-3.2-3B | +.0314 [+.0306, +.0322] | .641 [.622, .662] | .673 [.650, .696] | .332 [.309, .354] | .922 [.912, .933] |
| Qwen3-8B-Base | +.0205 [+.0196, +.0213] | .533 [.507, .557] | .565 [.537, .587] | .443 [.421, .471] | .891 [.870, .913] |

**e^t on the exact set (projected version)**

| model | error: sink only | H | H u S | H minus S | endpoint | closure: sink only | H | H u S | H minus S |
|---|---|---|---|---|---|---|---|---|---|
| Llama-3.2-3B | .0545 | .0259 | .0259 | .0396 | .0205 | .306 [.286, .326] | .890 | .891 | .612 [.592, .631] |
| Qwen3-8B-Base | .0498 | .0339 | .0339 | .0443 | .0268 | .401 [.380, .426] | .815 | .817 | .545 [.530, .561] |

| model | E[sink only] - E[H u S] | incremental closure | survival | sink share | sink-controlled closure |
|---|---|---|---|---|---|
| Llama-3.2-3B | +.0286 [+.0279, +.0294] | .585 [.566, .605] | .658 [.636, .680] | .344 [.321, .366] | .843 [.837, .850] |
| Qwen3-8B-Base | +.0160 [+.0151, +.0168] | .416 [.397, .433] | .510 [.484, .533] | .492 [.470, .518] | .694 [.680, .705] |

Key sets (per window; medians over windows, cluster means in parentheses):

| model | windows with pos. 0-3 in H: 0 / 1 / 2 / 3 / 4 | anchor mass of S | of H | of H minus S | of H' | share of H's mass on S | row median of dense history mass on S / H / H' |
|---|---|---|---|---|---|---|---|
| Llama-3.2-3B | .000 / .852 / .074 / .039 / .035 | .681 (.626) | .924 (.847) | .156 (.221) | .157 (.222) | .793 | .827 / .891 / .023 |
| Qwen3-8B-Base | .102 / .773 / .064 / .025 / .035 | .247 (.301) | .893 (.810) | .500 (.509) | .503 (.511) | .314 | .356 / .774 / .266 |

Kernel error of P2 on the sink positions (rows 1-31, cluster means): dense Llama-3.2-3B .118 of .447; Qwen3-8B-Base .108 of .556; projected Llama-3.2-3B .131 of .355; Qwen3-8B-Base .124 of .414.

## 4. T6b-2: sink-excluded restricted basis

Bases from sweep B (S22 precision: float32 attention, float64 spectra); every basis runs the same exact-exponential diagnostic in the full-history decomposition. H' = top m keys by anchor mass among positions >= 4; J_H' keeps the full-history centre and the unnormalized weights (primary). 'H' recentred' recomputes the centre from the sink-excluded history (secondary; a different question). Capture = tr(B^T J B) / sum of the top eight eigenvalues of J.

**m = N/128**

| model | basis | error [CI] | minus full-history [CI] | minus global [CI] | minus H basis [CI] | capture: median (cluster mean) | anchor mass of the set: median |
|---|---|---|---|---|---|---|---|
| Llama-3.2-3B | full-history U_8(J) | .0205 [.0197, .0215] | - | - | - | 1 | - |
| Llama-3.2-3B | frozen global | .0430 [.0401, .0461] | - | - | - | - | - |
| Llama-3.2-3B | H (S22 restricted) | .0223 [.0213, .0233] | +.0017 [+.0014, +.0020] | -.0208 [-.0233, -.0184] | - | .978 (.972) | .924 |
| Llama-3.2-3B | **H' (sink-excluded)** | .0273 [.0260, .0285] | +.0067 [+.0061, +.0074] | -.0158 [-.0181, -.0136] | +.0050 [+.0046, +.0055] | .969 (.957) | .157 |
| Llama-3.2-3B | H' recentred (secondary) | .0455 [.0435, .0477] | +.0250 [+.0231, +.0267] | +.0025 [+.0009, +.0040] | - | .827 (.810) | .157 |
| Qwen3-8B-Base | full-history U_8(J) | .0268 [.0259, .0278] | - | - | - | 1 | - |
| Qwen3-8B-Base | frozen global | .0487 [.0458, .0516] | - | - | - | - | - |
| Qwen3-8B-Base | H (S22 restricted) | .0289 [.0279, .0300] | +.0021 [+.0018, +.0024] | -.0198 [-.0221, -.0177] | - | .985 (.975) | .893 |
| Qwen3-8B-Base | **H' (sink-excluded)** | .0321 [.0309, .0334] | +.0053 [+.0048, +.0058] | -.0166 [-.0185, -.0147] | +.0032 [+.0029, +.0036] | .980 (.966) | .503 |
| Qwen3-8B-Base | H' recentred (secondary) | .0389 [.0372, .0406] | +.0121 [+.0112, +.0130] | -.0098 [-.0115, -.0081] | - | .950 (.910) | .503 |

**m = N/64** (descriptive)

| model | basis | error [CI] | minus full-history [CI] | minus global [CI] | minus H basis [CI] | capture: median (cluster mean) | anchor mass of the set: median |
|---|---|---|---|---|---|---|---|
| Llama-3.2-3B | full-history U_8(J) | .0205 [.0197, .0215] | - | - | - | 1 | - |
| Llama-3.2-3B | frozen global | .0430 [.0401, .0461] | - | - | - | - | - |
| Llama-3.2-3B | H (S22 restricted) | .0219 [.0209, .0229] | +.0014 [+.0011, +.0016] | -.0211 [-.0236, -.0188] | - | .987 (.983) | .942 |
| Llama-3.2-3B | **H' (sink-excluded)** | .0260 [.0248, .0273] | +.0055 [+.0050, +.0060] | -.0170 [-.0193, -.0149] | +.0041 [+.0037, +.0046] | .982 (.973) | .195 |
| Llama-3.2-3B | H' recentred (secondary) | .0444 [.0424, .0466] | +.0239 [+.0222, +.0256] | +.0014 [-.0002, +.0030] | - | .847 (.831) | .195 |
| Qwen3-8B-Base | full-history U_8(J) | .0268 [.0259, .0278] | - | - | - | 1 | - |
| Qwen3-8B-Base | frozen global | .0487 [.0458, .0516] | - | - | - | - | - |
| Qwen3-8B-Base | H (S22 restricted) | .0283 [.0273, .0293] | +.0014 [+.0012, +.0017] | -.0205 [-.0227, -.0183] | - | .992 (.986) | .930 |
| Qwen3-8B-Base | **H' (sink-excluded)** | .0310 [.0298, .0323] | +.0042 [+.0038, +.0046] | -.0177 [-.0196, -.0158] | +.0028 [+.0025, +.0031] | .989 (.980) | .558 |
| Qwen3-8B-Base | H' recentred (secondary) | .0377 [.0361, .0394] | +.0109 [+.0101, +.0118] | -.0110 [-.0127, -.0093] | - | .965 (.925) | .558 |

Exact-set closures for the sink-excluded support (sweep A; P2 on every other key):

| model | H' full logits: closure [CI] | minus H arm (E[H'] - E[H]) | H' e^t: closure | m = N/64: H closure | H' closure |
|---|---|---|---|---|---|
| Llama-3.2-3B | .662 [.641, .683] | +.0143 [+.0127, +.0161] | .612 [.593, .632] | .999 | .703 |
| Qwen3-8B-Base | .654 [.633, .676] | +.0112 [+.0102, +.0123] | .547 [.532, .562] | 1.045 | .750 |

Descriptive, budget-free: a basis from all keys at positions >= 4 with the full-history centre (J without the four sink summands) gives errors Llama-3.2-3B .0226 (capture median .9999); Qwen3-8B-Base .0287 (capture median .9995); with the centre recomputed from the sink-excluded history, Llama-3.2-3B .0386 (capture median .887); Qwen3-8B-Base .0352 (capture median .988). Relative to the covariance of the sink-excluded key population (centre recomputed), the median capture of the H' basis is Llama-3.2-3B .939; Qwen3-8B-Base .970 (full-history basis: .983; .995).

## 4b. T6c (supplementary, descriptive): which keys are made exact

Not in the brief's arm list; requested by review.short.md Major 6 / D.7 Experiment B and frozen with the other rules. Exact sets of size m = N/128 (the S22 control sets, same seeds; three seeds averaged within a window), P2 on every other key. The mass-matched sets draw keys by anchor mass until they reach the mass of H and are larger than m. The oracle picks, per row, the m keys with the largest p_a(j)|P2(t_ij) - e^t_ij|.

| model | version | top-m (H) | uniform | next-ranked | drawn by p_a | mass-matched | oracle |
|---|---|---|---|---|---|---|---|
| Llama-3.2-3B | full logits | .954 | .014 (-.0460) | .051 (-.0442) | .900 (-.0026) | .971 (+.0008) | 1.083 (+.0063) |
| Llama-3.2-3B | e^t | .890 | .009 (-.0431) | .028 (-.0422) | .854 (-.0017) | .893 (+.0001) | .947 (+.0028) |
| Qwen3-8B-Base | full logits | .944 | .026 (-.0353) | .122 (-.0316) | .869 (-.0029) | .983 (+.0015) | 1.200 (+.0098) |
| Qwen3-8B-Base | e^t | .815 | .015 (-.0308) | .061 (-.0290) | .770 (-.0017) | .826 (+.0004) | .922 (+.0041) |

Cells: closure (E[top-m arm] - E[control arm]; a negative value means the top-m arm has the lower error; every interval excludes 0; intervals: Llama-3.2-3B unif [-.0484, -.0439], next [-.0465, -.0421], pas [-.0029, -.0024], mm [+.0007, +.0010], oracle [+.0058, +.0068]; Qwen3-8B-Base unif [-.0371, -.0335], next [-.0335, -.0297], pas [-.0031, -.0027], mm [+.0014, +.0016], oracle [+.0094, +.0103] for the full-logit version). Median set size / m of the mass-matched sets: Llama-3.2-3B 2.69; Qwen3-8B-Base 2.22; median over windows of the row-mean anchor mass of the oracle set (rows 1-31): Llama-3.2-3B .707; Qwen3-8B-Base .567.

## 5. What the numbers say

### T6a (projection vs polynomial)

- **Llama-3.2-3B.** With the projection and H unchanged, e^t on H (arm B) lowers the error from .0695 to .0259 and closes .890 [.885, .894] of the gap between P2 and the diagnostic, against .954 for full logits on H (arm C, .0228). Arm B reproduces .933 [.927, .938] of arm C's error reduction, and E[B] - E[C] = +.0031 [+.0028, +.0035] is the part that comes from the omitted directions on H. With arm E (.0172) as the endpoint the closures are .832 (B) and .892 (C); in kernel terms, .284 of P2's projected weighted kernel error of .355 lies on H.
- **Qwen3-8B-Base.** With the projection and H unchanged, e^t on H (arm B) lowers the error from .0653 to .0339 and closes .815 [.803, .825] of the gap between P2 and the diagnostic, against .944 for full logits on H (arm C, .0290). Arm B reproduces .863 [.851, .874] of arm C's error reduction, and E[B] - E[C] = +.0050 [+.0047, +.0053] is the part that comes from the omitted directions on H. With arm E (.0216) as the endpoint the closures are .717 (B) and .832 (C); in kernel terms, .288 of P2's projected weighted kernel error of .414 lies on H.

### T6b-1 (sinks exact in every arm)

- **Llama-3.2-3B.** Positions 0-3 alone (full logits, P2 elsewhere) close .316 [.294, .340] of the gap, and H without them closes .660 [.639, .681]. With positions 0-3 exact in both arms, the rest of H lowers the error by .0314 [.0306, .0322] (.641 of the gap): **.673 [.650, .696] of the .954 closure survives the sink-in-all-arms control**. With positions 0-3 also exact in the endpoint, H u S closes .922 [.912, .933] of the remaining gap (projected version: sink only .306, survival .658, sink-controlled closure .843).
- **Qwen3-8B-Base.** Positions 0-3 alone (full logits, P2 elsewhere) close .418 [.396, .446] of the gap, and H without them closes .651 [.629, .673]. With positions 0-3 exact in both arms, the rest of H lowers the error by .0205 [.0196, .0213] (.533 of the gap): **.565 [.537, .587] of the .944 closure survives the sink-in-all-arms control**. With positions 0-3 also exact in the endpoint, H u S closes .891 [.870, .913] of the remaining gap (projected version: sink only .401, survival .510, sink-controlled closure .694).

### T6b-2 (sink-excluded restricted basis)

- **Llama-3.2-3B.** The top N/128 keys outside positions 0-3 (median anchor mass .157, against .924 for H) give a basis with median capture .969 (H: .978) and diagnostic error .0273 [.0260, .0285], +.0067 [+.0061, +.0074] against the full-history basis and -.0158 [-.0181, -.0136] against the global basis. Making these keys exact with full logits and P2 elsewhere closes .662 [.641, .683] of the gap, against .954 for H. With the centre recomputed from the sink-excluded history (secondary), the error is .0455 and the median capture .827.
- **Qwen3-8B-Base.** The top N/128 keys outside positions 0-3 (median anchor mass .503, against .893 for H) give a basis with median capture .980 (H: .985) and diagnostic error .0321 [.0309, .0334], +.0053 [+.0048, +.0058] against the full-history basis and -.0166 [-.0185, -.0147] against the global basis. Making these keys exact with full logits and P2 elsewhere closes .654 [.633, .676] of the gap, against .944 for H. With the centre recomputed from the sink-excluded history (secondary), the error is .0389 and the median capture .950.

### T6c (supplementary)

- **Llama-3.2-3B.** With full logits on m = N/128 keys and P2 elsewhere, uniform and next-ranked sets close .014 and .051 of the gap, sets drawn by anchor mass .900, the top-m set .954, mass-matched sets (median 2.69 m keys) .971, and the per-row oracle 1.083.
- **Qwen3-8B-Base.** With full logits on m = N/128 keys and P2 elsewhere, uniform and next-ranked sets close .026 and .122 of the gap, sets drawn by anchor mass .869, the top-m set .944, mass-matched sets (median 2.22 m keys) .983, and the per-row oracle 1.200.

### Frozen decision statements (rules.frozen.json)

| rule | criterion | Llama | Qwen |
|---|---|---|---|
| T6a_1 polynomial localization | closure(B) >= .75 | .890: holds | .815: holds |
| T6a_2 omitted directions | CI of E[B] - E[C] | restoring the omitted directions on H lowers the error further | restoring the omitted directions on H lowers the error further |
| T6a_3 reading | share >= .75 / <= .50 | .933: the projected-only correction captures most of the full-logit correction | .863: the projected-only correction captures most of the full-logit correction |
| T6b1_1 sink only closes (full logits) | closure >= .75 | .316: does not hold | .418: does not hold |
| T6b1_2 non-sink increment (full logits) | CI lower > 0 | +.0314: holds | +.0205: holds |
| T6b1_3 reading (full logits) | sink share >= .90 / <= .50 | .332: sinks account for at most half of the gate's reduction | .443: sinks account for at most half of the gate's reduction |
| T6b1_4 non-sink part alone closes (full logits) | closure >= .75 | .660: does not hold | .651: does not hold |
| T6b1_5 sink-controlled closure (full logits) | closure >= .75 | .922: holds | .891: holds |
| T6b1_1 sink only closes (projected) | closure >= .75 | .306: does not hold | .401: does not hold |
| T6b1_2 non-sink increment (projected) | CI lower > 0 | +.0286: holds | +.0160: holds |
| T6b1_3 reading (projected) | sink share >= .90 / <= .50 | .344: sinks account for at most half of the gate's reduction | .492: sinks account for at most half of the gate's reduction |
| T6b1_4 non-sink part alone closes (projected) | closure >= .75 | .612: does not hold | .545: does not hold |
| T6b1_5 sink-controlled closure (projected) | closure >= .75 | .843: holds | .694: does not hold |
| T6b2_1 H' basis matches full-history | E[H'] - E[full] <= .003 | +.0067: does not hold | +.0053: does not hold |
| T6b2_2 H' basis beats global | CI upper < 0 | -.0158: holds | -.0166: holds |
| T6b2_3 H' exact closes the gap | closure >= .75 | .662: does not hold | .654: does not hold |

## 6. Provenance

- Machine: CPU only, 16 cores (Intel Xeon W-2145), no GPU, no cloud pod. Software: python 3.12.3, torch 2.13.0+cu130, numpy 2.4.2 (the versions recorded for S21 and S22).
- Captures `<archive>/data/captures` and geometry `<archive>/data/geometry_compact.npz` (read only, not copied); test split (seqs 4-7), heads 0,1, windows quarter and late, 1280 capture files.
- Sweep A (`t6a_projected`, float64): 2240 + 2880 windows, 5120 jobs over 1280 files, 512.6 s wall; capsweep --workers 8 --threads 8 (one torch thread per worker), OMP_NUM_THREADS unset (capsweep's default 8); output `results/round2/T6/t6a/<model>/summary.jsonl` and per-window npz; `results/round2/T6/t6a/run_info.json`. For comparison, the S21 sweep with all its other realizations took 8070.5 s.
- Sweep B (`t6b_basis`, float32 attention path and float64 spectra): 2240 + 2880 windows, 120.0 s wall; --workers 8 --threads 8, OMP_NUM_THREADS=1 as in S22 (`code/round1/S22/run_sweep.sh`); output `results/round2/T6/t6b/`, `results/round2/T6/t6b/run_info.json`.
- Pilots: `results/round2/T6/pilot/t6a` (18.3 s) and `pilot/t6b` (6.2 s), 160 windows each; checks in `pilot/repro_check.json`; full-sweep checks in `repro_full.json`.
- Aggregation: `code/round2/T6/aggregate.py` (85.4 s) -> `aggregate.json`, `aggregate.md`; this report: `code/round2/T6/make_report.py`.
- Commands: `bash code/round2/T6/run_sweep.sh pilotA|pilotB|fullA|fullB`, `python3 code/round2/T6/repro_check.py --stage pilot|full`, `python3 code/round2/T6/aggregate.py`, `python3 code/round2/T6/make_report.py` (after `source code/env.sh`).
- sha256:

```
d4823efb62dca0e58439f810544cb5a1b46378a6b44c89f4312c5250e285cc07  code/round2/T6/aggregate.py
eab96a505bb817cc347b94addacb10678ad371301c3b8f0f963de2fba778624f  code/round2/T6/make_report.py
2a89a42fa56a5aef334c5bacb55ed343f3926d70d4386bff46c8235ac42e01b3  code/round2/T6/repro_check.py
4fe7126c2c6eecf5af678c0a769e4cf63e29e23c9eb73340e20432649f3dc49a  code/round2/T6/run_sweep.sh
b61a27bbe1b146df88ba45e812bbac8942d991b41c5af772a8f9cc65d6ced6b1  code/round2/T6/t6a_projected.py
ee37cf40ce58f2ff889f8dad126eb60fd607b0558933fd597eac3d33a7218d24  code/round2/T6/t6b_basis.py
7d0e17f6d04d232d8df8c64df6a7856bee8f2d3395e2a4b7be4ac2b944be84a0  code/round2/T6/tests_t6.py
771e61ef22fe1a5858065c1e8d4691b5aeb28c2cad75e96ebc9942395d87355b  results/round2/T6/rules.frozen.json
c9d0bc1c13f09d9fa084b2bca0d20aff0ba2e065c8f473c57e20ed078ef85227  results/round2/T6/aggregate.json
26244e93f0b6005a08b7307ed81783d9c58fbf78e974e85beb75b3a77eb7cfc1  results/round2/T6/t6a/llama/summary.jsonl
9069cccdc6ba084d1748f79f0b1e8f903d37e5f39b7a11eb968ca2bd937bd000  results/round2/T6/t6a/qwen/summary.jsonl
d55daeea2d3fecc62d96af5c0024e65ecc1705948a2f257b900de0884941a8a4  results/round2/T6/t6b/llama/summary.jsonl
0f9f29624ab839c9dc8297b9de3e907a93c40df48384bc488d537ba5146370f8  results/round2/T6/t6b/qwen/summary.jsonl
3882dc3616201ab30b7f898a8b57d4c806ab00fa9103da7a81882a60f5dec447  results/round2/T6/repro_full.json
9507fd5428effe9a76c3bc9b51fb738190699128e99fd682ae9bb46fea0a9064  results/round2/T6/pilot/repro_check.json
```

- Originals: `code/round1/S21/e3_kernels.py` (sha256 438a3070...) and `code/round1/S22/b6_subspace.py` (0287da2c...) were copied to `code/round2/T6/t6a_projected.py` and `t6b_basis.py` and edited there. Every file under `code/` outside `code/round2` and every file under `results/round1/S21` and `results/round1/S22` has the same sha256 as before the task (`results/round2/T6/tmp/*_sha256_at_start.txt`, re-checked at the end). This task wrote nothing under `<archive>` (no file there is newer than the start of the task), `data/`, `tex/`, `figures/`, `bib/`, `build/` or `main.tex`; files under `tex/`, `figures/` and `build/` changed during the task because another session edits the paper.

### Deviations from the brief and additions (all fixed in rules.frozen.json before the pilot)

1. Pilot sample: 160 random test windows over all tasks (`--sample-windows 160`) instead of the first 20 capture files per model, which are all from one sequence (fwe_4); the size is similar and the coverage wider.
2. Sweep split: the T6b-2 bases run in a second sweep at the S22 precision (float32 attention, float64 spectra) so that they reproduce S22 exactly; the H' exact-set arm runs in sweep A (float64) with the T6a arms, as the brief asks. Both sweeps select the same H and H' in every window.
3. Added arms and bases: `sink_only_exactexp` (endpoint of the sink-controlled closure), `hprime128_p2_projexact`, `hprime128_exactexp`, `gate64_p2`, `hprime64_p2`, the budget-free bases `notS` and `notS_rc`, the capture relative to the sink-excluded population covariance, and the supplementary T6c exact-set controls (review.short.md Major 6 / D.7 Experiment B). All are labelled descriptive; none enters a T6a/T6b decision except the sink-controlled closure (T6b1_5), which the rules define.
4. No rule was changed after the full-sweep numbers were seen.
