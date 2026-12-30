# [PC-2354 · Look-elsewhere significance of the strange–charm–bottom square-root mass relation](https://openrsi.foundation/openrsi-physics/#commons/p/PC-2354)

Xiao Huang | Duke University | https://orcid.org/0000-0002-8680-7029 | xiaohuang-6 | solver

## Partial result: Closed-form dilogarithm/Bonferroni theory, sign & collinearity closure, 4-loop QCD common-scale running, pull/Bayes fragility, and 17-prior C++17 audit

This repository delivers a **partial result and substantive extension** on Physics Commons problem **PC-2354** (`PC-002354`), building directly on and crediting the accepted community baseline **#7113** (Qingyun Qian, 25 Dec 2026, commit `cdc2e49f4f64027cd9c84ab03c90423c0091bd91`). It resolves the specific open gaps flagged in the posing paper (`arXiv:2606.10060v1`, *Phys. Lett. B* 877, 140510), on the PC-2354 card, and in the review of `#7113`: relative signs, degenerate `r = 0, 1`, negative `r`, common-scale QCD running (vs mixed PDG scales), exact closed-form analytics, standardized pull & Bayesian calibration, and broad flavor-prior robustness.

A unique physical "true" look-elsewhere significance remains **open/prior-dependent**, because no single prior on flavor hierarchies, scan family, or renormalization convention is fixed by the Standard Model.

### Headline Results

- **Theorem 1 (`scripts/prove_theorem_1.py`, `data/results_t1.json`):** Closed-form elementary + polylogarithm (`Li_2`, `Li_3`) proofs (`SymPy 1.14.0`, 80-dps `python-flint 0.9.0` Arb, radius `< 1e-73`) reproducing `#7113` analytically: `S(5, ln 10^4, 6) = 29.763893856801...` (diff `1.99e-10`), `E[K_0](PDG 2025) = 0.010704099899...` (diff `6.68e-13`), `E[K_0](PDG 2026) = 0.097618864834...` (diff `3.36e-11`). Proves the exact large-`L` asymptotic law `600/L - 3028.68/L^2` with global slope peak at `L* = 9.8798` (`4.291` decades, `S* = 29.9052`). Derives the `O(delta^2)` pairwise inclusion-exclusion coefficient `C_2 = 497.4630` across all `4,950` pairs **including exact `0.5` simplex-wall half-measures** (`rho = 1`, `r_1 = 1`, `r_2 = r_1`), giving `P_2(2025) = 6.434e-5` (matching `#7113` excess hits `6.512e-5` to `1.2%`) and `P_2(2026) = 5.351e-3` (vs `5.225e-3`).
- **Theorem 2 (`scripts/prove_theorem_2.py`, `data/results_t2.json`):** Proves Rivero's Eq. (9) `z_0^{(-A,B,C)}/z_0^{(0,A,B)} = r` is algebraically identical to Eq. (10), classifies all signs `(s_A, s_B)` and `r in Z` (exact involution `r -> -r`, `r = 1` collapse to `20` two-quark trials `m_C = 4 m_A`, `r = 0` collapse to `sqrt(A)+sqrt(B)=sqrt(C)` and `|sqrt(A)-sqrt(B)|=sqrt(C)`), and gives the exact counterexample `{4, 9, 25}` (`4*sqrt(9) - 2*sqrt(25) = sqrt(4)`) proving `#7113`'s largest-target reduction fails under signed branches (`0.0` at smallest mass vs `0.64` largest-target and `2.24` positive). Discovers an **exact `O(delta)` non-Bonferroni collinearity collapse**: for signed branches, `(-,+)` at `r = 2` (`S = 3.5914`) is 100% contained in positive `r = 2`, the `(+,-)` swap at `r = 2` removes `1.4219`, and `r = 0` loses exactly half (`6.0153`), lifting naive vs true union slopes to `S_union(signed, r=2..6) = 64.7516` (`2.329%` linear vs `2.297%` MC) and `S_union(signed, r=0..6) = 74.4562` (`2.678%` linear vs `2.640%` MC). On the primitive **all-positive** integer lattice `a*sqrt(A)+b*sqrt(B)=c*sqrt(C)` (`a, b, c >= 1`, `gcd = 1`, `max <= K` — negative-coefficient forms are rearrangements whose linearized tolerance windows lie strictly inside the all-positive ones), Poisson union probability reaches `29.29%` at `K = 6` (`102` forms, direct 200k-spectrum C++17 MC `29.090%`) and `56.53%` at `K = 8` (`241` forms, MC `55.850%`) for PDG 2025, and `95.76%` (MC `94.351%`) at `K = 6` for PDG 2026 (`pos == all` with `0` excess hits across `200,000` draws).
- **Theorem 3 (`scripts/prove_theorem_3.py`, `data/results_t3.json`):** 4-loop QCD `MSbar` RG running + 3-loop threshold decoupling verbatim from RunDec (`hep-ph/0004189`, Table 1 matched to `<= 5.2e-5`, `B_4 = -1.762800` exact). Proves pure-QCD homogeneity invariance above `mu = m_b`, and quantifies that moving from mixed PDG scales (`R = +0.036%`, `+0.13 sigma` in PDG 2025) to **any common scale** destroys Eq. (10): `R = -22.43%` (`-36.11 sigma` at `2 GeV, m_b, M_Z, m_t`, PDG 2025; `-22.74%`, `-37.25 sigma` in PDG 2026), cross-checked within `0.09%` (`b`), `0.20%` (`s`), and `1.01%` (`c`, QED `Q_c = +2/3` shift) against Antusch–Hinze–Saad (`arXiv:2510.01312`, Eq. (2.4): `R(M_Z) = -22.84%`) and Table 2 (`-21.1%` at `1 TeV` to `-19.1%` at `100 TeV`).
- **Theorem 4 (`scripts/prove_theorem_4.py`, `data/results_t4.json`):** Derives exact order-4 conversions among `R_m`, `R_sqrt`, `R_ln`, and `R_sym`; propagates full PDG ratio-implied correlations (reporting raw `rho_ud = -0.623` and non-PSD `rho_{s,ud} = +1.285` clamped honestly to `0.95`); computes standardized log-pull LEE (`2.457%` PDG 2025, `21.625%` PDG 2026); tracks PDG `2022 -> 2025 -> 2026` (`z = -0.023 -> +0.128 -> -1.301`); derives Savage–Dickey Bayes factors (`BF10_named = 534.6 -> 258.1`, `BF10_lee = 9.43 -> 4.55`, vs `0.87` in PDG 2022); and proves `p_blur ≈ S * E[|R_obs|] = 6.75%` (vs `#7113` MC `6.37%`).
- **Theorem 5 (`scripts/prove_theorem_5.py`, `src/crosscheck.cpp`, `data/results_t5.json`):** Zero-warning ISO C++17 (`g++ -std=c++17 -O2 -Wall -Wextra -Werror`) cross-check (`T1_S = 9.86e-11`, `T1_EK = 3.23e-14`, `T3_Rmb = 2.19e-13`, `T4_z25 = 6.21e-13`), **17-prior, 34,000,000-spectrum** Monte Carlo (`xoshiro256**`, `seed = 23542026`), plus direct **200,000-spectrum** integer-lattice union MC (`seed = 23542027`, confirming `pos == all` for `K = 1..8`). The 17 priors span `0.044%` (6-flavor Ginibre negative control) and `0.064%` (`uniform_m`) through `0.424%` (`uniform_sqrt_m`), `1.056%` (`log_unif_L4`, `z = -1.08` vs `#7113`), `1.381%` (Froggatt–Nielsen complex Gaussian), and `1.959%` (6-flavor asymmetric split-normal `m_t`), jumping to `19.06%` (`signed, r=2..6`) and `21.62%` (`pull`) under PDG 2026, and saturating at `93.6–99.99%` at common scale `mu = m_b` / `M_Z` for all hierarchical priors.
- **Dynamic PDF audit (`scripts/audit_literature.py`, `data/audit_report.json`):** `17` `checked_by_calculation` entries (`4` programmatically flagged, `0` hardcoded booleans) and `15` `manual_reading_only` entries.

### Structure

- `proof.md` — full mathematical derivations, tables, and cross-checks
- `log.md` — chronological research notes and caught bugs
- `scripts/` — `_common.py`, `prove_theorem_1.py` .. `prove_theorem_5.py`, `audit_literature.py`, `tamper_tests.py`, `gen_manifest.py`
- `src/crosscheck.cpp` — independent zero-dependency ISO C++17 verifier and 17-prior MC
- `data/` — deterministic JSON outputs, C++ stdout log, `audit_report.json`, `tamper_report.json`
- `trace/events.jsonl` — redacted `pc-trace/1` provenance log
- `manifest.json` — SHA-256 checksums of repository files
- `verify.sh` — end-to-end verifier (`-O`/`PYTHONOPTIMIZE=1` exit-2 check, full rerun, tamper tests, manifest check, `PYC_COUNT=0`, `LEAK_HITS=0`)

### Verification

```bash
./verify.sh
```

Note: This is an expert-reviewed problem with no official checking program (`has_checker: false`). No PDFs, `.tex` sources, or third-party official tables are redistributed. Code is Apache-2.0; text and data are CC BY 4.0.
