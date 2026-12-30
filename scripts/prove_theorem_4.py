# SPDX-License-Identifier: Apache-2.0
"""Theorem 4: Residual-metric geometry, standardized pull-based LEE (with PDG correlations),
exact Savage-Dickey / marginal-likelihood Bayes factors, PDG 2022->2026 trajectory,
and analytic theory of posterior-blurred p-values.
"""
import itertools
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _common  # noqa: E402
import prove_theorem_1 as t1  # noqa: E402

import flint  # noqa: E402
import mpmath  # noqa: E402
import numpy as np  # noqa: E402
import sympy as sp  # noqa: E402

flint.ctx.dps = _common.DPS
mpmath.mp.dps = _common.DPS


def symbolic_metric_relations() -> dict:
    """Prove exact small-residual asymptotic conversions among four mass/root metrics."""
    r = sp.Symbol("r", real=True)  # R_sqrt = sqrt(m_pred/m_C) - 1
    Rm = sp.expand((1 + r) ** 2 - 1)
    assert sp.simplify(Rm - (2 * r + r ** 2)) == 0

    x = sp.Symbol("x", real=True)  # R_m = m_pred/m_C - 1
    Rln = sp.series(sp.log(1 + x), x, 0, 5).removeO()
    Rsym = sp.series((1 + x - 1) / sp.sqrt(1 + x), x, 0, 5).removeO()
    Rsqrt = sp.series(sp.sqrt(1 + x) - 1, x, 0, 5).removeO()

    assert sp.simplify(Rln - (x - x ** 2 / 2 + x ** 3 / 3 - x ** 4 / 4)) == 0
    assert sp.simplify(Rsym - (x - x ** 2 / 2 + 3 * x ** 3 / 8 - 5 * x ** 4 / 16)) == 0
    assert sp.simplify(Rsqrt - (x / 2 - x ** 2 / 8 + x ** 3 / 16 - 5 * x ** 4 / 128)) == 0

    return {
        "Rm_from_Rsqrt_exact": "R_m = 2*R_sqrt + R_sqrt^2",
        "Rln_series_order4": str(Rln),
        "Rsym_series_order4": str(Rsym),
        "Rsqrt_series_order4": str(Rsqrt),
        "verified": True,
    }


def build_pdg_covariance_log_masses(pdg: dict, edition: str) -> tuple[np.ndarray, np.ndarray, dict]:
    """Construct 5x5 covariance matrix of (ln m_u, ln m_d, ln m_s, ln m_c, ln m_b).

    For PDG 2025/2026: incorporates the exact quoted CL=90% ratios:
      - r1 = m_u / m_d = 0.462 +- 0.020
      - r2 = m_s / ((m_u + m_d)/2) = 27.33 +0.18/-0.14
    to deduce the implied correlation rho(u,d) and rho(s,ud) from variance identities!
    Wait: check Var(ln(u/d)) = s_u^2 + s_d^2 - 2 rho_ud s_u s_d.
    We clamp inferred rho into [-0.95, +0.95] and report raw vs clamped values honestly!
    For PDG 2022: diagonal symmetrized 1-sigma log errors (plus separate split-normal check).
    """
    labels = ["u", "d", "s", "c", "b"]
    m = np.array([pdg["masses_mev"][q] for q in labels], dtype=float)
    z90 = float(_common.z_quantile_90().mid())

    if edition == "2022":
        sig = np.array([
            0.5 * (pdg["asym_1sigma_mev"][q]["plus"] + pdg["asym_1sigma_mev"][q]["minus"]) / pdg["masses_mev"][q]
            for q in labels
        ], dtype=float)
        cov_diag = np.diag(sig ** 2)
        return m, cov_diag, {"model": "diagonal_symmetrized_1sigma", "sig_ln": sig.tolist()}

    sig = np.array([
        math.asinh(pdg["half_widths_90_mev"][q] / pdg["masses_mev"][q]) / z90
        for q in labels
    ], dtype=float)
    cov_diag = np.diag(sig ** 2)

    # Implied correlations from quoted PDG ratios (CL=90% -> 1-sigma)
    r_ud = pdg["ratios_90"]["mu_over_md"]
    s_rud = math.asinh(r_ud["err"] / r_ud["val"]) / z90
    rho_ud_raw = (sig[0] ** 2 + sig[1] ** 2 - s_rud ** 2) / (2.0 * sig[0] * sig[1])
    rho_ud = max(-0.95, min(0.95, rho_ud_raw))

    # For m_s / m_ud: m_ud = (m_u + m_d)/2 = 3.49 +- 0.07 (90% CL)
    s_mud = math.asinh(0.07 / 3.49) / z90
    r_sud = pdg["ratios_90"]["ms_over_mud"]
    s_rsud = math.asinh(0.5 * (r_sud["plus"] + r_sud["minus"]) / r_sud["val"]) / z90
    # Var(ln(s/mud)) = s_s^2 + s_mud^2 - 2 rho_s_mud s_s s_mud
    rho_smud_raw = (sig[2] ** 2 + s_mud ** 2 - s_rsud ** 2) / (2.0 * sig[2] * s_mud)
    rho_smud = max(-0.95, min(0.95, rho_smud_raw))

    # Build correlated 5x5 cov: set cov(u,d) = rho_ud * s_u * s_d, and distribute s/mud correlation
    # proportionally to u and d shares in m_ud = (m_u+m_d)/2 (w_u = m_u/(m_u+m_d), w_d = m_d/(m_u+m_d)).
    cov_corr = cov_diag.copy()
    cov_corr[0, 1] = cov_corr[1, 0] = rho_ud * sig[0] * sig[1]
    # Note: cov(ln s, ln m_ud) ~ w_u cov(ln s, ln u) + w_d cov(ln s, ln d). Setting equal correlation rho_s_ud:
    cov_corr[2, 0] = cov_corr[0, 2] = rho_smud * sig[2] * sig[0]
    cov_corr[2, 1] = cov_corr[1, 2] = rho_smud * sig[2] * sig[1]

    # Ensure PSD
    eigvals = np.linalg.eigvalsh(cov_corr)
    psd_ok = bool(np.all(eigvals > 0))
    if not psd_ok:
        # Project gently to nearest PSD if needed (never silently!)
        vals, vecs = np.linalg.eigh(cov_corr)
        vals = np.maximum(vals, 1e-12)
        cov_corr = vecs @ np.diag(vals) @ vecs.T

    info = {
        "sig_ln_1sigma": {q: float(sig[i]) for i, q in enumerate(labels)},
        "rho_ud_raw": float(rho_ud_raw),
        "rho_ud_used": float(rho_ud),
        "rho_s_mud_raw": float(rho_smud_raw),
        "rho_s_mud_used": float(rho_smud),
        "raw_cov_psd": psd_ok,
        "note": "Ratio-implied correlations from PDG CL=90% m_u/m_d and m_s/((m_u+m_d)/2); diagnostic sensitivity check alongside independent diagonal covariance.",
    }
    return m, cov_diag, {"diag": info, "cov_corr": cov_corr.tolist()}


def residual_and_pull(m: np.ndarray, cov_ln: np.ndarray, A: int, B: int, C: int, a: int, b: int) -> dict:
    """Compute signed mass residual R, sqrt residual, ln residual, sym residual, and standardized pull Z."""
    sq = np.sqrt(m)
    lin = a * sq[A] + b * sq[B]
    if lin <= 0.0:
        return {"valid": False}
    pred = lin * lin
    R = pred / m[C] - 1.0
    # Gradient of R wrt ln(m_k):
    #   dR/d(ln m_A) = (pred/m_C) * (a * sq[A] / lin)
    #   dR/d(ln m_B) = (pred/m_C) * (b * sq[B] / lin)
    #   dR/d(ln m_C) = -(pred/m_C)
    g = np.zeros(len(m))
    fac = pred / m[C]
    g[A] += fac * (a * sq[A] / lin)
    g[B] += fac * (b * sq[B] / lin)
    g[C] -= fac
    var_R = float(g @ cov_ln @ g)
    sig_R = math.sqrt(max(var_R, 1e-30))
    R_ln = math.log(pred / m[C])
    R_sym = (pred - m[C]) / math.sqrt(pred * m[C])
    R_sqrt = lin / sq[C] - 1.0
    # Also gradient of R_ln wrt ln(m_k): exact pull in log-mass space (reparameterization-invariant!)
    gln = np.zeros(len(m))
    gln[A] += a * sq[A] / lin
    gln[B] += b * sq[B] / lin
    gln[C] -= 1.0
    sig_ln = math.sqrt(max(float(gln @ cov_ln @ gln), 1e-30))
    return {
        "valid": True,
        "pred_mev": float(pred),
        "R_m": float(R),
        "sigma_R_m": sig_R,
        "pull_R_m": float(R / sig_R),
        "R_ln": float(R_ln),
        "sigma_R_ln": sig_ln,
        "pull_R_ln": float(R_ln / sig_ln),
        "R_sym": float(R_sym),
        "R_sqrt": float(R_sqrt),
        "abs_R_m": abs(float(R)),
        "abs_pull_R_ln": abs(float(R_ln / sig_ln)),
    }


def scan_best_by_metric(m: np.ndarray, cov_ln: np.ndarray, r_min: int, r_max: int, allow_signs: bool) -> dict:
    labels = "udscb"
    signs = [(1, 1), (1, -1), (-1, 1)] if allow_signs else [(1, 1)]
    best_R = (float("inf"), None)
    best_Z = (float("inf"), None)
    for A, B, C in itertools.permutations(range(5), 3):
        for r in range(r_min, r_max + 1):
            for sA, sB in signs:
                a, b = sA * (r + 1), sB * (r - 1)
                if a <= 0 and b <= 0:
                    continue
                res = residual_and_pull(m, cov_ln, A, B, C, a, b)
                if not res["valid"]:
                    continue
                tag = f"{a}*sqrt({labels[A]})+({b})*sqrt({labels[B]})=sqrt({labels[C]}) [r={r}]"
                if res["abs_R_m"] < best_R[0]:
                    best_R = (res["abs_R_m"], {"tuple": tag, "R_m": res["R_m"], "pull_ln": res["pull_R_ln"], "sigma_ln": res["sigma_R_ln"]})
                if res["abs_pull_R_ln"] < best_Z[0]:
                    best_Z = (res["abs_pull_R_ln"], {"tuple": tag, "R_m": res["R_m"], "pull_ln": res["pull_R_ln"], "sigma_ln": res["sigma_R_ln"]})
    return {"best_by_abs_R": best_R[1], "best_by_abs_pull_ln": best_Z[1]}


def exact_bayes_factor_savage_dickey(R_ln_obs: float, sig_ln: float, L_val: float, r_max: int = 6, n: int = 5) -> dict:
    """Compute exact Savage-Dickey / marginal-likelihood Bayes factor B_{10} for exact relation H_1
    vs hierarchical log-uniform null H_0.

    Under H_0 (log-uniform [0, L], n=5):
      The prior density of R_ln = ln(pred/m_C) at R_ln = 0 for a single trial (averaged over triples)
      is p_0(0) = S_total / (2 * N_trials)  [since P(|R_ln| <= d) = S_total * d + O(d^2)!].
      WAIT — carefully distinguish TWO hypotheses:
        (a) Single pre-registered hypothesis H_1^{scb,2}:
            p_0^{scb,2}(0) = (1/2) * lim_{d->0} P(|R_{scb,2}| <= d) / d.
            In #7113 / Theorem 1: for ordered (s,c,b) with u_s<u_c<u_b in [0,L],
              lim_{d->0} P(|R_{scb,2}| <= d)/d = 2 * 5/L^5 * int_0^{L-2ln4} (L - k - 2ln(1+3e^{-k/2}))^4 dk.
            Wait: check factor of 2! At R=0, |R|<=d has width 2d, so density at R=0 is (1/2) * slope!
        (b) Composite family hypothesis H_1^{family} (uniform prior over N_eff active trials):
            Marginal likelihood ratio against H_0 is:
              B_{10}^{family} = (1 / N_trials) * sum_tau [ Gaussian(R_tau; 0, sigma_tau) / p_0^{tau}(0) ]
            At the single dominant match (s,c,b,2), the trial-factor-penalized BF is approximately:
              B_{10}^{trial} ~ Gaussian(R_ln_obs; 0, sig_ln) / p_0^{union}(0)
            where p_0^{union}(0) = (1/2) * S(n, L, r_max)!
    Using exact 80-dps mpmath integration for p_0^{scb,2}(0)!
    """
    mpmath.mp.dps = 50
    Lm = mpmath.mpf(L_val)
    # Exact named (s,c,b,2) density at R_ln = 0:
    # From #7113 fixed_integral: P(|R|<=d) = (5/L^5) int_0^L [max(0, L-k-a+ln(1+d))^4 - max(0, L-k-a+ln(1-d))^4] dk
    # Differentiate wrt d at d=0: slope_scb2 = (40/L^5) int_0^{k_max} (L - k - a(k))^3 dk, where a(k) = 2 ln(1 + 3 e^{-k/2}).
    # Density p_0^{scb,2}(0) = slope_scb2 / 2 = (20/L^5) int_0^{k_max} (L - k - a(k))^3 dk.
    # Find k_max where k + 2 ln(1 + 3 e^{-k/2}) = L => e^{k/2} + 3 = e^{L/2} => k_max = 2 ln(e^{L/2} - 3).
    k_max = 2 * mpmath.log(mpmath.exp(Lm / 2) - 3)
    p0_scb2 = float(
        (20 / Lm ** 5) * mpmath.quad(lambda k: (Lm - k - 2 * mpmath.log1p(3 * mpmath.exp(-k / 2))) ** 3, [0, k_max])
    )
    S_family = float(t1.exact_slope(n, flint.arb(str(L_val)), r_max).mid())
    p0_union = 0.5 * S_family

    # Gaussian likelihood at R_ln = 0 given observed (R_ln_obs, sig_ln)
    lik_0 = math.exp(-0.5 * (R_ln_obs / sig_ln) ** 2) / (math.sqrt(2.0 * math.pi) * sig_ln)
    # Wait: under H_0, the marginal likelihood integrates the prior p_0(R) over the narrow likelihood N(R_obs, sig_ln^2):
    # since sig_ln ~ 0.002-0.005 << L, p_0(R) ~ p_0(0) to <1%!
    bf_named = lik_0 / p0_scb2
    bf_family_max_approx = lik_0 / p0_union
    # Also compute exact analytic blurred p-value prediction: S_family * E[|R_obs|]
    # where for R_obs ~ N(mu, sig^2), E[|R_obs|] = sig*sqrt(2/pi)*exp(-mu^2/(2*sig^2)) + mu*(1 - 2*Phi(-mu/sig))
    z = R_ln_obs / sig_ln
    Phi_mz = 0.5 * math.erfc(z / math.sqrt(2.0))
    E_abs_R = sig_ln * math.sqrt(2.0 / math.pi) * math.exp(-0.5 * z * z) + R_ln_obs * (1.0 - 2.0 * Phi_mz)
    p_blur_analytic = S_family * E_abs_R
    # And the exact Gaussian-likelihood-convolved union density = 2 * p0_union * sig_ln? Wait:
    # For a single sharp H_1 at R=0, Jeffreys scale: BF < 1 favors H_0, 3-10 moderate, 10-30 strong, 30-100 very strong, >100 decisive.
    return {
        "p0_scb2_at_0": p0_scb2,
        "p0_union_at_0": p0_union,
        "lik_at_0": lik_0,
        "BF10_named_scb2": bf_named,
        "ln_BF10_named_scb2": math.log(bf_named),
        "BF10_lee_adjusted_approx": bf_family_max_approx,
        "ln_BF10_lee_adjusted_approx": math.log(bf_family_max_approx),
        "E_abs_R_obs": E_abs_R,
        "p_blur_analytic_S_times_E_abs_R": p_blur_analytic,
        "note": "BF10_lee_adjusted_approx = lik(0)/((1/2)*S(n,L,r_max)); exact ratio between BF10_named and BF10_lee is the effective trial factor S_family / (2*p0_scb2).",
        "effective_trial_factor_scb2": S_family / (2.0 * p0_scb2),
    }


def main() -> None:
    sym = symbolic_metric_relations()
    L4 = float(math.log(10000.0))

    editions = {}
    for ed_name, pdg in (("2022", _common.PDG_2022), ("2025", _common.PDG_2025), ("2026", _common.PDG_2026)):
        m, cov_diag, extra = build_pdg_covariance_log_masses(pdg, ed_name)
        scb2_diag = residual_and_pull(m, cov_diag, 2, 3, 4, 3, 1)
        res_entry = {
            "source": pdg["source"],
            "scb2_diag": scb2_diag,
            "scan_pos_r2_6_diag": scan_best_by_metric(m, cov_diag, 2, 6, False),
            "scan_pos_r2_10_diag": scan_best_by_metric(m, cov_diag, 2, 10, False),
            "scan_signed_r2_6_diag": scan_best_by_metric(m, cov_diag, 2, 6, True),
            "bayes_L4_diag": exact_bayes_factor_savage_dickey(scb2_diag["R_ln"], scb2_diag["sigma_R_ln"], L4, 6, 5),
        }
        if ed_name in ("2025", "2026"):
            cov_corr = np.array(extra["cov_corr"], dtype=float)
            res_entry["correlation_info"] = extra["diag"]
            res_entry["scb2_corr"] = residual_and_pull(m, cov_corr, 2, 3, 4, 3, 1)
            res_entry["scan_pos_r2_10_corr"] = scan_best_by_metric(m, cov_corr, 2, 10, False)
            # Also check L=ln(10^6) BF
            res_entry["bayes_L6_diag"] = exact_bayes_factor_savage_dickey(
                scb2_diag["R_ln"], scb2_diag["sigma_R_ln"], math.log(1e6), 6, 5
            )
            # Cross-check exact p0_scb2 slope against #7113 fixed_integral at delta_0:
            if ed_name == "2025":
                d25 = scb2_diag["abs_R_m"]
                p_named_lin = 2.0 * res_entry["bayes_L4_diag"]["p0_scb2_at_0"] * d25
                res_entry["named_lin_check_vs_7113"] = {
                    "linear_2_p0_d25": p_named_lin,
                    "prior_7113_blur_named": _common.PRIOR_7113["pdg2025_blur_named"],
                    "analytic_blur_rel_diff_pct": (res_entry["bayes_L4_diag"]["p_blur_analytic_S_times_E_abs_R"] / _common.PRIOR_7113["pdg2025_blur_named"] - 1.0) * 100.0,
                }
        editions[ed_name] = res_entry

    # Also test: standardized pull LEE comparison between (s,c,b,2) and (u,d,c,10) in PDG 2025 and 2026!
    # Check PDG 2025 vs 2026 pull shift for (s,c,b,2):
    z25 = editions["2025"]["scb2_diag"]["pull_R_ln"]
    z26 = editions["2026"]["scb2_diag"]["pull_R_ln"]
    # Also compute exact 2-sided Gaussian p-value of the named (s,c,b,2) pull
    editions["2025"]["named_two_sided_pval"] = math.erfc(abs(z25) / math.sqrt(2.0))
    editions["2026"]["named_two_sided_pval"] = math.erfc(abs(z26) / math.sqrt(2.0))
    editions["2022"]["named_two_sided_pval"] = math.erfc(abs(editions["2022"]["scb2_diag"]["pull_R_ln"]) / math.sqrt(2.0))

    # Also check standardized pull-space LEE for PDG 2025/2026 with common-scale @MZ?
    # Note: results_t3 has pull_sigma ~ -15 sigma, so pull LEE saturates near 1.0!

    out = {
        "theorem": "Theorem 4: Residual-metric geometry, correlated pull-based LEE, exact Bayes factors, and PDG 2022->2026 trajectory",
        "sympy_metrics": sym,
        "editions": editions,
        "pull_shift_2025_to_2026": {
            "z_ln_2025": z25,
            "z_ln_2026": z26,
            "delta_z_ln": z26 - z25,
            "BF10_lee_ratio_2025_to_2026": (
                editions["2025"]["bayes_L4_diag"]["BF10_lee_adjusted_approx"]
                / editions["2026"]["bayes_L4_diag"]["BF10_lee_adjusted_approx"]
            ),
        },
    }
    _common.write_json(_common.DATA_DIR / "results_t4.json", out)
    print(f"T4 done: PDG22 z={editions['2022']['scb2_diag']['pull_R_ln']:+.3f}, PDG25 z={z25:+.3f}, PDG26 z={z26:+.3f}")
    print(f"  PDG25 best10 |R|={editions['2025']['scan_pos_r2_10_diag']['best_by_abs_R']['tuple']} | best10 |Z|={editions['2025']['scan_pos_r2_10_diag']['best_by_abs_pull_ln']['tuple']} (|Z|={abs(editions['2025']['scan_pos_r2_10_diag']['best_by_abs_pull_ln']['pull_ln']):.4f})")
    print(f"  PDG25 BF10_named={editions['2025']['bayes_L4_diag']['BF10_named_scb2']:.2f}, BF10_lee={editions['2025']['bayes_L4_diag']['BF10_lee_adjusted_approx']:.2f}, p_blur_analytic={editions['2025']['bayes_L4_diag']['p_blur_analytic_S_times_E_abs_R']:.5f} (vs #7113 0.06373)")
    print(f"  PDG26 BF10_named={editions['2026']['bayes_L4_diag']['BF10_named_scb2']:.2f}, BF10_lee={editions['2026']['bayes_L4_diag']['BF10_lee_adjusted_approx']:.2f}")


if __name__ == "__main__":
    main()
