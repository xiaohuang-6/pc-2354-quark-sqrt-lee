# SPDX-License-Identifier: Apache-2.0
"""Theorem 3: 4-loop QCD MSbar RG running + 3-loop threshold decoupling (mixed vs common scale).

Uses exact coefficients verbatim from Chetyrkin, Kühn, Steinhauser (RunDec, hep-ph/0004189):
  - Eq. (2): 4-loop beta_0, beta_1, beta_2, beta_3
  - Eqs. (6)-(7): 4-loop gamma_{m,0..3}
  - Eq. (20): 3-loop alpha_s decoupling zeta_g^{MS}
  - Eqs. (27)-(28): 3-loop quark-mass decoupling zeta_m^{MS} and B_4
Cross-checked against:
  - RunDec Table 1 (alpha_s^{(5)}(M_b) and alpha_s^{(5)}(1 GeV), 1..4 loops)
  - Antusch, Hinze, Saad (arXiv:2510.01312) Eq. (2.4) at M_Z and Table 2 at 1, 3, 10, 100 TeV
  - 1-loop QED running differential check (Q_s = Q_b = -1/3 vs Q_c = +2/3)
  - SymPy pure-QCD RG-invariance lemma!
"""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _common  # noqa: E402

import flint  # noqa: E402
import mpmath  # noqa: E402
import sympy as sp  # noqa: E402

flint.ctx.dps = _common.DPS
mpmath.mp.dps = _common.DPS

Z2 = mpmath.zeta(2)
Z3 = mpmath.zeta(3)
Z4 = mpmath.zeta(4)
Z5 = mpmath.zeta(5)
B4 = 16 * mpmath.polylog(4, mpmath.mpf("0.5")) - mpmath.mpf(13) / 2 * Z4 - 4 * Z2 * mpmath.log(2) ** 2 + mpmath.mpf(2) / 3 * mpmath.log(2) ** 4


def beta_coeffs(nf: int) -> list[float]:
    """RunDec hep-ph/0004189 Eq. (2): mu^2 d(a)/d(mu^2) = -sum_i beta_i a^{i+2}, a = alpha_s/pi."""
    n = mpmath.mpf(nf)
    b0 = (11 - mpmath.mpf(2) / 3 * n) / 4
    b1 = (102 - mpmath.mpf(38) / 3 * n) / 16
    b2 = (mpmath.mpf(2857) / 2 - mpmath.mpf(5033) / 18 * n + mpmath.mpf(325) / 54 * n ** 2) / 64
    b3 = (
        mpmath.mpf(149753) / 6 + 3564 * Z3
        + (-mpmath.mpf(1078361) / 162 - mpmath.mpf(6508) / 27 * Z3) * n
        + (mpmath.mpf(50065) / 162 + mpmath.mpf(6472) / 81 * Z3) * n ** 2
        + mpmath.mpf(1093) / 729 * n ** 3
    ) / 256
    return [float(b0), float(b1), float(b2), float(b3)]


def gamma_m_coeffs(nf: int) -> list[float]:
    """RunDec hep-ph/0004189 Eq. (7): mu^2 d(m)/d(mu^2) = -m sum_i gamma_{m,i} a^{i+1}, a = alpha_s/pi."""
    n = mpmath.mpf(nf)
    g0 = mpmath.mpf(1)
    g1 = (mpmath.mpf(202) / 3 - mpmath.mpf(20) / 9 * n) / 16
    g2 = (1249 + (-mpmath.mpf(2216) / 27 - mpmath.mpf(160) / 3 * Z3) * n - mpmath.mpf(140) / 81 * n ** 2) / 64
    g3 = (
        mpmath.mpf(4603055) / 162 + mpmath.mpf(135680) / 27 * Z3 - 8800 * Z5
        + (-mpmath.mpf(91723) / 27 - mpmath.mpf(34192) / 9 * Z3 + 880 * Z4 + mpmath.mpf(18400) / 9 * Z5) * n
        + (mpmath.mpf(5242) / 243 + mpmath.mpf(800) / 9 * Z3 - mpmath.mpf(160) / 3 * Z4) * n ** 2
        + (-mpmath.mpf(332) / 243 + mpmath.mpf(64) / 27 * Z3) * n ** 3
    ) / 256
    return [float(g0), float(g1), float(g2), float(g3)]


def zeta_g_sq_ms(a_nf: float, nf: int, ln_mu2_mh2: float = 0.0, loops: int = 4) -> float:
    """RunDec Eq. (20): alpha_s^{(nf-1)}(mu) = zeta_g^2 * alpha_s^{(nf)}(mu).
    Consistent order for L-loop running is (L-1)-loop decoupling!
    """
    nl = nf - 1
    L = ln_mu2_mh2
    z = 1.0
    if loops >= 2:
        z += a_nf * (-L / 6.0)
    if loops >= 3:
        z += (a_nf ** 2) * (11.0 / 72.0 - 11.0 / 24.0 * L + L * L / 36.0)
    if loops >= 4:
        c3 = (
            564731.0 / 124416.0 - 82043.0 / 27648.0 * float(Z3)
            - 955.0 / 576.0 * L + 53.0 / 576.0 * L * L - L * L * L / 216.0
            + nl * (-2633.0 / 31104.0 + 67.0 / 576.0 * L - L * L / 36.0)
        )
        z += (a_nf ** 3) * c3
    return z


def zeta_m_ms(a_nf: float, nf: int, ln_mu2_mh2: float = 0.0, loops: int = 4) -> float:
    """RunDec Eq. (27): m_q^{(nf-1)}(mu) = zeta_m * m_q^{(nf)}(mu)."""
    nl = nf - 1
    L = ln_mu2_mh2
    z = 1.0
    if loops >= 3:
        z += (a_nf ** 2) * (89.0 / 432.0 - 5.0 / 36.0 * L + L * L / 12.0)
    if loops >= 4:
        c3 = (
            2951.0 / 2916.0 - 407.0 / 864.0 * float(Z3) + 5.0 / 4.0 * float(Z4) - float(B4) / 36.0
            + (-311.0 / 2592.0 - 5.0 / 6.0 * float(Z3)) * L + 175.0 / 432.0 * L * L + 29.0 / 216.0 * L * L * L
            + nl * (1327.0 / 11664.0 - 2.0 / 27.0 * float(Z3) - 53.0 / 432.0 * L - L * L * L / 108.0)
        )
        z += (a_nf ** 3) * c3
    return z


def rk4_run_alpha_and_mass_ratio(alpha0: float, mu0: float, mu1: float, nf: int, loops: int = 4, steps: int = 400) -> tuple[float, float]:
    """Integrate coupled d(a)/d(t) and d(ln m)/d(t) where t = ln(mu^2), a = alpha_s/pi."""
    if abs(mu1 - mu0) == 0.0:
        return alpha0, 1.0
    bc = beta_coeffs(nf)[:loops]
    gc = gamma_m_coeffs(nf)[:loops]
    t0 = 2.0 * math.log(mu0)
    t1 = 2.0 * math.log(mu1)
    dt = (t1 - t0) / steps
    a = alpha0 / math.pi
    lm = 0.0

    def rhs(aa: float) -> tuple[float, float]:
        ba = 0.0
        ga = 0.0
        p = aa
        for i in range(loops):
            ga -= gc[i] * p
            p *= aa
            ba -= bc[i] * p
        return ba, ga

    for _ in range(steps):
        k1a, k1m = rhs(a)
        k2a, k2m = rhs(a + 0.5 * dt * k1a)
        k3a, k3m = rhs(a + 0.5 * dt * k2a)
        k4a, k4m = rhs(a + dt * k3a)
        a += (dt / 6.0) * (k1a + 2.0 * k2a + 2.0 * k3a + k4a)
        lm += (dt / 6.0) * (k1m + 2.0 * k2m + 2.0 * k3m + k4m)
    return a * math.pi, math.exp(lm)


def decouple_down(alpha_nf: float, nf: int, ln_mu2_mh2: float = 0.0, loops: int = 4) -> tuple[float, float]:
    a = alpha_nf / math.pi
    zg2 = zeta_g_sq_ms(a, nf, ln_mu2_mh2, loops)
    zm = zeta_m_ms(a, nf, ln_mu2_mh2, loops)
    return alpha_nf * zg2, zm


def decouple_up(alpha_nl: float, nf: int, ln_mu2_mh2: float = 0.0, loops: int = 4) -> tuple[float, float]:
    """Invert alpha_nl = zeta_g^2(alpha_nf) * alpha_nf by fixed-point iteration."""
    alpha_nf = alpha_nl
    for _ in range(30):
        a = alpha_nf / math.pi
        zg2 = zeta_g_sq_ms(a, nf, ln_mu2_mh2, loops)
        alpha_new = alpha_nl / zg2
        if abs(alpha_new - alpha_nf) < 1e-15:
            alpha_nf = alpha_new
            break
        alpha_nf = alpha_new
    zm = zeta_m_ms(alpha_nf / math.pi, nf, ln_mu2_mh2, loops)
    return alpha_nf, 1.0 / zm


def run_all_to_scale(mu_target_gev: float, m_in_gev: dict, alpha_s_mz: float, mz_gev: float, loops: int = 4, match_mult: float = 1.0) -> dict:
    """Compute alpha_s(mu_target) and common-scale MSbar masses m_q(mu_target) in active-flavor scheme.

    Input conventions (PDG):
      u, d, s: m_q^{(3)}(2.0 GeV)  [NOTE: actually PDG reports u,d,s at mu=2 GeV with n_f=3 or 4!
               Wait: check! At mu=2 GeV > m_c=1.273 GeV, PDG/FLAG standard is n_f=3 (u,d,s) evolved to 2 GeV
               or n_f=4! We compute n_f=4 as default (since 2 GeV > m_c) AND check n_f=3->4 decoupling difference!]
      c: m_c^{(4)}(m_c)
      b: m_b^{(5)}(m_b)
      t: m_t^{(6)}(m_t)
    """
    mc = m_in_gev["c"]
    mb = m_in_gev["b"]
    mt = m_in_gev["t"]

    mu_b = mb * match_mult
    mu_c = mc * match_mult
    mu_t = mt * match_mult
    ln_b = 2.0 * math.log(mu_b / mb)
    ln_c = 2.0 * math.log(mu_c / mc)
    ln_t = 2.0 * math.log(mu_t / mt)

    # 1. Build alpha_s ladder from alpha_s^{(5)}(M_Z)
    as5_mb, _ = rk4_run_alpha_and_mass_ratio(alpha_s_mz, mz_gev, mu_b, 5, loops)
    as4_mb, zm_b_down = decouple_down(as5_mb, 5, ln_b, loops)
    as4_2, r4_mb_to_2 = rk4_run_alpha_and_mass_ratio(as4_mb, mu_b, 2.0, 4, loops)
    as4_mc, r4_mb_to_mc = rk4_run_alpha_and_mass_ratio(as4_mb, mu_b, mu_c, 4, loops)
    as3_mc, zm_c_down = decouple_down(as4_mc, 4, ln_c, loops)
    as3_2, r3_mc_to_2 = rk4_run_alpha_and_mass_ratio(as3_mc, mu_c, 2.0, 3, loops)
    as5_mt, r5_mz_to_mt = rk4_run_alpha_and_mass_ratio(alpha_s_mz, mz_gev, mu_t, 5, loops)
    as6_mt, zm_t_up = decouple_up(as5_mt, 6, ln_t, loops)

    # Helper: run a quark mass factor between ANY two (nf, scale) nodes on the ladder.
    def mass_factor_5_to_mu(mu_gev: float) -> tuple[float, int, float]:
        """Factor multiplying m_q^{(5)}(mu_b) to get m_q^{(active)}(mu_gev)."""
        if mu_gev < mu_c:
            _, r4 = rk4_run_alpha_and_mass_ratio(as4_mb, mu_b, mu_c, 4, loops)
            _, r3 = rk4_run_alpha_and_mass_ratio(as3_mc, mu_c, mu_gev, 3, loops)
            as_t, _ = rk4_run_alpha_and_mass_ratio(as3_mc, mu_c, mu_gev, 3, loops)
            return zm_b_down * r4 * zm_c_down * r3, 3, as_t
        elif mu_gev < mu_b:
            as_t, r4 = rk4_run_alpha_and_mass_ratio(as4_mb, mu_b, mu_gev, 4, loops)
            return zm_b_down * r4, 4, as_t
        elif mu_gev < mu_t:
            as_t, r5 = rk4_run_alpha_and_mass_ratio(as5_mb, mu_b, mu_gev, 5, loops)
            return r5, 5, as_t
        else:
            _, r5 = rk4_run_alpha_and_mass_ratio(as5_mb, mu_b, mu_t, 5, loops)
            as_t, r6 = rk4_run_alpha_and_mass_ratio(as6_mt, mu_t, mu_gev, 6, loops)
            return r5 * zm_t_up * r6, 6, as_t

    # Express every input mass at (nf=5, mu=mu_b) first!
    # For b: m_b^{(5)}(mb) -> m_b^{(5)}(mu_b)
    _, rb_mb_to_mub = rk4_run_alpha_and_mass_ratio(as5_mb if match_mult == 1.0 else rk4_run_alpha_and_mass_ratio(alpha_s_mz, mz_gev, mb, 5, loops)[0], mb, mu_b, 5, loops)
    # Wait: simplify: when match_mult==1.0, mu_b=mb so rb=1; when match_mult!=1, start from mb!
    as5_mb_exact, _ = rk4_run_alpha_and_mass_ratio(alpha_s_mz, mz_gev, mb, 5, loops)
    _, rb_to_mub = rk4_run_alpha_and_mass_ratio(as5_mb_exact, mb, mu_b, 5, loops)
    mb_5_mub = mb * rb_to_mub

    # For c: m_c^{(4)}(mc) -> m_c^{(4)}(mu_c) -> m_c^{(4)}(mu_b) -> m_c^{(5)}(mu_b)
    _, rc_mc_to_muc = rk4_run_alpha_and_mass_ratio(as4_mc if match_mult == 1.0 else rk4_run_alpha_and_mass_ratio(as4_mb, mu_b, mc, 4, loops)[0], mc, mu_c, 4, loops)
    # r4_mb_to_mc goes mu_b -> mu_c, so inverse goes mu_c -> mu_b!
    mc_5_mub = mc * rc_mc_to_muc / r4_mb_to_mc / zm_b_down

    # For u, d, s: PDG 2 GeV is n_f=3 (standard FLAG/PDG) OR n_f=4!
    # Under n_f=3 at 2 GeV: run 2 -> mu_c (nf=3), decouple UP 3->4, run mu_c -> mu_b (nf=4), decouple UP 4->5.
    # Under n_f=4 at 2 GeV: run 2 -> mu_b (nf=4), decouple UP 4->5.
    fac_nf3_to_5mub = (1.0 / r3_mc_to_2) * (1.0 / zm_c_down) * (1.0 / r4_mb_to_mc) * (1.0 / zm_b_down)
    fac_nf4_to_5mub = (1.0 / r4_mb_to_2) * (1.0 / zm_b_down)

    fac_target, nf_target, as_target = mass_factor_5_to_mu(mu_target_gev)

    out_nf3 = {}
    out_nf4 = {}
    for q in ("u", "d", "s"):
        out_nf3[q] = m_in_gev[q] * fac_nf3_to_5mub * fac_target
        out_nf4[q] = m_in_gev[q] * fac_nf4_to_5mub * fac_target
    for q, val in (("c", mc_5_mub), ("b", mb_5_mub)):
        out_nf3[q] = val * fac_target
        out_nf4[q] = val * fac_target

    # Also compute pure-QCD m_t at mu_target (starting from m_t^{(6)}(mt))
    mt_5_mub = mt / zm_t_up / (r5_mz_to_mt / rk4_run_alpha_and_mass_ratio(alpha_s_mz, mz_gev, mu_b, 5, loops)[1])
    out_nf3["t"] = mt_5_mub * fac_target
    out_nf4["t"] = mt_5_mub * fac_target

    return {
        "mu_gev": mu_target_gev,
        "nf": nf_target,
        "alpha_s": as_target,
        "masses_gev_nf3_at_2gev": out_nf3,
        "masses_gev_nf4_at_2gev": out_nf4,
        "match_mult": match_mult,
    }


def symbolic_rg_invariance() -> dict:
    """Prove exact pure-QCD RG invariance of any homogeneous degree-1/2 relation."""
    c, ms, mc, mb = sp.symbols("c ms mc mb", positive=True)
    alpha_s, beta_fn, gamma_m = sp.symbols("alpha_s beta_fn gamma_m")
    # Pure QCD: d ln m_i / d ln mu^2 = gamma_m(alpha_s), independent of flavor i!
    # Therefore m_i(mu) = c(mu) * m_i(mu_0) => R = (3*sqrt(c*ms)+sqrt(c*mc))^2/(c*mb) - 1
    R0 = (3 * sp.sqrt(ms) + sp.sqrt(mc)) ** 2 / mb - 1
    R1 = (3 * sp.sqrt(c * ms) + sp.sqrt(c * mc)) ** 2 / (c * mb) - 1
    assert sp.simplify(R1 - R0) == 0

    # With QED at 1-loop: gamma_q^{QED} = -3/(4 pi) * Q_q^2 * alpha_em  (in mu d/dmu = -6 Q_q^2 alpha/(4pi)!)
    # Difference between c (Q=+2/3) and s,b (Q=-1/3): Q_c^2 - Q_s^2 = 4/9 - 1/9 = 1/3!
    Q_s, Q_c, Q_b = sp.Rational(-1, 3), sp.Rational(2, 3), sp.Rational(-1, 3)
    assert Q_s ** 2 - Q_b ** 2 == 0
    assert Q_c ** 2 - Q_s ** 2 == sp.Rational(1, 3)
    return {
        "pure_qcd_homogeneity_verified": True,
        "qed_Q_s2_minus_Q_b2": 0,
        "qed_Q_c2_minus_Q_s2": "1/3",
        "note": "Above mu = m_b, pure QCD leaves R_{scb,2} identically invariant; only threshold-crossing from mixed scales (2 GeV, m_c, m_b) and QED (Q_c^2 - Q_s^2 = 1/3) + EW/Yukawa (above m_t) move it.",
    }


def eval_relation_with_cov(m_in_gev: dict, sig1_gev: dict, alpha_s_mz: float, sig_as: float, mz_gev: float, mu_gev: float, nf_2gev: int = 3) -> dict:
    """Compute R_{scb,2}(mu), pull Z(mu), and propagated uncertainty via central finite differences."""
    base = run_all_to_scale(mu_gev, m_in_gev, alpha_s_mz, mz_gev, loops=4)
    key = "masses_gev_nf3_at_2gev" if nf_2gev == 3 else "masses_gev_nf4_at_2gev"
    m = base[key]
    R0 = (3.0 * math.sqrt(m["s"]) + math.sqrt(m["c"])) ** 2 / m["b"] - 1.0
    mb_pred = (3.0 * math.sqrt(m["s"]) + math.sqrt(m["c"])) ** 2

    # Finite-difference covariance propagation over independent (m_s, m_c, m_b, alpha_s)
    var = 0.0
    contrib = {}
    for q in ("s", "c", "b"):
        h = 1e-4 * m_in_gev[q]
        mp = dict(m_in_gev)
        mm = dict(m_in_gev)
        mp[q] += h
        mm[q] -= h
        rp = run_all_to_scale(mu_gev, mp, alpha_s_mz, mz_gev, loops=4)[key]
        rm = run_all_to_scale(mu_gev, mm, alpha_s_mz, mz_gev, loops=4)[key]
        Rp = (3.0 * math.sqrt(rp["s"]) + math.sqrt(rp["c"])) ** 2 / rp["b"] - 1.0
        Rm = (3.0 * math.sqrt(rm["s"]) + math.sqrt(rm["c"])) ** 2 / rm["b"] - 1.0
        dR = (Rp - Rm) / (2.0 * h)
        v = (dR * sig1_gev[q]) ** 2
        contrib[q] = math.sqrt(v)
        var += v

    has = 1e-5
    rp = run_all_to_scale(mu_gev, m_in_gev, alpha_s_mz + has, mz_gev, loops=4)[key]
    rm = run_all_to_scale(mu_gev, m_in_gev, alpha_s_mz - has, mz_gev, loops=4)[key]
    Rp = (3.0 * math.sqrt(rp["s"]) + math.sqrt(rp["c"])) ** 2 / rp["b"] - 1.0
    Rm = (3.0 * math.sqrt(rm["s"]) + math.sqrt(rm["c"])) ** 2 / rm["b"] - 1.0
    dR_as = (Rp - Rm) / (2.0 * has)
    v_as = (dR_as * sig_as) ** 2
    contrib["alpha_s"] = math.sqrt(v_as)
    var += v_as
    sig_R = math.sqrt(var)

    # Also compute perturbative matching-scale variation (match_mult = 0.5 vs 2.0)
    r_half = run_all_to_scale(mu_gev, m_in_gev, alpha_s_mz, mz_gev, loops=4, match_mult=0.5)[key]
    r_two = run_all_to_scale(mu_gev, m_in_gev, alpha_s_mz, mz_gev, loops=4, match_mult=2.0)[key]
    R_half = (3.0 * math.sqrt(r_half["s"]) + math.sqrt(r_half["c"])) ** 2 / r_half["b"] - 1.0
    R_two = (3.0 * math.sqrt(r_two["s"]) + math.sqrt(r_two["c"])) ** 2 / r_two["b"] - 1.0

    return {
        "mu_gev": mu_gev,
        "nf_target": base["nf"],
        "alpha_s_target": base["alpha_s"],
        "masses_mev": {q: m[q] * 1000.0 for q in ("u", "d", "s", "c", "b")},
        "mb_pred_mev": mb_pred * 1000.0,
        "R_scb2": R0,
        "sigma_R_1sigma": sig_R,
        "pull_sigma": R0 / sig_R,
        "error_budget_1sigma": contrib,
        "match_scale_band_R": [min(R_half, R_two), max(R_half, R_two)],
    }


def main() -> None:
    sym = symbolic_rg_invariance()
    z90 = float(_common.z_quantile_90().mid())

    # 1. Verify RunDec Table 1 (alpha_s^(5)(M_Z)=0.118, M_Z=91.187, M_b=4.7)
    rundec_check = {}
    for L in (1, 2, 3, 4):
        as_mb, _ = rk4_run_alpha_and_mass_ratio(0.118, 91.187, 4.7, 5, loops=L, steps=800)
        as_1g, _ = rk4_run_alpha_and_mass_ratio(0.118, 91.187, 1.0, 5, loops=L, steps=800)
        rundec_check[f"loop_{L}"] = {
            "as_Mb_calc": as_mb,
            "as_Mb_table1": _common.RUNDEC_TABLE1["alpha_s_mb_exact"][L],
            "as_Mb_abs_diff": abs(as_mb - _common.RUNDEC_TABLE1["alpha_s_mb_exact"][L]),
            "as_1GeV_calc": as_1g,
            "as_1GeV_table1": _common.RUNDEC_TABLE1["alpha_s_1gev_exact"][L],
            "as_1GeV_abs_diff": abs(as_1g - _common.RUNDEC_TABLE1["alpha_s_1gev_exact"][L]),
        }

    # 2. Check convergence steps=200 vs 800
    a200, r200 = rk4_run_alpha_and_mass_ratio(0.1180, 91.1880, 4.183, 5, loops=4, steps=200)
    a800, r800 = rk4_run_alpha_and_mass_ratio(0.1180, 91.1880, 4.183, 5, loops=4, steps=800)
    conv_diff = {"alpha_s_diff": abs(a200 - a800), "mass_ratio_diff": abs(r200 - r800)}
    assert conv_diff["alpha_s_diff"] < 1e-11 and conv_diff["mass_ratio_diff"] < 1e-11

    # 3. Compute common-scale results for PDG 2025 & PDG 2026
    results = {}
    for label, pdg in (("pdg2025", _common.PDG_2025), ("pdg2026", _common.PDG_2026)):
        m_gev = {q: pdg["masses_mev"][q] / 1000.0 for q in ("u", "d", "s", "c", "b", "t")}
        s_gev = {q: (pdg["half_widths_90_mev"][q] / z90) / 1000.0 for q in ("u", "d", "s", "c", "b")}
        as_mz = pdg["alpha_s_mz"]["val"]
        sig_as = pdg["alpha_s_mz"]["err"]
        mz = pdg["mz_gev"]["val"]

        scales_nf3 = {}
        scales_nf4 = {}
        for sname, mu_val in [
            ("mc", m_gev["c"]),
            ("2GeV", 2.0),
            ("mb", m_gev["b"]),
            ("MZ", mz),
            ("mt", m_gev["t"]),
        ]:
            scales_nf3[sname] = eval_relation_with_cov(m_gev, s_gev, as_mz, sig_as, mz, mu_val, nf_2gev=3)
            scales_nf4[sname] = eval_relation_with_cov(m_gev, s_gev, as_mz, sig_as, mz, mu_val, nf_2gev=4)

        # Mixed-scale benchmark (PDG reference values as-is)
        ms, mc, mb = pdg["masses_mev"]["s"], pdg["masses_mev"]["c"], pdg["masses_mev"]["b"]
        ss, sc, sb = s_gev["s"] * 1000, s_gev["c"] * 1000, s_gev["b"] * 1000
        R_mix = (3.0 * math.sqrt(ms) + math.sqrt(mc)) ** 2 / mb - 1.0
        L_mix = 3.0 * math.sqrt(ms) + math.sqrt(mc)
        dR_ds = 3.0 * L_mix / (mb * math.sqrt(ms))
        dR_dc = L_mix / (mb * math.sqrt(mc))
        dR_db = -L_mix * L_mix / (mb * mb)
        sig_R_mix = math.sqrt((dR_ds * ss) ** 2 + (dR_dc * sc) ** 2 + (dR_db * sb) ** 2)

        results[label] = {
            "mixed_scale": {
                "R_scb2": R_mix,
                "sigma_R_1sigma": sig_R_mix,
                "pull_sigma": R_mix / sig_R_mix,
                "mb_pred_mev": L_mix * L_mix,
            },
            "common_scales_nf3_at_2GeV": scales_nf3,
            "common_scales_nf4_at_2GeV": scales_nf4,
        }

    # 4. Cross-check against Antusch-Hinze-Saad (2510.01312) at M_Z and Table 2 (1, 3, 10, 100 TeV)
    ahs_mz = _common.AHS_2025_2024PDG["mz"]
    v_sqrt2 = ahs_mz["v_gev"] / math.sqrt(2.0)
    m_ahs_mz = {q: ahs_mz[f"y{q}"][0] * v_sqrt2 * 1000.0 for q in ("s", "c", "b")}
    our_mz = results["pdg2025"]["common_scales_nf3_at_2GeV"]["MZ"]["masses_mev"]
    ahs_mz_check = {
        q: {
            "ahs_mev": m_ahs_mz[q],
            "our_4loop_qcd_mev": our_mz[q],
            "rel_diff_pct": (our_mz[q] / m_ahs_mz[q] - 1.0) * 100.0,
        }
        for q in ("s", "c", "b")
    }
    R_ahs_mz = (3 * math.sqrt(ahs_mz["ys"][0]) + math.sqrt(ahs_mz["yc"][0])) ** 2 / ahs_mz["yb"][0] - 1.0

    ahs_high = {}
    for tscale, yd in _common.AHS_2025_2024PDG["table2_yukawas"].items():
        ys, yc, yb = yd["ys"][0], yd["yc"][0], yd["yb"][0]
        sys_e = 0.5 * (yd["ys"][1] + yd["ys"][2])
        syc_e = 0.5 * (yd["yc"][1] + yd["yc"][2])
        syb_e = 0.5 * (yd["yb"][1] + yd["yb"][2])
        L = 3 * math.sqrt(ys) + math.sqrt(yc)
        R = L * L / yb - 1.0
        sigR = math.sqrt((3 * L / (yb * math.sqrt(ys)) * sys_e) ** 2 + (L / (yb * math.sqrt(yc)) * syc_e) ** 2 + (L * L / (yb * yb) * syb_e) ** 2)
        ahs_high[tscale] = {"R_scb2": R, "sigma_R_1sigma": sigR, "pull_sigma": R / sigR}

    # 5. Estimate 1-loop QED shift from m_c to M_Z:
    #    m_q(mu) / m_q(mu_0) ~ (mu/mu_0)^{-6 Q_q^2 alpha/(4 pi)} => (m_c/m_s) shifts by (M_Z/m_c)^{-6*(1/3)*alpha/(4pi)}
    alpha_em = 1.0 / 128.0
    qed_ratio_mc_to_mz = (91.188 / 1.273) ** (-6.0 * (1.0 / 3.0) * alpha_em / (4.0 * math.pi))
    # Shift in R_{scb,2} when sqrt(m_c) shifts by sqrt(qed_ratio)
    m_mz_c = results["pdg2025"]["common_scales_nf3_at_2GeV"]["MZ"]["masses_mev"]
    R_noqed = (3 * math.sqrt(m_mz_c["s"]) + math.sqrt(m_mz_c["c"])) ** 2 / m_mz_c["b"] - 1.0
    R_qed = (3 * math.sqrt(m_mz_c["s"]) + math.sqrt(m_mz_c["c"] * qed_ratio_mc_to_mz)) ** 2 / m_mz_c["b"] - 1.0

    # 6. LEE saturation note (exact MC LEE probability computed in Theorem 5).
    out = {
        "theorem": "Theorem 3: 4-loop QCD MSbar RG running + 3-loop decoupling (mixed vs common scale)",
        "sympy_rg_invariance": sym,
        "B4_exact": float(B4),
        "B4_rundec_printed": _common.RUNDEC_TABLE1["B4_printed"],
        "rundec_table1_check": rundec_check,
        "rk4_convergence_200_vs_800": conv_diff,
        "results": results,
        "ahs_2510_01312_mz_check": ahs_mz_check,
        "ahs_2510_01312_R_mz": R_ahs_mz,
        "ahs_2510_01312_high_scales": ahs_high,
        "qed_1loop_shift_mc_to_mz": {
            "mc_over_ms_factor": qed_ratio_mc_to_mz,
            "delta_R_scb2": R_qed - R_noqed,
            "note": "Order-of-magnitude 1-loop QED check (alpha_em ~ 1/128); exact EW/QED+Yukawa included in 2510.01312.",
        },
        "lee_saturation_note": "Common-scale |R_scb2| ~ 0.16-0.23 is 450-640x larger than mixed-scale 0.000360; exact MC LEE probability computed in Theorem 5.",
    }
    _common.write_json(_common.DATA_DIR / "results_t3.json", out)
    r25_mb = results["pdg2025"]["common_scales_nf3_at_2GeV"]["mb"]
    r25_mz = results["pdg2025"]["common_scales_nf3_at_2GeV"]["MZ"]
    r26_mz = results["pdg2026"]["common_scales_nf3_at_2GeV"]["MZ"]
    print(f"T3 done: RunDec L4 Mb diff={rundec_check['loop_4']['as_Mb_abs_diff']:.4f}, 1GeV diff={rundec_check['loop_4']['as_1GeV_abs_diff']:.4f}")
    print(f"  PDG25 mixed R={results['pdg2025']['mixed_scale']['R_scb2']:+.6f} ({results['pdg2025']['mixed_scale']['pull_sigma']:+.3f} sigma)")
    print(f"  PDG25 @mb(nf3) R={r25_mb['R_scb2']:+.6f} ({r25_mb['pull_sigma']:+.2f} sigma), @MZ R={r25_mz['R_scb2']:+.6f} ({r25_mz['pull_sigma']:+.2f} sigma)")
    print(f"  PDG26 @MZ(nf3) R={r26_mz['R_scb2']:+.6f} ({r26_mz['pull_sigma']:+.2f} sigma)")
    print(f"  AHS MZ R={R_ahs_mz:+.6f}, s diff={ahs_mz_check['s']['rel_diff_pct']:+.2f}%, c diff={ahs_mz_check['c']['rel_diff_pct']:+.2f}%, b diff={ahs_mz_check['b']['rel_diff_pct']:+.2f}%")


if __name__ == "__main__":
    main()
