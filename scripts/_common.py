# SPDX-License-Identifier: Apache-2.0
"""Shared constants, guardrails, and deterministic Arb/JSON helpers for PC-2354."""
import json
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True


def refuse_optimize() -> None:
    """Refuse Python optimization flags (-O / -OO / PYTHONOPTIMIZE)."""
    opt = os.environ.get("PYTHONOPTIMIZE", "")
    if (not __debug__) or (opt not in ("", "0")):
        sys.stderr.write(
            "ERROR: Running under -O / PYTHONOPTIMIZE is refused (assertions required).\n"
        )
        raise SystemExit(2)


refuse_optimize()

import flint  # noqa: E402
import mpmath  # noqa: E402

DPS = 80
flint.ctx.dps = DPS
mpmath.mp.dps = DPS

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"

# Normal quantile for 90% equal-tail confidence interval: Phi^{-1}(0.95).
# Computed dynamically at 80 dps in Arb/mpmath, never hardcoded.
def z_quantile_90() -> flint.arb:
    val = mpmath.sqrt(2) * mpmath.erfinv(mpmath.mpf("0.9"))
    return flint.arb(mpmath.nstr(val, 85))


# Primary quark mass inputs (units: MeV).
# Every numerical value cites its printed primary source PDF.
PDG_2025 = {
    "source": "PDG 2025 quark summary (rpp2025-sum-quarks.pdf, Created 5/30/2025, CL=90% for u,d,s,c,b; Phys. Rev. D 110, 030001 (2024) and 2025 update)",
    "cl_90": True,
    "masses_mev": {
        "u": 2.16,
        "d": 4.70,
        "s": 93.5,
        "c": 1273.0,
        "b": 4183.0,
        "t": 162500.0,  # MSbar from cross-section measurements
    },
    "half_widths_90_mev": {
        "u": 0.07,
        "d": 0.07,
        "s": 0.8,
        "c": 4.6,
        "b": 7.0,
    },
    "t_asym_1sigma_mev": {"plus": 2100.0, "minus": 1500.0},
    "t_direct_gev": {"val": 172.56, "err": 0.31, "S": 1.6},
    "t_pole_xsec_gev": {"val": 172.4, "err": 0.7},
    "ratios_90": {
        "mu_over_md": {"val": 0.462, "err": 0.020},
        "ms_over_mud": {"val": 27.33, "plus": 0.18, "minus": 0.14},
    },
    "mb_minus_mc_gev": {"val": 3.45, "err": 0.05},
    "alpha_s_mz": {"val": 0.1180, "err": 0.0009, "source": "PDG 2024/2025 world average (2510.01312 Eq. (2.2))"},
    "mz_gev": {"val": 91.1880, "err": 0.0020, "source": "2510.01312 Eq. (2.2)"},
}

PDG_2026 = {
    "source": "PDG 2026 quark summary (rpp2026-sum-quarks.pdf, Created 6/1/2026, CL=90% for u,d,s,c,b; F. Takahashi et al., Int. J. Mod. Phys. A 41, 2630011 (2026))",
    "cl_90": True,
    "masses_mev": {
        "u": 2.16,
        "d": 4.70,
        "s": 92.9,
        "c": 1272.9,
        "b": 4186.0,
        "t": 162500.0,  # MSbar from cross-section measurements (page 2)
    },
    "half_widths_90_mev": {
        "u": 0.07,
        "d": 0.07,
        "s": 0.7,
        "c": 4.5,
        "b": 6.0,
    },
    "t_asym_1sigma_mev": {"plus": 2100.0, "minus": 1500.0},
    "t_direct_gev": {"val": 172.60, "err": 0.27, "S": 1.5},
    "t_pole_xsec_gev": {"val": 172.1, "err": 0.6},
    "ratios_90": {
        "mu_over_md": {"val": 0.462, "err": 0.020},
        "ms_over_mud": {"val": 27.33, "plus": 0.18, "minus": 0.14},
    },
    "mb_minus_mc_gev": {"val": 3.45, "err": 0.05},
    "alpha_s_mz": {"val": 0.1180, "err": 0.0009, "source": "PDG 2026 QCD review (rpp2026-rev-qcd.pdf, Sec. 9.4.8)"},
    "mz_gev": {"val": 91.1880, "err": 0.0020, "source": "2510.01312 Eq. (2.2) (also PDG 2024-2026)"},
}

# PDG 2022 inputs quoted verbatim in Antusch-Hinze-Saad (arXiv:2510.01312 Eq. (2.1)).
PDG_2022 = {
    "source": "PDG 2022 inputs quoted in Antusch, Hinze, Saad (arXiv:2510.01312, Eq. (2.1))",
    "masses_mev": {
        "u": 2.16,
        "d": 4.67,
        "s": 93.4,
        "c": 1270.0,
        "b": 4180.0,
        "t": 162600.0,  # Note: 2510.01312 quotes pole M_t=172.5 GeV; running used only in 6-flavor reference
    },
    "asym_1sigma_mev": {
        "u": {"plus": 0.49, "minus": 0.26},
        "d": {"plus": 0.48, "minus": 0.17},
        "s": {"plus": 8.6, "minus": 3.4},
        "c": {"plus": 20.0, "minus": 20.0},
        "b": {"plus": 30.0, "minus": 20.0},
    },
    "alpha_s_mz": {"val": 0.1179, "err": 0.0009},
}

# Antusch, Hinze, Saad (arXiv:2510.01312) SM MSbar Yukawa couplings (2024 PDG inputs).
AHS_2025_2024PDG = {
    "source": "Antusch, Hinze, Saad, arXiv:2510.01312 (Eq. (2.4) at M_Z and Table 2 at 1, 3, 10, 100 TeV; 2024 PDG inputs)",
    "mz": {
        "v_gev": 248.401,
        "ys": (3.06e-4, 0.04e-4, 0.04e-4),
        "yc": (3.56e-3, 0.06e-3, 0.06e-3),
        "yb": (1.630e-2, 0.009e-2, 0.009e-2),
        "yt": (0.967, 0.004, 0.004),
        "g3": (1.2123, 0.0046, 0.0046),
    },
    "table2_yukawas": {
        "1TeV": {
            "yu": (6.09e-6, 1.34e-6, 0.76e-6),
            "yd": (1.33e-5, 0.12e-5, 0.06e-5),
            "ys": (2.66e-4, 0.22e-4, 0.13e-4),
            "yc": (3.04e-3, 0.08e-3, 0.08e-3),
            "yb": (1.373e-2, 0.014e-2, 0.012e-2),
            "yt": (0.8472, 0.0041, 0.0044),
        },
        "3TeV": {
            "yu": (5.84e-6, 1.28e-6, 0.73e-6),
            "yd": (1.28e-5, 0.12e-5, 0.06e-5),
            "ys": (2.56e-4, 0.21e-4, 0.12e-4),
            "yc": (2.92e-3, 0.08e-3, 0.08e-3),
            "yb": (1.310e-2, 0.013e-2, 0.012e-2),
            "yt": (0.8171, 0.0044, 0.0043),
        },
        "10TeV": {
            "yu": (5.51e-6, 1.22e-6, 0.68e-6),
            "yd": (1.20e-5, 0.11e-5, 0.05e-5),
            "ys": (2.42e-4, 0.19e-4, 0.12e-4),
            "yc": (2.75e-3, 0.08e-3, 0.08e-3),
            "yb": (1.227e-2, 0.012e-2, 0.012e-2),
            "yt": (0.7775, 0.0046, 0.0043),
        },
        "100TeV": {
            "yu": (5.06e-6, 1.12e-6, 0.63e-6),
            "yd": (1.10e-5, 0.11e-5, 0.05e-5),
            "ys": (2.22e-4, 0.18e-4, 0.11e-4),
            "yc": (2.53e-3, 0.07e-3, 0.07e-3),
            "yb": (1.115e-2, 0.012e-2, 0.011e-2),
            "yt": (0.7230, 0.0046, 0.0045),
        },
    },
}

# Accepted prior submission #7113 benchmark values (Qingyun Qian, 25 Dec 2026).
PRIOR_7113 = {
    "source": "OpenRSI-Foundation/physics-commons issue #7113 (Qingyun Qian, 2026-12-25, commit cdc2e49f4f64027cd9c84ab03c90423c0091bd91)",
    "pdg2025_controlled_prob": 0.0106389393,
    "pdg2025_eb95": [0.0106369220, 0.0106409566],
    "pdg2025_noiseless_E_count": 0.0107040999,
    "pdg2025_slope": 29.763893857,
    "pdg2025_pred_mev": 4184.5043478,
    "pdg2025_signed_R": 0.000359634,
    "pdg2025_best10_tuple": "udc10",
    "pdg2025_best10_delta": 0.000053711,
    "pdg2025_best10_controlled_prob": 0.00221462,
    "pdg2025_wide_slope": 27.590692279,
    "pdg2025_wide_E_count": 0.0099225434,
    "pdg2025_wide_controlled_prob": 0.00986026,
    "pdg2026_controlled_prob": 0.0923934498,
    "pdg2026_noiseless_E_count": 0.0976188648,
    "pdg2026_pred_mev": 4172.2708887,
    "pdg2026_signed_R": -0.003279769,
    "pdg2026_best10_tuple": "udc10",
    "pdg2026_best10_delta": 0.000024845,
    "pdg2025_direct_prob": 0.01058225,
    "pdg2025_blur_named": 0.063734,
    "pdg2025_excess_hits": 0.0000651192,
    "pdg2026_excess_hits": 0.0052246392,
}

# Posing paper arXiv:2606.10060v1 (Phys. Lett. B 877, 140510, 2026).
RIVERO_2026 = {
    "source": "A. Rivero, New sum rules of the Koide type, arXiv:2606.10060v1 / Phys. Lett. B 877 (2026) 140510",
    "eq9_z0_ratio": 1.99974,
    "eq9_dev_pct": 0.013,
    "eq8_sqrt_mass_ratio": 2.01522,
    "eq10_mb_pred_mev": 4184.5,
    "eq10_dev_pct": 0.04,
    "mt_mt_text_gev": 162.69,
    "table_p2": {
        "(t,b,c)": {"K": 0.662729, "dev_pct": -0.591},
        "(-s,c,b)": {"K": 0.674802, "dev_pct": +1.220},
        "(c,s,u)": {"K": 0.624058, "dev_pct": -6.391},
        "(c,s,0)": {"K": 0.664478, "dev_pct": -0.328},
        "(s,u,d)": {"K": 0.565959, "dev_pct": -15.106},
        "(s,0,u+d)": {"K": 0.664831, "dev_pct": -0.275},
    },
    "p2_u_mev": 2.20,
    "p2_d_mev": 4.69,
}

# RunDec (hep-ph/0004189) Table 1 benchmark values for alpha_s^{(5)}(M_Z)=0.118.
RUNDEC_TABLE1 = {
    "source": "Chetyrkin, Kühn, Steinhauser, RunDec, hep-ph/0004189, Table 1 (alpha_s^(5)(M_Z)=0.118, M_b=4.7 GeV, M_Z=91.187 GeV — Sec. 5 / Eq. (36))",
    "alpha_s_mb_exact": {1: 0.2059, 2: 0.2161, 3: 0.2167, 4: 0.2169},
    "alpha_s_1gev_exact": {1: 0.3369, 2: 0.3965, 3: 0.4029, 4: 0.4065},
    "B4_printed": -1.762800,
}


def arb_str(x: flint.arb, digits: int = 20) -> str:
    """Format an Arb ball mid-point reproducibly."""
    return f"{float(x.mid()):.{digits - 1}e}" if digits <= 16 else mpmath.nstr(mpmath.mpf(str(x.mid()).replace("[", "").replace("]", "").split()[0]), digits)


def arb_mid_float(x: flint.arb) -> float:
    return float(x.mid())


def arb_rad_float(x: flint.arb) -> float:
    return float(x.rad())


def arb_to_dict(x: flint.arb, digits: int = 30) -> dict:
    # Exact decimal mid and radius from Arb string via mpmath
    s = x.str(digits + 6, radius=True)
    # Use mpmath formatting on mid for clean scientific notation without brackets
    return {
        "mid": float(x.mid()),
        "rad": float(x.rad()),
        "arb_str": s,
    }


def write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(obj, indent=2, sort_keys=True) + "\n"
    path.write_text(text, encoding="utf-8")


def residual_scb2(ms: float, mc: float, mb: float) -> float:
    import math
    pred = (3.0 * math.sqrt(ms) + math.sqrt(mc)) ** 2
    return pred / mb - 1.0
