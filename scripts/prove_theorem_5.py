# SPDX-License-Identifier: Apache-2.0
"""Theorem 5: Multi-prior 17-model ISO C++17 Monte Carlo & cross-check aggregator.

Parses deterministic output from zero-warning ISO C++17 (`src/crosscheck.cpp`, compiled with
`-std=c++17 -O2 -Wall -Wextra -Werror`, seed=23542026, N=2,000,000 per prior = 34M spectra),
attaches exact Wilson 95% intervals, and cross-checks T1/T2/T3/T4 + #7113 benchmarks.
"""
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _common  # noqa: E402


def wilson_95(p: float, n: int) -> list[float]:
    z = 1.959963984540054
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = z * math.sqrt(p * (1.0 - p) / n + z2 / (4.0 * n * n)) / denom
    return [max(0.0, center - half), min(1.0, center + half)]


def run_cpp_crosscheck() -> str:
    src = _common.REPO_ROOT / "src" / "crosscheck.cpp"
    with tempfile.TemporaryDirectory() as td:
        exe = Path(td) / "crosscheck"
        subprocess.run(
            ["g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", "-o", str(exe), str(src), "-lm"],
            check=True,
        )
        proc = subprocess.run([str(exe)], check=True, capture_output=True, text=True)
        return proc.stdout


def parse_kv(tokens: list[str]) -> dict:
    out = {}
    for tok in tokens:
        if "=" in tok:
            k, v = tok.split("=", 1)
            try:
                out[k] = int(v)
            except ValueError:
                out[k] = float(v)
    return out


def main() -> None:
    raw = run_cpp_crosscheck()
    cpp_t1 = cpp_t2 = cpp_t3 = cpp_t4 = None
    mc = {}
    lat_mc = {}
    for line in raw.strip().splitlines():
        parts = line.split()
        if parts[0] == "T1":
            cpp_t1 = parse_kv(parts[1:])
        elif parts[0] == "T2":
            cpp_t2 = parse_kv(parts[1:])
        elif parts[0] == "T3":
            cpp_t3 = parse_kv(parts[1:])
        elif parts[0] == "T4":
            cpp_t4 = parse_kv(parts[1:])
        elif parts[0] == "LAT":
            kv = parse_kv(parts[1:])
            K = kv.pop("K")
            n = kv.pop("n")
            lat_mc[str(K)] = {
                "K": K,
                "n": n,
                **{k: {"p": p, "wilson95": wilson_95(p, n)} for k, p in kv.items()},
            }
        elif parts[0] == "MC":
            name = parts[1]
            kv = parse_kv(parts[2:])
            n = kv.pop("n")
            entry = {"n": n}
            for k, p in kv.items():
                entry[k] = {"p": p, "wilson95": wilson_95(p, n)}
            mc[name] = entry

    # Load T1, T2, T3, T4 JSONs for quantitative cross-checks
    t1 = json.loads((_common.DATA_DIR / "results_t1.json").read_text(encoding="utf-8"))
    t2 = json.loads((_common.DATA_DIR / "results_t2.json").read_text(encoding="utf-8"))
    t3 = json.loads((_common.DATA_DIR / "results_t3.json").read_text(encoding="utf-8"))
    t4 = json.loads((_common.DATA_DIR / "results_t4.json").read_text(encoding="utf-8"))

    # Compute exact cross-check residuals
    cc = {
        "T1": {
            "S_5_L4_r6_abs_diff": abs(cpp_t1["S_5_L4_r6"] - t1["exact_arb_slopes"]["S_5_L4_r6"]["mid"]),
            "S_5_L6_r6_abs_diff": abs(cpp_t1["S_5_L6_r6"] - t1["exact_arb_slopes"]["S_5_L6_r6"]["mid"]),
            "EK_25_abs_diff": abs(cpp_t1["EK_25"] - t1["exact_arb_E_counts"]["EK_25_L4_r6"]["mid"]),
            "EK_26_abs_diff": abs(cpp_t1["EK_26"] - t1["exact_arb_E_counts"]["EK_26_L4_r6"]["mid"]),
        },
        "T2": {
            "CE_min_pos_26": cpp_t2["min_pos_26"],
            "CE_min_signed_26": cpp_t2["min_signed_26"],
            "signed_largest_target_fails": bool(cpp_t2["min_signed_26"] < 1e-12 and cpp_t2["min_pos_26"] > 1e-2),
        },
        "T3": {
            "as5_mb_abs_diff": abs(cpp_t3["as5_mb"] - t3["results"]["pdg2025"]["common_scales_nf3_at_2GeV"]["mb"]["alpha_s_target"]),
            "ms_mb_mev_abs_diff": abs(cpp_t3["ms_mb_mev"] - t3["results"]["pdg2025"]["common_scales_nf3_at_2GeV"]["mb"]["masses_mev"]["s"]),
            "mc_mb_mev_abs_diff": abs(cpp_t3["mc_mb_mev"] - t3["results"]["pdg2025"]["common_scales_nf3_at_2GeV"]["mb"]["masses_mev"]["c"]),
            "R_mb_abs_diff": abs(cpp_t3["R_mb"] - t3["results"]["pdg2025"]["common_scales_nf3_at_2GeV"]["mb"]["R_scb2"]),
        },
        "T4": {
            "d25_abs_diff": abs(cpp_t4["d25"] - t4["editions"]["2025"]["scb2_diag"]["abs_R_m"]),
            "d26_abs_diff": abs(cpp_t4["d26"] - t4["editions"]["2026"]["scb2_diag"]["abs_R_m"]),
            "z25_abs_diff": abs(cpp_t4["z25"] - abs(t4["editions"]["2025"]["scb2_diag"]["pull_R_ln"])),
            "z26_abs_diff": abs(cpp_t4["z26"] - abs(t4["editions"]["2026"]["scb2_diag"]["pull_R_ln"])),
        },
    }

    assert cc["T1"]["S_5_L4_r6_abs_diff"] < 1e-8
    assert cc["T1"]["EK_25_abs_diff"] < 1e-10
    assert cc["T3"]["R_mb_abs_diff"] < 1e-11
    assert cc["T4"]["z25_abs_diff"] < 1e-10

    # Check MC vs #7113 baseline (1.06389% PDG25, 9.2393% PDG26) and T2 linear slopes!
    mc_l4 = mc["log_unif_L4_pdg25"]
    mc_l4_26 = mc["log_unif_L4_pdg26"]
    vs_7113 = {
        "pdg25_mc_p": mc_l4["p26_25"]["p"],
        "pdg25_prior_7113": _common.PRIOR_7113["pdg2025_controlled_prob"],
        "pdg25_z_diff": (mc_l4["p26_25"]["p"] - _common.PRIOR_7113["pdg2025_controlled_prob"]) / math.sqrt(mc_l4["p26_25"]["p"] * (1.0 - mc_l4["p26_25"]["p"]) / mc_l4["n"]),
        "pdg26_mc_p": mc_l4_26["p26_26"]["p"],
        "pdg26_prior_7113": _common.PRIOR_7113["pdg2026_controlled_prob"],
        "pdg26_z_diff": (mc_l4_26["p26_26"]["p"] - _common.PRIOR_7113["pdg2026_controlled_prob"]) / math.sqrt(mc_l4_26["p26_26"]["p"] * (1.0 - mc_l4_26["p26_26"]["p"]) / mc_l4_26["n"]),
    }

    vs_t2_slopes = {}
    for mc_key, t2_key in [
        ("p26_25", "pos_r2_6_n5_L4"),
        ("p16_25", "pos_r1_6_n5_L4"),
        ("s26_25", "signed_r2_6_n5_L4"),
        ("s06_25", "signed_r0_6_n5_L4"),
    ]:
        p_mc = mc_l4[mc_key]["p"]
        p_lin = t2["families"][t2_key]["first_order_at_scb2_2025"]
        vs_t2_slopes[mc_key] = {
            "mc_p": p_mc,
            "t2_linear_S_delta": p_lin,
            "overlap_ratio_mc_over_lin": p_mc / p_lin,
        }

    # Summarize spread across all 17 priors for PDG 2025 positive r=2..6 (excluding negative control ginibre if flagged, report both)
    p25_all = {k: v["p26_25"]["p"] for k, v in mc.items()}
    p25_hier = {k: v for k, v in p25_all.items() if k != "ginibre_3x3_6f"}

    out = {
        "theorem": "Theorem 5: Multi-prior 17-model ISO C++17 Monte Carlo & machine-precision cross-checks",
        "cpp_compile_flags": "g++ -std=c++17 -O2 -Wall -Wextra -Werror",
        "prng": "xoshiro256** seeded via SplitMix64(23542026)",
        "n_per_prior": mc_l4["n"],
        "total_spectra": sum(v["n"] for v in mc.values()),
        "cpp_raw_cross_checks": {"T1": cpp_t1, "T2": cpp_t2, "T3": cpp_t3, "T4": cpp_t4},
        "cross_check_residuals": cc,
        "vs_prior_7113": vs_7113,
        "vs_t2_linear_slopes_L4_pdg25": vs_t2_slopes,
        "mc_priors": mc,
        "lattice_direct_mc_n5_L4": lat_mc,
        "summary_pdg25_pos_r2_6": {
            "min_all": min(p25_all.items(), key=lambda kv: kv[1]),
            "max_all": max(p25_all.items(), key=lambda kv: kv[1]),
            "min_hierarchical": min(p25_hier.items(), key=lambda kv: kv[1]),
            "max_hierarchical": max(p25_hier.items(), key=lambda kv: kv[1]),
        },
    }
    _common.write_json(_common.DATA_DIR / "results_t5.json", out)
    # Persist deterministic stdout line summary for audit/verify readability
    (_common.DATA_DIR / "cpp_crosscheck.txt").write_text(raw, encoding="utf-8")
    print(f"T5 done: {len(mc)} priors, {out['total_spectra']} total spectra")
    print(f"  CC: T1_S={cc['T1']['S_5_L4_r6_abs_diff']:.2e}, T1_EK={cc['T1']['EK_25_abs_diff']:.2e}, T3_Rmb={cc['T3']['R_mb_abs_diff']:.2e}, T4_z25={cc['T4']['z25_abs_diff']:.2e}")
    print(f"  L4 PDG25: pos26={mc_l4['p26_25']['p']*100:.4f}% (z={vs_7113['pdg25_z_diff']:+.2f} vs #7113), pos16={mc_l4['p16_25']['p']*100:.4f}%, sig26={mc_l4['s26_25']['p']*100:.4f}%, sig06={mc_l4['s06_25']['p']*100:.4f}%, pull25={mc_l4['pull25']['p']*100:.4f}%")
    print(f"  L4 PDG26: pos26={mc_l4_26['p26_26']['p']*100:.4f}% (z={vs_7113['pdg26_z_diff']:+.2f} vs #7113), sig26={mc_l4_26['s26_26']['p']*100:.4f}%, pull26={mc_l4['pull26']['p']*100:.4f}%")
    if lat_mc:
        print(f"  LAT MC K=6: pos25={lat_mc['6']['pos25']['p']*100:.3f}% all25={lat_mc['6']['all25']['p']*100:.3f}% pos26={lat_mc['6']['pos26']['p']*100:.3f}% all26={lat_mc['6']['all26']['p']*100:.3f}%")
        print(f"  LAT MC K=8: pos25={lat_mc['8']['pos25']['p']*100:.3f}% all25={lat_mc['8']['all25']['p']*100:.3f}% pos26={lat_mc['8']['pos26']['p']*100:.3f}% all26={lat_mc['8']['all26']['p']*100:.3f}%")


if __name__ == "__main__":
    main()
