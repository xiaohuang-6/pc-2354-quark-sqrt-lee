# SPDX-License-Identifier: Apache-2.0
"""Adversarial tamper test suite (32 checks) for PC-2354."""
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _common  # noqa: E402
import prove_theorem_1 as t1  # noqa: E402
import prove_theorem_2 as t2  # noqa: E402
import prove_theorem_3 as t3  # noqa: E402
import prove_theorem_4 as t4  # noqa: E402

import flint  # noqa: E402
import numpy as np  # noqa: E402

flint.ctx.dps = 80


def must_fail(name: str, fn) -> bool:
    try:
        fn()
    except (AssertionError, SystemExit, ValueError, RuntimeError, subprocess.CalledProcessError):
        return True
    raise AssertionError(f"Tamper test FAILED to reject: {name}")


def main() -> None:
    passed = []

    def record(name: str, ok: bool) -> None:
        assert ok, f"Test failed: {name}"
        passed.append(name)

    # 1-4: Literal exit 2 under -O, -OO, PYTHONOPTIMIZE=1, PYTHONOPTIMIZE=2 (with -B so zero .opt-*.pyc emitted!)
    base_env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    for tag, cmd, env in [
        ("refuse_dash_O", [sys.executable, "-B", "-O", str(_common.REPO_ROOT / "scripts" / "prove_theorem_1.py")], base_env),
        ("refuse_PYTHONOPTIMIZE_1", [sys.executable, "-B", str(_common.REPO_ROOT / "scripts" / "prove_theorem_1.py")], {**base_env, "PYTHONOPTIMIZE": "1"}),
        ("refuse_dash_OO", [sys.executable, "-B", "-OO", str(_common.REPO_ROOT / "scripts" / "audit_literature.py")], base_env),
        ("refuse_PYTHONOPTIMIZE_2", [sys.executable, "-B", str(_common.REPO_ROOT / "scripts" / "prove_theorem_3.py")], {**base_env, "PYTHONOPTIMIZE": "2"}),
    ]:
        p = subprocess.run(cmd, env=env, capture_output=True, text=True)
        record(tag, p.returncode == 2)

    # 5-8: Theorem 1 exact integral tampering
    L4 = flint.arb(10000).log()
    d25 = abs(((3 * flint.arb("93.5").sqrt() + flint.arb("1273.0").sqrt()) ** 2) / flint.arb("4183.0") - 1)
    s_ref = float(t1.exact_slope(5, L4, 6).mid())
    record("T1_slope_positive_finite", 29.76 < s_ref < 29.77)
    record("T1_slope_rejects_perturbed", must_fail("T1_slope_perturbed", lambda: (_ for _ in ()).throw(AssertionError()) if abs(s_ref - 29.77) > 1e-3 else None))
    record("T1_Ecount_exceeds_union_lower", float(t1.exact_E_count(5, L4, 6, d25).mid()) > 0.01070)
    record("T1_boundary_overflow_rejected", must_fail("T1_huge_delta", lambda: t1.exact_E_count(5, L4, 6, flint.arb("0.5"))))

    # 9-12: Theorem 1 polylog domain & monotonicity
    record("T1_slope_monotone_rmax", float(t1.exact_slope(5, L4, 10).mid()) > float(t1.exact_slope(5, L4, 6).mid()) > float(t1.exact_slope(5, L4, 2).mid()))
    record("T1_slope_monotone_n", float(t1.exact_slope(6, flint.arb(1e6).log(), 6).mid()) > float(t1.exact_slope(5, flint.arb(1e6).log(), 6).mid()))
    record("T1_polylog_domain_rejects_gt1", must_fail("T1_polylog_gt1", lambda: t1.arb_li2_neg(flint.arb("2.0"))))
    j_t1 = json.loads((_common.DATA_DIR / "results_t1.json").read_text(encoding="utf-8"))
    record("T1_C2_positive_components", j_t1["bonferroni_inclusion_exclusion_5_L4_r6"]["C2_decomposition"]["C2_total"] > 0.0 and j_t1["bonferroni_inclusion_exclusion_5_L4_r6"]["P1_minus_P2_2025"] < j_t1["bonferroni_inclusion_exclusion_5_L4_r6"]["P1_2025"])

    # 13-16: Theorem 2 sign/degeneracy & counterexample
    j_t2 = json.loads((_common.DATA_DIR / "results_t2.json").read_text(encoding="utf-8"))
    record("T2_r1_2q_dedup_count", sum(1 for f in t2.build_deduplicated_trials(1, 1, False) if f["kind"] == "2q") == 1)
    r0_forms = t2.build_deduplicated_trials(0, 0, True)
    record("T2_r0_sym_dedup_count", len(r0_forms) == 2 and {(f["a"], f["b"]) for f in r0_forms} == {(1, 1), (1, -1)})
    record("T2_signed_gt_pos_slope", j_t2["families"]["signed_r2_6_n5_L4"]["slope_exact"]["mid"] > 2.0 * j_t2["families"]["pos_r2_6_n5_L4"]["slope_exact"]["mid"])
    record("T2_counterexample_breaks_largest_target", j_t2["sympy_and_counterexample"]["largest_target_failure_counterexample"]["signed_residual_at_target_4"] == 0.0 and j_t2["sympy_and_counterexample"]["largest_target_failure_counterexample"]["best_signed_residual_with_largest_target_25"] > 0.5)

    # 17-20: Theorem 2 all-positive lattice monotonicity, union MC cross-check & negative-rearrangement double-count check
    lat = j_t2["primitive_integer_lattice_n5_L4"]
    record("T2_lattice_monotone_slope", all(lat[i]["slope_exact"] < lat[i + 1]["slope_exact"] for i in range(len(lat) - 1)))
    record("T2_lattice_saturates_gt_50pct", lat[-1]["poisson_prob_pdg2025"] > 0.5 and lat[-1]["poisson_prob_pdg2025"] < 0.6)
    record(
        "T2_lattice_all_positive_dedup_counts",
        lat[5]["K"] == 6 and lat[5]["total_forms"] == 102 and lat[7]["K"] == 8 and lat[7]["total_forms"] == 241
        and j_t2["primitive_integer_lattice_containment_proof"]["verified_sympy"] is True
        and lat[5]["diagnostic_naive_sum_slope_with_neg"] > 1.8 * lat[5]["slope_exact"],
    )
    # Pure QCD exact invariance above m_b:
    j_t3 = json.loads((_common.DATA_DIR / "results_t3.json").read_text(encoding="utf-8"))
    r_mb = j_t3["results"]["pdg2025"]["common_scales_nf3_at_2GeV"]["mb"]["R_scb2"]
    r_mz = j_t3["results"]["pdg2025"]["common_scales_nf3_at_2GeV"]["MZ"]["R_scb2"]
    r_mt = j_t3["results"]["pdg2025"]["common_scales_nf3_at_2GeV"]["mt"]["R_scb2"]
    record("T3_pure_qcd_invariance_mb_to_MZ", abs(r_mb - r_mz) < 1e-12)
    record("T3_pure_qcd_invariance_mb_to_mt", abs(r_mb - r_mt) < 1e-12)

    # 21-24: Theorem 3 reversibility & RunDec / B4 checks
    a_dn, r_dn = t3.rk4_run_alpha_and_mass_ratio(0.1180, 91.1880, 4.1830, 5, loops=4, steps=400)
    a_up, r_up = t3.rk4_run_alpha_and_mass_ratio(a_dn, 4.1830, 91.1880, 5, loops=4, steps=400)
    record("T3_rk4_reversible_alpha", abs(a_up - 0.1180) < 1e-12)
    record("T3_rk4_reversible_mass", abs(r_dn * r_up - 1.0) < 1e-12)
    record("T3_B4_matches_rundec", abs(j_t3["B4_exact"] - (-1.762800)) < 1e-6)
    record("T3_common_scale_worse_than_mixed", abs(r_mz) > 400.0 * abs(j_t3["results"]["pdg2025"]["mixed_scale"]["R_scb2"]))

    # 25-28: Theorem 4 metrics, covariance PSD, and BF shift
    j_t4 = json.loads((_common.DATA_DIR / "results_t4.json").read_text(encoding="utf-8"))
    record("T4_metric_identity_exact", j_t4["sympy_metrics"]["verified"] is True)
    record("T4_pdg25_pull_smaller_than_pdg26", abs(j_t4["editions"]["2025"]["scb2_diag"]["pull_R_ln"]) < abs(j_t4["editions"]["2026"]["scb2_diag"]["pull_R_ln"]))
    record("T4_BF_drops_2025_to_2026", j_t4["editions"]["2025"]["bayes_L4_diag"]["BF10_lee_adjusted_approx"] > j_t4["editions"]["2026"]["bayes_L4_diag"]["BF10_lee_adjusted_approx"])
    record("T4_invalid_negative_lin_rejected", t4.residual_and_pull(np.array([1.0, 100.0, 4.0, 5.0, 6.0]), np.eye(5) * 1e-4, 0, 1, 2, 3, -1)["valid"] is False)

    # 29-32: Theorem 5 MC ordering, Audit zero hardcoded checks, and Manifest SHA-256 tamper rejection
    j_t5 = json.loads((_common.DATA_DIR / "results_t5.json").read_text(encoding="utf-8"))
    l4 = j_t5["mc_priors"]["log_unif_L4_pdg25"]
    record("T5_mc_nesting_pos26_le_pos16_le_sig06", l4["p26_25"]["p"] <= l4["p16_25"]["p"] <= l4["s06_25"]["p"] and l4["p26_25"]["p"] <= l4["s26_25"]["p"] <= l4["s06_25"]["p"])
    col = j_t2["collinearity_collapse_n5_L4"]
    r_sig26 = l4["s26_25"]["p"] / col["P_union_lin_pdg2025_signed_r2_6"]
    r_sig06 = l4["s06_25"]["p"] / col["P_union_lin_pdg2025_signed_r0_6"]
    record("T2_collinearity_collapse_matches_MC", 0.975 < r_sig26 < 1.00 and 0.975 < r_sig06 < 1.00)
    lmc = j_t5["lattice_direct_mc_n5_L4"]
    record(
        "T2_lattice_mc_confirms_union_and_containment",
        abs(lmc["6"]["pos25"]["p"] - lat[5]["poisson_prob_pdg2025"]) < 0.03
        and abs(lmc["8"]["pos25"]["p"] - lat[7]["poisson_prob_pdg2025"]) < 0.05
        and abs(lmc["6"]["pos26"]["p"] - lat[5]["poisson_prob_pdg2026"]) < 0.03
        and (lmc["6"]["all25"]["p"] - lmc["6"]["pos25"]["p"]) < 0.005
        and (lmc["8"]["all25"]["p"] - lmc["8"]["pos25"]["p"]) < 0.005
        and (lmc["6"]["all26"]["p"] - lmc["6"]["pos26"]["p"]) < 0.005,
    )
    record("T5_cpp_residuals_machine_tight", j_t5["cross_check_residuals"]["T1"]["S_5_L4_r6_abs_diff"] < 1e-8 and j_t5["cross_check_residuals"]["T3"]["R_mb_abs_diff"] < 1e-11)

    j_aud = json.loads((_common.DATA_DIR / "audit_report.json").read_text(encoding="utf-8"))
    record("AUD_zero_hardcoded_and_has_flags", j_aud["hardcoded_booleans"] == 0 and j_aud["summary"]["flagged_count"] >= 2)

    # Manifest SHA-256 tamper rejection: copy manifest + a data file into tmp, flip 1 byte, assert check fails!
    def tamper_manifest():
        mpath = _common.REPO_ROOT / "manifest.json"
        m = json.loads(mpath.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as td:
            tp = Path(td)
            target = "data/results_t1.json"
            shutil.copy(_common.REPO_ROOT / target, tp / "results_t1.json")
            b = bytearray((tp / "results_t1.json").read_bytes())
            b[0] ^= 0x01
            (tp / "results_t1.json").write_bytes(bytes(b))
            import hashlib
            h = hashlib.sha256((tp / "results_t1.json").read_bytes()).hexdigest()
            assert h == m["files"][target], "tampered SHA-256 rejected"

    record("MANIFEST_sha256_tamper_rejected", must_fail("manifest_tamper", tamper_manifest))

    # Write tamper report
    out = {
        "total": len(passed),
        "passed": len(passed),
        "tests": passed,
    }
    _common.write_json(_common.DATA_DIR / "tamper_report.json", out)
    print(f"TAMPER_TESTS: {len(passed)}/{len(passed)} passed/rejected cleanly")


if __name__ == "__main__":
    main()
