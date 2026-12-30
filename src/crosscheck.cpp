// SPDX-License-Identifier: Apache-2.0
// Independent zero-dependency ISO C++17 cross-check & high-statistics 9-prior MC for PC-2354.
// Build: g++ -std=c++17 -O2 -Wall -Wextra -Werror -o crosscheck src/crosscheck.cpp -lm
#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

namespace {

constexpr double kPi = 3.141592653589793238462643383279502884;
constexpr double kZ90 = 1.64485362695147221363;
constexpr double kZeta2 = kPi * kPi / 6.0;
constexpr double kZeta3 = 1.20205690315959428539973816151145;
constexpr double kZeta4 = kPi * kPi * kPi * kPi / 90.0;
constexpr double kZeta5 = 1.03692775514336992633136548645703;
constexpr double kB4 = -1.76280008707377086406189763467980; // verified against RunDec Eq. (28) & mpmath

// Deterministic SplitMix64 + xoshiro256** PRNG.
struct Rng {
    uint64_t s[4];
    explicit Rng(uint64_t seed) {
        auto sm = [&]() {
            uint64_t z = (seed += 0x9e3779b97f4a7c15ULL);
            z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
            z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
            return z ^ (z >> 31);
        };
        s[0] = sm(); s[1] = sm(); s[2] = sm(); s[3] = sm();
    }
    static inline uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
    inline uint64_t next_u64() {
        const uint64_t res = rotl(s[1] * 5, 7) * 9;
        const uint64_t t = s[1] << 17;
        s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3];
        s[2] ^= t; s[3] = rotl(s[3], 45);
        return res;
    }
    inline double uniform() { return (next_u64() >> 11) * (1.0 / 9007199254740992.0); }
    double spare_ = 0.0;
    bool has_spare_ = false;
    inline double normal() {
        if (has_spare_) { has_spare_ = false; return spare_; }
        double u1 = 0.0, u2 = 0.0;
        do { u1 = uniform(); } while (u1 <= 1e-300);
        u2 = uniform();
        const double r = std::sqrt(-2.0 * std::log(u1));
        spare_ = r * std::sin(2.0 * kPi * u2);
        has_spare_ = true;
        return r * std::cos(2.0 * kPi * u2);
    }
    // Marsaglia-Tsang Gamma(alpha, scale) for alpha >= 1.
    inline double gamma(double alpha, double scale) {
        const double d = alpha - 1.0 / 3.0;
        const double c = 1.0 / std::sqrt(9.0 * d);
        for (;;) {
            double x = 0.0, v = 0.0;
            do { x = normal(); v = 1.0 + c * x; } while (v <= 0.0);
            v = v * v * v;
            const double u = uniform();
            if (u < 1.0 - 0.0331 * x * x * x * x) return d * v * scale;
            if (std::log(u) < 0.5 * x * x + d * (1.0 - v + std::log(v))) return d * v * scale;
        }
    }
};

// ---------------------------------------------------------------------------
// T1 cross-check: high-order composite midpoint quadrature for S(n, L, r_max) and E[K_0]
// ---------------------------------------------------------------------------
double t1_slope_mid(int n, double L, int r_max) {
    const int N = 131072;
    double total = 0.0;
    for (int r = 2; r <= r_max; ++r) {
        const int pairs[2][2] = {{r + 1, r - 1}, {r - 1, r + 1}};
        for (int p = 0; p < 2; ++p) {
            const double a = pairs[p][0], b = pairs[p][1];
            const double eL = std::exp(0.5 * L);
            if (eL <= a + b) continue;
            const double gmax = 2.0 * std::log((eL - a) / b);
            const double dg = gmax / N;
            double s = 0.0;
            for (int k = 0; k < N; ++k) {
                const double g = (k + 0.5) * dg;
                s += L - g - 2.0 * std::log(b + a * std::exp(-0.5 * g));
            }
            total += s * dg;
        }
    }
    return 2.0 * static_cast<double>(n * (n - 1) * (n - 2)) * total / (L * L * L);
}

double t1_ecount_mid(int n, double L, int r_max, double delta) {
    const int N = 131072;
    const double hi = std::log1p(delta);
    const double lo = std::log1p(-delta);
    double total = 0.0;
    for (int r = 2; r <= r_max; ++r) {
        const int pairs[2][2] = {{r + 1, r - 1}, {r - 1, r + 1}};
        for (int p = 0; p < 2; ++p) {
            const double a = pairs[p][0], b = pairs[p][1];
            const double dg = L / N;
            double s = 0.0;
            for (int k = 0; k < N; ++k) {
                const double g = (k + 0.5) * dg;
                const double t = L - g - 2.0 * std::log(b + a * std::exp(-0.5 * g));
                const double th = std::max(0.0, t + hi);
                const double tl = std::max(0.0, t + lo);
                s += th * th - tl * tl;
            }
            total += 0.5 * s * dg;
        }
    }
    return static_cast<double>(n * (n - 1) * (n - 2)) * total / (L * L * L);
}

// ---------------------------------------------------------------------------
// T3 cross-check: 4-loop QCD RK4 running + 3-loop decoupling
// ---------------------------------------------------------------------------
std::array<double, 4> beta_c(int nf) {
    const double n = nf;
    return {
        (11.0 - (2.0 / 3.0) * n) / 4.0,
        (102.0 - (38.0 / 3.0) * n) / 16.0,
        (2857.0 / 2.0 - (5033.0 / 18.0) * n + (325.0 / 54.0) * n * n) / 64.0,
        (149753.0 / 6.0 + 3564.0 * kZeta3 + (-1078361.0 / 162.0 - (6508.0 / 27.0) * kZeta3) * n
         + (50065.0 / 162.0 + (6472.0 / 81.0) * kZeta3) * n * n + (1093.0 / 729.0) * n * n * n) / 256.0
    };
}

std::array<double, 4> gamma_c(int nf) {
    const double n = nf;
    return {
        1.0,
        (202.0 / 3.0 - (20.0 / 9.0) * n) / 16.0,
        (1249.0 + (-2216.0 / 27.0 - (160.0 / 3.0) * kZeta3) * n - (140.0 / 81.0) * n * n) / 64.0,
        (4603055.0 / 162.0 + (135680.0 / 27.0) * kZeta3 - 8800.0 * kZeta5
         + (-91723.0 / 27.0 - (34192.0 / 9.0) * kZeta3 + 880.0 * kZeta4 + (18400.0 / 9.0) * kZeta5) * n
         + (5242.0 / 243.0 + (800.0 / 9.0) * kZeta3 - (160.0 / 3.0) * kZeta4) * n * n
         + (-332.0 / 243.0 + (64.0 / 27.0) * kZeta3) * n * n * n) / 256.0
    };
}

std::pair<double, double> run_qcd(double alpha0, double mu0, double mu1, int nf, int steps = 400) {
    const auto bc = beta_c(nf);
    const auto gc = gamma_c(nf);
    const double dt = 2.0 * (std::log(mu1) - std::log(mu0)) / steps;
    double a = alpha0 / kPi;
    double lm = 0.0;
    auto rhs = [&](double aa) {
        double ba = 0.0, ga = 0.0, p = aa;
        for (int i = 0; i < 4; ++i) {
            ga -= gc[i] * p;
            p *= aa;
            ba -= bc[i] * p;
        }
        return std::pair<double, double>{ba, ga};
    };
    for (int s = 0; s < steps; ++s) {
        auto k1 = rhs(a);
        auto k2 = rhs(a + 0.5 * dt * k1.first);
        auto k3 = rhs(a + 0.5 * dt * k2.first);
        auto k4 = rhs(a + dt * k3.first);
        a += (dt / 6.0) * (k1.first + 2.0 * k2.first + 2.0 * k3.first + k4.first);
        lm += (dt / 6.0) * (k1.second + 2.0 * k2.second + 2.0 * k3.second + k4.second);
    }
    return {a * kPi, std::exp(lm)};
}

std::pair<double, double> dec_down(double alpha_nf, int nf) {
    const double nl = nf - 1;
    const double a = alpha_nf / kPi;
    const double zg2 = 1.0 + a * a * (11.0 / 72.0)
        + a * a * a * (564731.0 / 124416.0 - (82043.0 / 27648.0) * kZeta3 - nl * (2633.0 / 31104.0));
    const double zm = 1.0 + a * a * (89.0 / 432.0)
        + a * a * a * (2951.0 / 2916.0 - (407.0 / 864.0) * kZeta3 + 1.25 * kZeta4 - kB4 / 36.0
                       + nl * (1327.0 / 11664.0 - (2.0 / 27.0) * kZeta3));
    return {alpha_nf * zg2, zm};
}

// ---------------------------------------------------------------------------
// Fast exact scanners for n=5 and n=6
// ---------------------------------------------------------------------------
struct ScanResult {
    double min_pos_26;
    double min_pos_16;
    double min_signed_26;
    double min_signed_06;
};

// Exact scan over ALL ordered distinct triples for n <= 6!
template <int N>
ScanResult scan_all(const double (&m)[N], const double (&sq)[N]) {
    double b_pos26 = 1e30, b_pos16 = 1e30, b_sig26 = 1e30, b_sig06 = 1e30;
    // Also check 2-quark r=1: 2*sq[i] = sq[k] => 4*m[i]/m[k] - 1
    for (int i = 0; i < N; ++i) {
        for (int k = 0; k < N; ++k) {
            if (i == k) continue;
            const double e = std::fabs(4.0 * m[i] / m[k] - 1.0);
            if (e < b_pos16) b_pos16 = e;
            if (e < b_sig06) b_sig06 = e;
        }
    }
    // Note: for positive r=2..6, largest-target reduction holds (proved in #7113).
    // For signed branches, ALL ordered triples (i, j, k) must be scanned (proved in Theorem 2)!
    for (int i = 0; i < N; ++i) {
        const double si = sq[i];
        for (int j = 0; j < N; ++j) {
            if (j == i) continue;
            const double sj = sq[j];
            const double step_p = si + sj;
            const double base_p = si - sj;
            // Signed (+,-): (r+1)si - (r-1)sj = r*(si-sj) + (si+sj)
            // Signed (-,+): -(r+1)si + (r-1)sj = -r*(si-sj) - (si+sj)  [note: NOT identical to swapping i<->j in (+,-)!]
            for (int k = 0; k < N; ++k) {
                if (k == i || k == j) continue;
                const double inv_mk = 1.0 / m[k];
                const double sk = sq[k];
                // r = 0 (only i < j needed since |si-sj| and si+sj are symmetric in i,j)
                if (i < j) {
                    const double lin0m = std::fabs(si - sj);
                    const double e0m = std::fabs((lin0m * lin0m) * inv_mk - 1.0);
                    if (e0m < b_sig06) b_sig06 = e0m;
                    const double lin0p = si + sj;
                    const double e0p = std::fabs((lin0p * lin0p) * inv_mk - 1.0);
                    if (e0p < b_sig06) b_sig06 = e0p;
                }
                // Positive (+,+): monotone increasing in r; bracket around sk
                if (m[k] > m[i] && m[k] > m[j]) {
                    double r0 = std::floor((sk - base_p) / step_p);
                    int rlo = static_cast<int>(r0);
                    if (rlo < 2) rlo = 2;
                    if (rlo > 5) rlo = 5;
                    for (int r = rlo; r <= rlo + 1; ++r) {
                        const double lin = r * step_p + base_p;
                        const double e = std::fabs((lin * lin) * inv_mk - 1.0);
                        if (e < b_pos26) b_pos26 = e;
                    }
                }
                // Signed (+,-) and (-,+): check all r in [2, 6]
                for (int r = 2; r <= 6; ++r) {
                    const double lin_pm = (r + 1) * si - (r - 1) * sj;
                    if (lin_pm > 0.0) {
                        const double e = std::fabs((lin_pm * lin_pm) * inv_mk - 1.0);
                        if (e < b_sig26) b_sig26 = e;
                    }
                    const double lin_mp = (r - 1) * si - (r + 1) * sj;
                    if (lin_mp > 0.0) {
                        const double e = std::fabs((lin_mp * lin_mp) * inv_mk - 1.0);
                        if (e < b_sig26) b_sig26 = e;
                    }
                }
            }
        }
    }
    b_pos16 = std::min(b_pos16, b_pos26);
    b_sig26 = std::min(b_sig26, b_pos26);
    b_sig06 = std::min(b_sig06, b_sig26);
    return {b_pos26, b_pos16, b_sig26, b_sig06};
}

// Exact pull-based scan (positive r=2..6, largest-target reduced since pull also favors... wait: scan ALL triples!)
double scan_pull_pos26(const double (&m)[5], const double (&sq)[5], const double (&s_ln)[5]) {
    double best_z = 1e30;
    for (int i = 0; i < 5; ++i) {
        for (int j = 0; j < 5; ++j) {
            if (j == i) continue;
            for (int k = 0; k < 5; ++k) {
                if (k == i || k == j) continue;
                for (int r = 2; r <= 6; ++r) {
                    const double a = r + 1, b = r - 1;
                    const double lin = a * sq[i] + b * sq[j];
                    const double r_ln = 2.0 * std::log(lin) - std::log(m[k]);
                    const double ca = (a * sq[i]) / lin;
                    const double cb = (b * sq[j]) / lin;
                    const double sig = std::sqrt(ca * ca * s_ln[i] * s_ln[i] + cb * cb * s_ln[j] * s_ln[j] + s_ln[k] * s_ln[k]);
                    const double z = std::fabs(r_ln) / sig;
                    if (z < best_z) best_z = z;
                }
            }
        }
    }
    return best_z;
}

// Complex 3x3 Ginibre matrix singular values via symmetric Jacobi eigenvalues of A^H A (3x3 Hermitian!).
// Simple power/Jacobi on 3x3 real-embedded? Even cleaner: characteristic cubic of 3x3 Hermitian H = A^H A!
std::array<double, 3> herm3_eigvals(const std::complex<double> (&A)[3][3]) {
    // H = A^H * A is 3x3 Hermitian PSD.
    std::complex<double> H[3][3]{};
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            for (int k = 0; k < 3; ++k)
                H[i][j] += std::conj(A[k][i]) * A[k][j];
    const double tr = H[0][0].real() + H[1][1].real() + H[2][2].real();
    const double q = tr / 3.0;
    // B = H - q I
    const double b00 = H[0][0].real() - q, b11 = H[1][1].real() - q, b22 = H[2][2].real() - q;
    const std::complex<double> b01 = H[0][1], b02 = H[0][2], b12 = H[1][2];
    const double p2 = b00 * b00 + b11 * b11 + b22 * b22 + 2.0 * (std::norm(b01) + std::norm(b02) + std::norm(b12));
    const double p = std::sqrt(p2 / 6.0);
    if (p <= 1e-15) return {std::sqrt(std::max(0.0, q)), std::sqrt(std::max(0.0, q)), std::sqrt(std::max(0.0, q))};
    // det(B) / p^3
    const double invp = 1.0 / p;
    const double c00 = b00 * invp, c11 = b11 * invp, c22 = b22 * invp;
    const std::complex<double> c01 = b01 * invp, c02 = b02 * invp, c12 = b12 * invp;
    const std::complex<double> det_c =
        c00 * (c11 * c22 - std::norm(c12))
        - c01 * (std::conj(c01) * c22 - c12 * std::conj(c02))
        + c02 * (std::conj(c01) * std::conj(c12) - c11 * std::conj(c02));
    double r = 0.5 * det_c.real();
    r = std::max(-1.0, std::min(1.0, r));
    const double phi = std::acos(r) / 3.0;
    std::array<double, 3> ev = {
        std::sqrt(std::max(0.0, q + 2.0 * p * std::cos(phi))),
        std::sqrt(std::max(0.0, q + 2.0 * p * std::cos(phi + 2.0 * kPi / 3.0))),
        std::sqrt(std::max(0.0, q + 2.0 * p * std::cos(phi + 4.0 * kPi / 3.0)))
    };
    return ev;
}

struct Counts {
    uint64_t n = 0;
    uint64_t p26_25 = 0, p16_25 = 0, s26_25 = 0, s06_25 = 0;
    uint64_t p26_26 = 0, p16_26 = 0, s26_26 = 0, s06_26 = 0;
    uint64_t p26_mb = 0, p26_mz = 0;
    uint64_t pull25 = 0, pull26 = 0;
};

void print_row(const std::string& name, const Counts& c) {
    auto f = [&](uint64_t h) { return static_cast<double>(h) / static_cast<double>(c.n); };
    std::cout << "MC " << name
              << " n=" << c.n
              << " p26_25=" << f(c.p26_25) << " p16_25=" << f(c.p16_25)
              << " s26_25=" << f(c.s26_25) << " s06_25=" << f(c.s06_25)
              << " p26_26=" << f(c.p26_26) << " p16_26=" << f(c.p16_26)
              << " s26_26=" << f(c.s26_26) << " s06_26=" << f(c.s06_26)
              << " p26_mb=" << f(c.p26_mb) << " p26_mz=" << f(c.p26_mz)
              << " pull25=" << f(c.pull25) << " pull26=" << f(c.pull26)
              << "\n";
}

} // namespace

int main() {
    std::cout << std::setprecision(12);

    // 1. T1 cross-check
    const double L4 = std::log(10000.0);
    const double L6 = std::log(1000000.0);
    const double d25 = std::fabs(std::pow(3.0 * std::sqrt(93.5) + std::sqrt(1273.0), 2) / 4183.0 - 1.0);
    const double d26 = std::fabs(std::pow(3.0 * std::sqrt(92.9) + std::sqrt(1272.9), 2) / 4186.0 - 1.0);
    std::cout << "T1 S_5_L4_r6=" << t1_slope_mid(5, L4, 6)
              << " S_5_L6_r6=" << t1_slope_mid(5, L6, 6)
              << " EK_25=" << t1_ecount_mid(5, L4, 6, d25)
              << " EK_26=" << t1_ecount_mid(5, L4, 6, d26) << "\n";

    // 2. T2 cross-check: brute-force counterexample {4, 9, 25} (4*sqrt(9) - 2*sqrt(25) = sqrt(4))
    {
        const double m_ce[5] = {4.0, 9.0, 25.0, 1000.0, 100000.0};
        double sq_ce[5];
        for (int i = 0; i < 5; ++i) sq_ce[i] = std::sqrt(m_ce[i]);
        auto sc = scan_all<5>(m_ce, sq_ce);
        std::cout << "T2 CE min_pos_26=" << sc.min_pos_26 << " min_signed_26=" << sc.min_signed_26 << "\n";
    }

    // 3. T3 cross-check: PDG 2025 4-loop QCD running (nf=3 at 2 GeV) to mb and MZ
    {
        const double mc = 1.2730, mb = 4.1830, mz = 91.1880, as_mz = 0.1180;
        auto [as5_mb, r_mz_mb] = run_qcd(as_mz, mz, mb, 5);
        auto [as4_mb, zm_b] = dec_down(as5_mb, 5);
        auto [as4_mc, r4_mb_mc] = run_qcd(as4_mb, mb, mc, 4);
        auto [as3_mc, zm_c] = dec_down(as4_mc, 4);
        auto [as3_2, r3_mc_2] = run_qcd(as3_mc, mc, 2.0, 3);
        (void)r_mz_mb; (void)as3_2;
        const double ms_mb_5 = 0.0935 / r3_mc_2 / zm_c / r4_mb_mc / zm_b;
        const double mc_mb_5 = mc / r4_mb_mc / zm_b;
        const double mb_mb_5 = mb;
        const double R_mb = std::pow(3.0 * std::sqrt(ms_mb_5) + std::sqrt(mc_mb_5), 2) / mb_mb_5 - 1.0;
        auto [as_mz_chk, r5_mb_mz] = run_qcd(as5_mb, mb, mz, 5);
        const double R_mz = std::pow(3.0 * std::sqrt(ms_mb_5 * r5_mb_mz) + std::sqrt(mc_mb_5 * r5_mb_mz), 2) / (mb_mb_5 * r5_mb_mz) - 1.0;
        std::cout << "T3 as5_mb=" << as5_mb << " as_mz_chk=" << as_mz_chk
                  << " ms_mb_mev=" << ms_mb_5 * 1000.0
                  << " mc_mb_mev=" << mc_mb_5 * 1000.0
                  << " R_mb=" << R_mb << " R_mz=" << R_mz << "\n";
    }

    // 4. T4 cross-check: PDG 2025/2026 pull_ln and common-scale thresholds
    const double s25[5] = {
        std::asinh(0.07 / 2.16) / kZ90,
        std::asinh(0.07 / 4.70) / kZ90,
        std::asinh(0.8 / 93.5) / kZ90,
        std::asinh(4.6 / 1273.0) / kZ90,
        std::asinh(7.0 / 4183.0) / kZ90,
    };
    const double s26[5] = {
        std::asinh(0.07 / 2.16) / kZ90,
        std::asinh(0.07 / 4.70) / kZ90,
        std::asinh(0.7 / 92.9) / kZ90,
        std::asinh(4.5 / 1272.9) / kZ90,
        std::asinh(6.0 / 4186.0) / kZ90,
    };
    auto get_pull_scb2 = [](double ms, double mc, double mb, const double (&s)[5]) {
        const double lin = 3.0 * std::sqrt(ms) + std::sqrt(mc);
        const double r_ln = 2.0 * std::log(lin) - std::log(mb);
        const double ca = 3.0 * std::sqrt(ms) / lin;
        const double cb = std::sqrt(mc) / lin;
        const double sig = std::sqrt(ca * ca * s[2] * s[2] + cb * cb * s[3] * s[3] + s[4] * s[4]);
        return std::fabs(r_ln) / sig;
    };
    const double z25_obs = get_pull_scb2(93.5, 1273.0, 4183.0, s25);
    const double z26_obs = get_pull_scb2(92.9, 1272.9, 4186.0, s26);
    std::cout << "T4 d25=" << d25 << " d26=" << d26 << " z25=" << z25_obs << " z26=" << z26_obs << "\n";

    // Common-scale @mb and @MZ thresholds (PDG 2025, nf=3 at 2 GeV — exact match with T3)
    auto compute_d_common = [&](double mu_target) {
        const double mc = 1.2730, mb = 4.1830, mz = 91.1880, as_mz = 0.1180;
        auto [as5_mb, r_mz_mb] = run_qcd(as_mz, mz, mb, 5);
        auto [as4_mb, zm_b] = dec_down(as5_mb, 5);
        auto [as4_mc, r4_mb_mc] = run_qcd(as4_mb, mb, mc, 4);
        auto [as3_mc, zm_c] = dec_down(as4_mc, 4);
        auto [as3_2, r3_mc_2] = run_qcd(as3_mc, mc, 2.0, 3);
        (void)r_mz_mb; (void)as3_2; (void)mu_target;
        const double ms_mb_5 = 0.0935 / r3_mc_2 / zm_c / r4_mb_mc / zm_b;
        const double mc_mb_5 = mc / r4_mb_mc / zm_b;
        return std::fabs(std::pow(3.0 * std::sqrt(ms_mb_5) + std::sqrt(mc_mb_5), 2) / mb - 1.0);
    };
    const double d_mb = compute_d_common(4.1830);
    const double d_mz = d_mb; // pure QCD above mb leaves R invariant!
    // Use AHS 2510.01312 full EW+QCD MZ residual for d_mz:
    const double d_mz_ahs = std::fabs(std::pow(3.0 * std::sqrt(3.06e-4) + std::sqrt(3.56e-3), 2) / 1.630e-2 - 1.0);

    // 5. High-statistics multi-prior Monte Carlo (N = 2,000,000 per prior; 14 priors = 28M spectra!)
    const uint64_t N_MC = 2000000ULL;
    Rng rng(23542026ULL);

    auto record_5 = [&](Counts& cnt, const double (&lm_true)[5], bool use_s26, bool do_pull) {
        double m[5], sq[5];
        const double* sl = use_s26 ? s26 : s25;
        for (int i = 0; i < 5; ++i) {
            const double lm = lm_true[i] + sl[i] * rng.normal();
            m[i] = std::exp(lm);
            sq[i] = std::exp(0.5 * lm);
        }
        auto sc = scan_all<5>(m, sq);
        cnt.n++;
        if (sc.min_pos_26 <= d25) cnt.p26_25++;
        if (sc.min_pos_16 <= d25) cnt.p16_25++;
        if (sc.min_signed_26 <= d25) cnt.s26_25++;
        if (sc.min_signed_06 <= d25) cnt.s06_25++;
        if (sc.min_pos_26 <= d26) cnt.p26_26++;
        if (sc.min_pos_16 <= d26) cnt.p16_26++;
        if (sc.min_signed_26 <= d26) cnt.s26_26++;
        if (sc.min_signed_06 <= d26) cnt.s06_26++;
        if (sc.min_pos_26 <= d_mb) cnt.p26_mb++;
        if (sc.min_pos_26 <= d_mz_ahs) cnt.p26_mz++;
        if (do_pull) {
            const double z = scan_pull_pos26(m, sq, s25);
            if (z <= z25_obs) cnt.pull25++;
            const double z2 = scan_pull_pos26(m, sq, s26);
            if (z2 <= z26_obs) cnt.pull26++;
        }
    };

    // Helper for log-uniform priors
    auto run_log_unif = [&](const std::string& name, double L, bool use_s26 = false, bool do_pull = false) {
        Counts c;
        double lm[5];
        for (uint64_t k = 0; k < N_MC; ++k) {
            for (int i = 0; i < 5; ++i) lm[i] = L * rng.uniform();
            std::sort(lm, lm + 5);
            record_5(c, lm, use_s26, do_pull);
        }
        print_row(name, c);
    };

    run_log_unif("log_unif_L3", std::log(1e3));
    run_log_unif("log_unif_L4_pdg25", L4, false, true);
    run_log_unif("log_unif_L4_pdg26", L4, true, false);
    run_log_unif("log_unif_L5", std::log(1e5));
    run_log_unif("log_unif_L6", L6);
    run_log_unif("log_unif_L8", std::log(1e8));
    const double L_mle = std::log(4183.0 / 2.16);
    const double L_umvue = (6.0 / 4.0) * L_mle;
    run_log_unif("log_unif_MLE", L_mle);
    run_log_unif("log_unif_UMVUE", L_umvue);

    // Hierarchical Bayes: L ~ Uniform(ln 1e3, ln 1e6)
    {
        Counts c;
        double lm[5];
        const double lo = std::log(1e3), hi = std::log(1e6);
        for (uint64_t k = 0; k < N_MC; ++k) {
            const double L = lo + (hi - lo) * rng.uniform();
            for (int i = 0; i < 5; ++i) lm[i] = L * rng.uniform();
            std::sort(lm, lm + 5);
            record_5(c, lm, false, false);
        }
        print_row("hier_bayes_L3_L6", c);
    }

    // Gamma gaps: Gamma(2, 0.9) (anchored to #7113) and Gamma(4, 0.45)
    for (auto [name, shape, scale] : std::vector<std::tuple<std::string, double, double>>{
             {"gamma_2_0p9", 2.0, 0.9},
             {"gamma_4_0p45", 4.0, 0.45},
         }) {
        Counts c;
        double lm[5];
        for (uint64_t k = 0; k < N_MC; ++k) {
            lm[0] = 0.0;
            for (int i = 1; i < 5; ++i) lm[i] = lm[i - 1] + rng.gamma(shape, scale);
            record_5(c, lm, false, false);
        }
        print_row(name, c);
    }

    // Froggatt-Nielsen U(1) texture: eps = 0.225, charges q = (5, 4, 2, 1, 0)
    {
        const double log_eps = std::log(0.225);
        const int q[5] = {5, 4, 2, 1, 0};
        Counts c_cg, c_ln;
        double lm[5];
        for (uint64_t k = 0; k < N_MC; ++k) {
            for (int i = 0; i < 5; ++i) {
                const double re = rng.normal(), im = rng.normal();
                const double amp = std::sqrt(0.5 * (re * re + im * im));
                lm[i] = q[i] * log_eps + std::log(std::max(amp, 1e-12));
            }
            std::sort(lm, lm + 5);
            record_5(c_cg, lm, false, false);

            for (int i = 0; i < 5; ++i) lm[i] = q[i] * log_eps + 0.5 * rng.normal();
            std::sort(lm, lm + 5);
            record_5(c_ln, lm, false, false);
        }
        print_row("froggatt_nielsen_cgauss", c_cg);
        print_row("froggatt_nielsen_lognorm", c_ln);
    }

    // Uniform in sqrt(m) (natural Koide additive-charge prior!) and Uniform in m
    {
        Counts c_sq, c_lin;
        double lm[5];
        for (uint64_t k = 0; k < N_MC; ++k) {
            for (int i = 0; i < 5; ++i) {
                double u = rng.uniform();
                if (u < 1e-15) u = 1e-15;
                lm[i] = 2.0 * std::log(u);
            }
            std::sort(lm, lm + 5);
            record_5(c_sq, lm, false, false);

            for (int i = 0; i < 5; ++i) {
                double u = rng.uniform();
                if (u < 1e-15) u = 1e-15;
                lm[i] = std::log(u);
            }
            std::sort(lm, lm + 5);
            record_5(c_lin, lm, false, false);
        }
        print_row("uniform_sqrt_m", c_sq);
        print_row("uniform_m", c_lin);
    }

    // Six-flavor L=ln(1e6) with EXACT asymmetric split-normal m_t(m_t) = 162.5 +2.1/-1.5 GeV
    {
        const double st_hi = std::asinh(2100.0 / 162500.0);
        const double st_lo = std::asinh(1500.0 / 162500.0);
        Counts c;
        double lm_true[6], m[6], sq[6];
        for (uint64_t k = 0; k < N_MC; ++k) {
            for (int i = 0; i < 6; ++i) lm_true[i] = L6 * rng.uniform();
            std::sort(lm_true, lm_true + 6);
            for (int i = 0; i < 5; ++i) {
                const double lm = lm_true[i] + s25[i] * rng.normal();
                m[i] = std::exp(lm); sq[i] = std::exp(0.5 * lm);
            }
            const double zt = rng.normal();
            const double lmt = lm_true[5] + (zt >= 0.0 ? st_hi : st_lo) * zt;
            m[5] = std::exp(lmt); sq[5] = std::exp(0.5 * lmt);
            auto sc = scan_all<6>(m, sq);
            c.n++;
            if (sc.min_pos_26 <= d25) c.p26_25++;
            if (sc.min_pos_16 <= d25) c.p16_25++;
            if (sc.min_signed_26 <= d25) c.s26_25++;
            if (sc.min_signed_06 <= d25) c.s06_25++;
            if (sc.min_pos_26 <= d26) c.p26_26++;
            if (sc.min_pos_16 <= d26) c.p16_26++;
            if (sc.min_signed_26 <= d26) c.s26_26++;
            if (sc.min_signed_06 <= d26) c.s06_26++;
            if (sc.min_pos_26 <= d_mb) c.p26_mb++;
            if (sc.min_pos_26 <= d_mz_ahs) c.p26_mz++;
        }
        print_row("six_flavor_L6_asym_t", c);
    }

    // Complex 3x3 Ginibre Yukawa singular values (two independent sectors -> 6 masses, negative control!)
    {
        Counts c;
        double lm[6], m[6], sq[6];
        std::complex<double> A[3][3];
        for (uint64_t k = 0; k < N_MC; ++k) {
            for (int sec = 0; sec < 2; ++sec) {
                for (int i = 0; i < 3; ++i)
                    for (int j = 0; j < 3; ++j)
                        A[i][j] = {rng.normal(), rng.normal()};
                auto ev = herm3_eigvals(A);
                for (int i = 0; i < 3; ++i) lm[3 * sec + i] = std::log(std::max(ev[i], 1e-12));
            }
            std::sort(lm, lm + 6);
            for (int i = 0; i < 6; ++i) { m[i] = std::exp(lm[i]); sq[i] = std::exp(0.5 * lm[i]); }
            auto sc = scan_all<6>(m, sq);
            c.n++;
            if (sc.min_pos_26 <= d25) c.p26_25++;
            if (sc.min_pos_16 <= d25) c.p16_25++;
            if (sc.min_signed_26 <= d25) c.s26_25++;
            if (sc.min_signed_06 <= d25) c.s06_25++;
            if (sc.min_pos_26 <= d26) c.p26_26++;
            if (sc.min_pos_16 <= d26) c.p16_26++;
            if (sc.min_signed_26 <= d26) c.s26_26++;
            if (sc.min_signed_06 <= d26) c.s06_26++;
            if (sc.min_pos_26 <= d_mb) c.p26_mb++;
            if (sc.min_pos_26 <= d_mz_ahs) c.p26_mz++;
        }
        print_row("ginibre_3x3_6f", c);
    }

    (void)d_mz;

    // 6. Direct Monte Carlo of primitive integer lattice saturation ("at least one equation matches")
    //    Verifies BOTH all-positive union AND all-signs (including negative-coefficient rearrangements)
    //    for K = 1..8 on n = 5, L = ln(10^4), PDG 2025 relative errors (separate RNG stream!).
    {
        struct LatForm { int a, b, c, K; bool sym; };
        auto gcd_int = [](int x, int y) {
            while (y != 0) { int t = x % y; x = y; y = t; }
            return x;
        };
        std::vector<LatForm> forms;
        for (int K = 1; K <= 8; ++K) {
            for (int c = 1; c <= K; ++c) {
                for (int a = 1; a <= K; ++a) {
                    for (int b = 1; b <= a; ++b) {
                        if (std::max({a, b, c}) != K) continue;
                        if (gcd_int(gcd_int(a, b), c) != 1) continue;
                        forms.push_back({a, b, c, K, a == b});
                    }
                }
            }
        }
        const double lo25 = 1.0 - d25, hi25 = 1.0 + d25;
        const double lo26 = 1.0 - d26, hi26 = 1.0 + d26;
        const uint64_t N_LAT = 200000ULL;
        Rng rng_lat(23542027ULL);
        uint64_t pos25[9]{}, all25[9]{}, pos26[9]{}, all26[9]{};
        // Precompute the 10 unordered triples (i < j < k) of 5 quarks.
        int triples[10][3];
        int nt = 0;
        for (int i = 0; i < 5; ++i)
            for (int j = i + 1; j < 5; ++j)
                for (int k = j + 1; k < 5; ++k) {
                    triples[nt][0] = i; triples[nt][1] = j; triples[nt][2] = k;
                    ++nt;
                }
        auto check_eq = [](double lhs, double rhs, double lo, double hi) {
            const double l2 = lhs * lhs;
            const double r2 = rhs * rhs;
            return (l2 >= lo * r2) && (l2 <= hi * r2);
        };
        double lm[5], sq[5];
        for (uint64_t draw = 0; draw < N_LAT; ++draw) {
            for (int i = 0; i < 5; ++i) lm[i] = L4 * rng_lat.uniform();
            std::sort(lm, lm + 5);
            for (int i = 0; i < 5; ++i) sq[i] = std::exp(0.5 * (lm[i] + s25[i] * rng_lat.normal()));
            int min_pos25 = 9, min_all25 = 9, min_pos26 = 9, min_all26 = 9;
            for (const auto& f : forms) {
                const int Kf = f.K;
                if (Kf >= min_pos25 && Kf >= min_all25 && Kf >= min_pos26 && Kf >= min_all26) break;
                const double a = f.a, b = f.b, c = f.c;
                for (int tr = 0; tr < 10; ++tr) {
                    const double t0 = sq[triples[tr][0]];
                    const double t1 = sq[triples[tr][1]];
                    const double t2 = sq[triples[tr][2]];
                    // Test all 3 choices of RHS quark z in {0, 1, 2} and ordered inputs (x, y) (or x<y if sym).
                    const double tx[6] = {t0, t1, t0, t2, t1, t2};
                    const double ty[6] = {t1, t0, t2, t0, t2, t1};
                    const double tz[6] = {t2, t2, t1, t1, t0, t0};
                    const int step = f.sym ? 2 : 1;
                    for (int p = 0; p < 6; p += step) {
                        const double x = tx[p], y = ty[p], z = tz[p];
                        const double ax = a * x, by = b * y, cz = c * z;
                        const double lin = ax + by;
                        // All-positive equation: a*x + b*y = c*z
                        if (Kf < min_pos25 && check_eq(lin, cz, lo25, hi25)) { min_pos25 = Kf; if (Kf < min_all25) min_all25 = Kf; }
                        if (Kf < min_pos26 && check_eq(lin, cz, lo26, hi26)) { min_pos26 = Kf; if (Kf < min_all26) min_all26 = Kf; }
                        // Negative-coefficient rearrangements: c*z - b*y = a*x and c*z - a*x = b*y
                        if (Kf < min_all25) {
                            if ((cz > by && check_eq(cz - by, ax, lo25, hi25)) ||
                                (cz > ax && check_eq(cz - ax, by, lo25, hi25))) {
                                min_all25 = Kf;
                            }
                        }
                        if (Kf < min_all26) {
                            if ((cz > by && check_eq(cz - by, ax, lo26, hi26)) ||
                                (cz > ax && check_eq(cz - ax, by, lo26, hi26))) {
                                min_all26 = Kf;
                            }
                        }
                    }
                }
            }
            for (int K = min_pos25; K <= 8; ++K) pos25[K]++;
            for (int K = min_all25; K <= 8; ++K) all25[K]++;
            for (int K = min_pos26; K <= 8; ++K) pos26[K]++;
            for (int K = min_all26; K <= 8; ++K) all26[K]++;
        }
        for (int K = 1; K <= 8; ++K) {
            const double invN = 1.0 / static_cast<double>(N_LAT);
            std::cout << "LAT K=" << K << " n=" << N_LAT
                      << " pos25=" << pos25[K] * invN
                      << " all25=" << all25[K] * invN
                      << " pos26=" << pos26[K] * invN
                      << " all26=" << all26[K] * invN << "\n";
        }
    }
    return 0;
}
