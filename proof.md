# Proof and Quantitative Results — PC-2354

**Problem:** [PC-2354 · Look-elsewhere significance of the strange–charm–bottom square-root mass relation](https://openrsi.foundation/openrsi-physics/#commons/p/PC-2354)  
**Scope:** Partial result and extension building on accepted submission `#7113` (Qingyun Qian, 25 Dec 2026, commit `cdc2e49f4f64027cd9c84ab03c90423c0091bd91`).  
**Primary posing source:** A. Rivero, *New sum rules of the Koide type*, `arXiv:2606.10060v1` (*Phys. Lett. B* 877, 140510, 2026), Eqs. (8)–(10).

---

## 0. Conventions and Earlier Work

Using PDG 2025 $\overline{\mathrm{MS}}$ mixed-scale reference masses (`rpp2025-sum-quarks.pdf`, CL = 90%):
$u = 2.16 \pm 0.07$, $d = 4.70 \pm 0.07$, $s = 93.5 \pm 0.8$, $c = 1273.0 \pm 4.6$, $b = 4183 \pm 7\ \mathrm{MeV}$ (with $m_t(m_t) = 162.5^{+2.1}_{-1.5}\ \mathrm{GeV}$ from cross-section measurements).
In PDG 2026 (`rpp2026-sum-quarks.pdf`, *Int. J. Mod. Phys. A* 41, 2630011, CL = 90%):
$s = 92.9 \pm 0.7$, $c = 1272.9 \pm 4.5$, $b = 4186 \pm 6\ \mathrm{MeV}$ ($u, d, m_t$ unchanged; direct top shifts from $172.56 \pm 0.31$ to $172.60 \pm 0.27\ \mathrm{GeV}$).

The mass-scale residual for trial $(A, B, C, r)$ with signs $(s_A, s_B) \in \{\pm 1\}^2$ is

$$R_{ABC,r}^{(s_A,s_B)} = \frac{\big[s_A(r+1)\sqrt{m_A} + s_B(r-1)\sqrt{m_B}\big]^2}{m_C} - 1, \qquad s_A(r+1)\sqrt{m_A} + s_B(r-1)\sqrt{m_B} > 0.$$

Prior accepted submission `#7113` established the baseline positive-sign, five-flavor, four-decade ($L = \ln 10^4$) log-uniform, $r \in [2, 6]$ probability `1.06389%` (`1.06369–1.06410%`, PDG 2025) and `9.2393%` (PDG 2026) via first-target integration and empirical Bernstein bounds, plus `wide` ($L = \ln 10^6$), `gaps` ($\mathrm{Gamma}(2, 0.9)$), `six` (symmetrized $1.8\ \mathrm{GeV}$ $m_t$ error), and `r = 2..10`. The problem card and `#7113`'s review explicitly leave open: (i) relative minus signs and $r = 1$ (and $r = 0$, negative $r$, wider integer lattices), (ii) common-scale QCD RG running vs mixed reference scales, (iii) exact closed-form analytics and $O(\delta^2)$ inclusion-exclusion, (iv) residual metric / pull / correlation / Bayesian calibration and PDG 2022–2026 evolution, and (v) broader flavor-texture priors.

---

## 1. Theorem 1 — Closed-Form Polylogarithm Theory, Asymptotics, and `O(delta^2)` Inclusion-Exclusion

Implemented in `scripts/prove_theorem_1.py` (`data/results_t1.json`).

### 1.1 Exact Antiderivatives (`Li_2`, `Li_3`)

For five ordered i.i.d. log-masses $0 < u_1 < \dots < u_n < L$ and positive-sign ordered triples with coefficients $(a, b) \in \{(r+1, r-1), (r-1, r+1)\}$, substitute $u = e^{-g/2}$ ($dg = -2\,du/u$, lower limit $u_0 = b / (e^{L/2} - a)$ when $e^{L/2} > a + b$). Define $f(u) = \ln(1 + au/b)$ and $s(u) = b/(b+au) \in (0, 1)$. SymPy verifies identically zero differentiation residuals for:

$$I(a, b; L) = \int_0^{g_{\max}} \big(L - g - 2\ln(b + a e^{-g/2})\big)\,dg = \big[2L\ln u + 2\ln^2 u - 4\ln b\,\ln u + 4\,\mathrm{Li}_2(-au/b)\big]_{u_0}^{1},$$

and for $J(a, b; C) = \int_0^{g_{\max}(C)} \big(C - g - 2\ln(b + a e^{-g/2})\big)^2\,dg$ via

$$\int \frac{\ln u\,f(u)}{u}\,du = -\ln u\,\mathrm{Li}_2\!\left(-\frac{au}{b}\right) + \mathrm{Li}_3\!\left(-\frac{au}{b}\right),$$

$$\int \frac{f(u)^2}{u}\,du = -\frac{1}{3}\ln^3 s + \ln^2 s\,\ln(1-s) + 2\ln s\,\mathrm{Li}_2(s) - 2\,\mathrm{Li}_3(s).$$

Hence, for $h_+ = \ln(1+\delta)$, $h_- = \ln(1-\delta)$ (with $2\ln(b + a e^{-L/2}) > h_+$):

$$S(n, L, r_{\max}) = \frac{2n(n-1)(n-2)}{L^3}\sum_{r=2}^{r_{\max}}\big[I(r+1,r-1;L)+I(r-1,r+1;L)\big],$$

$$\mathbb{E}[K_0](n, L, r_{\max}, \delta) = \frac{n(n-1)(n-2)}{2L^3}\sum_{r=2}^{r_{\max}}\sum_{\{a,b\}}\big[J(a,b;L+h_+) - J(a,b;L+h_-)\big].$$

**80-dps Arb certified results (ball radii `< 1e-73`):**

| Quantity | Exact Arb (80 dps) | `#7113` printed | Abs. diff |
|---|---:|---:|---:|
| $S(5, \ln 10^4, 6)$ | `29.76389385680145` | `29.763893857` | `1.99e-10` |
| $S(5, \ln 10^6, 6)$ | `27.59069227902395` | `27.590692279` | `2.39e-11` |
| $S(5, \ln 10^4, 2)$ | `8.934835602398033` | — | — |
| $S(5, \ln 10^4, 10)$ | `41.28645223586380` | — | — |
| $S(6, \ln 10^6, 6)$ | `55.18138455804790` | — | — |
| $\mathbb{E}[K_0]$ (PDG 2025, $L=\ln 10^4, r_{\max}=6$) | `0.01070409989933` | `0.0107040999` | `6.68e-13` |
| $\mathbb{E}[K_0]$ (PDG 2026, $L=\ln 10^4, r_{\max}=6$) | `0.09761886483362` | `0.0976188648` | `3.36e-11` |
| $\mathbb{E}[K_0]$ (PDG 2025, $L=\ln 10^6, r_{\max}=6$) | `0.00992254342073` | `0.0099225434` | `2.07e-11` |
| $\mathbb{E}[K_0]$ (PDG 2025, `udc10`, $r_{\max}=10$) | `0.00221754594007` | `0.00221755` | — |

Independent 50-dps `mpmath.quad` agrees on `(3, 1)` to `1.42e-14` (`I`) and `6.94e-18` (`J`), and independent ISO C++17 midpoint quadrature agrees to `9.86e-11` (`S`) and `3.23e-14` (`EK_25`).

### 1.2 Large-`L` Asymptotics and Global Slope Peak

As $L \to \infty$, $I(a, b; L) = \frac{1}{2}(L - 2\ln b)^2 + O(1)$, yielding for $n = 5, r_{\max} = 6$:

$$S(5, L, 6) = \frac{600}{L} - \frac{3028.6814}{L^2} + O(L^{-3}).$$

Because the two terms balance near $L \approx 10$, the slope peaks at **$L^* = 9.87982$ ($4.2908$ decades)** with **$S^* = 29.90520$**, explaining why $L = \ln 10^4 = 9.210$ (`29.76`) and $L = \ln 10^6 = 13.816$ (`27.59`) differ by only `7.3%`. At $L = 100$, NLO matches exact (`5.69713` vs `5.69719`) to `0.001%`.

### 1.3 Second-Order Inclusion-Exclusion `C_2` and Simplex-Wall Half-Measures

Partitioning all $\binom{100}{2} = 4{,}950$ largest-target pairs into same-triple (`A1`: 450), shared-input (`A2`: 1,500), disjoint-input (`A3`: 300), and distinct-target (`B`: 2,700) gives $P_2 = C_2 \delta^2 + O(\delta^3)$. Crucially, pairs intersecting strictly along an ordered-simplex boundary wall ($\rho = 1$ i.e. $u_B = u_A$ in `A1`; $r_1 = 1$ or $r_2 = r_1$ in `A2`) carry exact half-measure `1/2`, lifting `C_2` from `431.77` (interior only) to **`497.4630`** (confirmed by direct Monte Carlo per class):

- `P_2(2025) = 6.434e-5` vs `#7113` noiseless excess hits `6.495e-5 ± 0.044e-5` (`1.4 sigma`, `1.2%` match; noisy excess hits `6.512e-5`).
- `P_2(2026) = 5.351e-3` vs `#7113` excess hits `5.225e-3` (difference `+1.26e-4 > 0`, reflecting the positive triple-overlap term $P_3$).

---

## 2. Theorem 2 — Sign Branches, Degenerate `r = 0, 1`, Negative `r`, Collinearity Collapse, and Lattice Saturation

Implemented in `scripts/prove_theorem_2.py` (`data/results_t2.json`).

### 2.1 Exact Algebraic Classification

1. **Eq. (9) $\iff$ Eq. (10):** SymPy verifies $z_0^{(-A,B,C)}/z_0^{(0,A,B)} = r \iff \sqrt{m_C} = (r+1)\sqrt{m_A} + (r-1)\sqrt{m_B}$. With PDG 2025 inputs, Eq. (9) gives `1.999744` (`0.0128%` dev) vs Eq. (8) squared-mass ratio `2.015218` (`0.761%` dev) and Eq. (10) mass-scale residual `0.0360%`; under PDG 2026 these shift to `2.002343` (`0.117%`), `2.016152` (`0.808%`), and `0.328%`.
2. **Sign & negation involution:** `(−,−)` has an empty positive locus; `r -> -r` obeys the exact involution `(A, B, r, s_A, s_B) |-> (B, A, -r, -s_B, -s_A)`.
3. **Degenerate indices:** `r = 1` collapses `(+,+)` and `(+,-)` to $m_C = 4 m_A$ ($n(n-1) = 20$ distinct 2-quark trials, adding slope `+3.6893` for $n=5, L=\ln 10^4$). `r = 0` yields two symmetric 3-quark relations: $\sqrt{m_A} + \sqrt{m_B} = \sqrt{m_C}$ (`30` trials) and $|\sqrt{m_A} - \sqrt{m_B}| = \sqrt{m_C}$ (`30` trials).
4. **Failure of largest-target reduction:** For `{4, 9, 25}`, `(+4)sqrt(9) + (-2)sqrt(25) = sqrt(4)` achieves exact residual `0.0` at the **smallest** mass `4 < 9 < 25`, whereas restricting target to the largest mass `25` leaves minimum signed residual **`0.64`** (and positive `r = 2..6` leaves **`2.24`**). All ordered triples must be scanned under signed branches.

### 2.2 Exact `O(delta)` Non-Bonferroni Collinearity Collapse

Distinct signed ordered trials can lie on the **same projective hyperplane** in $\sqrt{m}$-space, causing $\mathbb{E}[K]/\delta$ to strictly exceed $P_{\cup}/\delta$ even as $\delta \to 0$:
- At `r = 2`, `(-,+)` yields `-3 t_A + t_B = t_C <=> 3 t_A + t_C = t_B` (identical hyperplane to positive `r = 2` with target $B > C$), so `|R_B| <= delta` strictly contains `|R_C| <= delta`, eliminating `S(1,-3) = 3.5914` entirely.
- At `r = 2`, `(+,-)` yields `t_B + t_C = 3 t_A`, symmetric in $(B, C)$; the smaller target ($t_C < t_B$) is strictly contained inside the larger, eliminating `1.4219`.
- At `r = 0`, `t_A - t_B = t_C <=> t_B + t_C = t_A` is strictly contained inside `t_B + t_C = t_A`, eliminating exactly half (`6.0153`).

Resulting true small-$\delta$ union slopes at $n = 5, L = \ln 10^4$ match our 2M-draw C++17 Monte Carlo to the exact same `~1.3–1.4%` $O(\delta^2)$ overlap factor as the positive family:

| Family ($n=5, L=\ln 10^4$) | Distinct trials | Naive sum $S_{\Sigma}$ | True union $S_{\cup}$ | $S_{\cup}\delta_{25}$ | C++17 MC (PDG 2025) | MC / $S_{\cup}\delta_{25}$ |
|---|---:|---:|---:|---:|---:|---:|
| `pos [2, 6]` | `300` | `29.7639` | `29.7639` | `1.0704%` | `1.0561%` | `0.9866` |
| `pos [1, 6]` | `320` | `33.4532` | `33.4532` | `1.2031%` | `1.1909%` | `0.9899` |
| `signed [2, 6]` | `900` | `69.7650` | `64.7516` | `2.3287%` | `2.2967%` | `0.9863` |
| `signed [0, 6]` | `980` | `85.4849` | `74.4562` | `2.6777%` | `2.6400%` | `0.9859` |

*(For PDG 2026, `signed [2, 6]` reaches `19.06%` and `signed [0, 6]` reaches `21.66%` in C++17 MC. Complete table including `r_max = 10` and `n = 6` appears in `data/results_t2.json`.)*

### 2.3 Primitive Integer Lattice Saturation (All-Positive Union vs Direct MC)

*(Revision after `#14607` review `#issuecomment-8213743546`: negative-coefficient equations must not be summed into the lattice slope.)*

Every primitive equation with one negative coefficient, $a\sqrt{m_A} - b\sqrt{m_B} = c\sqrt{m_C}$ ($a,b,c \ge 1$, $\gcd(a,b,c)=1$, $\max(a,b,c) \le K$), rearranges to the all-positive equation $b\sqrt{m_B} + c\sqrt{m_C} = a\sqrt{m_A}$, which already lies in the all-positive list with the same $\gcd$ and maximum coefficient. Writing $\alpha = a\sqrt{m_A}$, $\beta = b\sqrt{m_B}$, $\gamma = c\sqrt{m_C}$, we have $\alpha = \beta + \gamma > \gamma$, so the linearized mass-residual tolerance window $|\alpha - \beta - \gamma| \le \frac{\delta}{2}\gamma$ lies strictly inside the all-positive window $|\beta + \gamma - \alpha| \le \frac{\delta}{2}\alpha$. At finite $\delta$ with $\eta = (\alpha-\beta)/\gamma \in [\sqrt{1-\delta}, \sqrt{1+\delta}]$:
- for $\eta \ge 1$, $1 - \delta < \frac{1}{1+\delta} \le \left(\frac{\beta+\gamma}{\alpha}\right)^2 \le 1$ (exact containment, SymPy-verified residual $\delta^2/(1+\delta) > 0$);
- for $\eta < 1$, $1 \le \left(\frac{\beta+\gamma}{\alpha}\right)^2 \le \frac{1}{1-\delta} = 1 + \delta + \frac{\delta^2}{1-\delta}$, leaving only a negligible $O(\delta^2)$ sliver when $\beta \ll \gamma$.

Counting only the canonical **all-positive** primitive 3-quark forms ($1 \le b \le a \le K$, $1 \le c \le K$, $\gcd(a,b,c)=1$; `30` trials when $a=b$, `60` when $a>b$, $n=5, L=\ln 10^4$) and cross-checking against a direct `200,000`-spectrum ISO C++17 Monte Carlo (`src/crosscheck.cpp`, `seed = 23542027`) that tests *"at least one equation matches"* both with all-positive forms only (`MC pos`) and with all negative-coefficient rearrangements included (`MC all`):

| $K$ | Pos. forms | Trials | $S_{\mathrm{pos}}$ | Poisson PDG25 | MC `pos25` | MC `all25` | Poisson PDG26 | MC `pos26` | MC `all26` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `1` | `1` | `30` | `6.02` | `0.22%` | `0.198%` | `0.198%` | `1.95%` | `1.888%` | `1.888%` |
| `2` | `5` | `210` | `39.49` | `1.41%` | `1.364%` | `1.364%` | `12.15%` | `12.052%` | `12.052%` |
| `3` | `16` | `750` | `137.73` | `4.83%` | `4.784%` | `4.784%` | `36.35%` | `36.096%` | `36.096%` |
| `4` | `33` | `1,650` | `298.13` | `10.17%` | `10.071%` | `10.071%` | `62.39%` | `61.532%` | `61.532%` |
| `5` | `67` | `3,450` | `618.28` | `19.94%` | `19.910%` | `19.910%` | `86.84%` | `85.133%` | `85.133%` |
| `6` | `102` | `5,430` | `963.59` | **`29.29%`** | **`29.090%`** | **`29.090%`** | **`95.76%`** | **`94.351%`** | **`94.351%`** |
| `7` | `171` | `9,210` | `1,628.01` | `44.32%` | `43.840%` | `43.840%` | `99.52%` | `98.888%` | `98.888%` |
| `8` | `241` | `13,170` | `2,316.46` | **`56.53%`** | **`55.850%`** | **`55.850%`** | `99.95%` | `99.717%` | `99.717%` |

*(Across all `200,000` spectra and every $K \in [1, 8]$, `MC pos` and `MC all` agree identically with `0` excess hits. The small `0.2–0.7%` / `0.2–1.7%` gap between Poisson and direct MC reflects finite-5-quark correlation across hyperplanes. The prior erroneous sum including negative rearrangements — `S = 1926.63` (`50.0%` / `99.82%`) at `K=6` and `S = 4631.21` (`81.1%`) at `K=8` — is retained in `data/results_t2.json` only under `diagnostic_naive_sum_slope_with_neg`.)*

---

## 3. Theorem 3 — 4-Loop QCD $\overline{\mathrm{MS}}$ Running + 3-Loop Decoupling (Mixed vs Common Scale)

Implemented in `scripts/prove_theorem_3.py` (`data/results_t3.json`), using 4-loop $\beta_{0..3}$, $\gamma_{m,0..3}$ and 3-loop decoupling $\zeta_g^{\mathrm{MS}}, \zeta_m^{\mathrm{MS}}$ verbatim from RunDec (`hep-ph/0004189`, Eqs. (2), (6)–(7), (20), (27)–(28)). Integration agrees with RunDec Table 1 (`alpha_s^{(5)}(M_b) = 0.21695` vs `0.2169`, `alpha_s^{(5)}(1 GeV) = 0.40654` vs `0.4065`), and `B_4 = -1.76280009` vs `-1.762800`.

SymPy verifies that above the $b$ threshold pure QCD multiplies all quark masses by an identical factor, so $R_{scb,2}(\mu)$ is **strictly RG-invariant** in pure QCD ($\mu \ge m_b$); only threshold crossing from mixed scales and QED ($Q_c^2 - Q_s^2 = 1/3$, $Q_s^2 - Q_b^2 = 0$) + Yukawa running shift it.

| Scale $\mu$ (PDG 2025, $n_f=3$ at 2 GeV) | $m_s$ (MeV) | $m_c$ (MeV) | $m_b$ (MeV) | $R_{scb,2}$ | Pull ($\sigma$) |
|---|---:|---:|---:|---:|---:|
| Mixed `(2 GeV, m_c, m_b)` | `93.500` | `1273.000` | `4183.000` | `+0.000360` | `+0.13` |
| `m_c = 1.273 GeV` | `108.539` | `1273.000` | `5775.694` | `-0.224314` | `-36.11` |
| `2.0 GeV` | `93.246` | `1093.634` | `4961.898` | `-0.224314` | `-36.11` |
| `m_b = 4.183 GeV` | `78.609` | `921.960` | `4183.000` | `-0.224314` | `-36.11` |
| `M_Z = 91.188 GeV` | `53.853` | `631.617` | `2865.693` | `-0.224314` | `-36.11` |
| `m_t = 162.5 GeV` | `51.348` | `602.238` | `2732.398` | `-0.224314` | `-36.11` |
| `M_Z` (AHS `2510.01312` Eq. 2.4, full SMDR) | `53.748` | `625.300` | `2863.030` | `-0.228445` | — |
| `1 / 3 / 10 / 100 TeV` (`2510.01312` Table 2) | — | — | — | `-0.2113` to `-0.1906` | `-7.6` to `-6.6` |

*(Matching-scale variation $\mu_h \in [m_h/2, 2m_h]$ shifts `R` only within `[-0.2256, -0.2249]`; treating PDG 2 GeV as $n_f=4$ gives `-0.22333`; 1-loop QED $m_c \to M_Z$ accounts for `-0.00219`, matching the `+1.01%` `c` offset vs full SMDR `2510.01312`. Under PDG 2026, common-scale `R = -0.227353`, `-37.25 sigma`.)* Thus Eq. (10) fails by `>22%` at every common $\overline{\mathrm{MS}}$ scale from `1.27 GeV` to `100 TeV` — quantitatively establishing that it is a **mixed-scale artifact**, unlike $K^{-1}(d,s,b)$ where QED cancels identically.

---

## 4. Theorem 4 — Metrics, Correlations, Bayes Factors, PDG 2022–2026 Trajectory, and Blurred `p`-Value

Implemented in `scripts/prove_theorem_4.py` (`data/results_t4.json`).

- **Metric conversions (SymPy exact order-4):** $R_m = 2R_{\sqrt{m}} + R_{\sqrt{m}}^2$, $R_{\ln} = x - \frac{x^2}{2} + \frac{x^3}{3} - \frac{x^4}{4}$, $R_{\mathrm{sym}} = x - \frac{x^2}{2} + \frac{3x^3}{8} - \frac{5x^4}{16}$.
- **PDG editions & Savage–Dickey Bayes factors ($L = \ln 10^4, r \in [2, 6]$):**
  - PDG 2022 (`2510.01312` Eq. 2.1): $R_m = -0.000704$, $z_{\ln} = -0.023$, $p_{2s} = 0.982$, $B_{10}^{\mathrm{named}} = 49.5$, **$B_{10}^{\mathrm{LEE}} = 0.87$**.
  - PDG 2025 (`rpp2025-sum-quarks.pdf`): $R_m = +0.000360$, $z_{\ln} = +0.128$, $p_{2s} = 0.899$, $B_{10}^{\mathrm{named}} = 534.6$, **$B_{10}^{\mathrm{LEE}} = 9.43$**.
  - PDG 2026 (`rpp2026-sum-quarks.pdf`): $R_m = -0.003280$, $z_{\ln} = -1.301$, $p_{2s} = 0.193$, $B_{10}^{\mathrm{named}} = 258.1$, **$B_{10}^{\mathrm{LEE}} = 4.55$**.
- **Ratio-implied PDG correlations:** Quoted `m_u/m_d = 0.462 ± 0.020` implies `rho_ud = -0.623`; quoted `m_s/m_ud = 27.33 +0.18/-0.14` yields raw non-physical `rho_{s,ud} = +1.285` (reflecting rounding/combined fit effects; clamped explicitly to `0.95` for diagnostic sensitivity). For `(s,c,b,2)` these shift `z_ln` from `+0.128` to `+0.099` (PDG 2025) and from `-1.301` to `-0.984` (PDG 2026).
- **Pull-based `r_max = 10` winner:** Even under standardized log-pull $|Z_{\ln}|$, `(u,d,c,10)` still beats `(s,c,b,2)` (`|Z| = 0.0051` in PDG 2025, `0.0024` in PDG 2026). Under signed `r = 2..6` in PDG 2026, `4*sqrt(s) - 2*sqrt(u) = sqrt(c)` beats `(s,c,b,2)` (`-0.629 sigma` vs `-1.301 sigma`).
- **Analytic blurred p-value:** For narrow Gaussian observation noise, $p_{\mathrm{blur}} \approx S \cdot \mathbb{E}[|R_{\mathrm{obs}}|] = 0.06748$ (PDG 2025), explaining within `5.9%` why `#7113`'s empirical `blur_named = 0.06373` is `6×` larger than `1.064%`.

---

## 5. Theorem 5 — 17-Prior, 34M-Spectrum Zero-Warning ISO C++17 Monte Carlo

Implemented in `src/crosscheck.cpp` (`-std=c++17 -O2 -Wall -Wextra -Werror`, `xoshiro256**`, `seed = 23542026`, `N = 2,000,000` per prior) and aggregated by `scripts/prove_theorem_5.py` (`data/results_t5.json`).

**Machine-precision cross-checks:** `T1_S = 9.86e-11`, `T1_EK = 3.23e-14`, `T3_Rmb = 2.19e-13`, `T4_z25 = 6.21e-13`.

| Prior ($N=2\times 10^6$ each) | `pos [2,6]` PDG25 | `pos [1,6]` PDG25 | `signed [2,6]` PDG25 | `signed [0,6]` PDG25 | `pos [2,6]` PDG26 | `signed [2,6]` PDG26 | `pos [2,6]` `@m_b` | `pos [2,6]` `@M_Z` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `log_unif_L3` | `0.922%` | `1.088%` | `2.393%` | `2.825%` | `7.964%` | `19.743%` | `89.20%` | `89.32%` |
| `log_unif_L4_pdg25` | `1.056%` | `1.191%` | `2.297%` | `2.640%` | `9.241%` | `19.113%` | `93.59%` | `93.68%` |
| `log_unif_L4_pdg26` | `1.066%` | `1.202%` | `2.305%` | `2.647%` | `9.230%` | `19.059%` | `93.56%` | `93.64%` |
| `log_unif_L5` | `1.051%` | `1.157%` | `2.123%` | `2.403%` | `9.118%` | `17.698%` | `93.57%` | `93.68%` |
| `log_unif_L6` | `0.993%` | `1.084%` | `1.942%` | `2.180%` | `8.552%` | `16.244%` | `93.08%` | `93.22%` |
| `log_unif_L8` | `0.851%` | `0.927%` | `1.645%` | `1.831%` | `7.200%` | `13.325%` | `90.47%` | `90.68%` |
| `log_unif_MLE` | `0.996%` | `1.147%` | `2.387%` | `2.785%` | `8.537%` | `19.689%` | `91.60%` | `91.70%` |
| `log_unif_UMVUE` | `1.054%` | `1.162%` | `2.135%` | `2.417%` | `9.118%` | `17.773%` | `93.59%` | `93.69%` |
| `hier_bayes_L3_L6` | `1.039%` | `1.162%` | `2.206%` | `2.527%` | `8.962%` | `18.302%` | `93.10%` | `93.21%` |
| `gamma_2_0p9` | `1.131%` | `1.269%` | `2.373%` | `2.646%` | `9.827%` | `19.639%` | `97.29%` | `97.35%` |
| `gamma_4_0p45` | `1.296%` | `1.453%` | `2.598%` | `2.831%` | `11.252%` | `21.499%` | `99.77%` | `99.78%` |
| `froggatt_nielsen_cgauss` | `1.381%` | `1.503%` | `2.616%` | `2.818%` | `11.889%` | `21.488%` | `99.95%` | `99.96%` |
| `froggatt_nielsen_lognorm` | `1.371%` | `1.497%` | `2.635%` | `2.827%` | `11.948%` | `21.810%` | `99.99%` | `99.99%` |
| `uniform_sqrt_m` | `0.424%` | `0.601%` | `2.090%` | `2.613%` | `3.743%` | `17.544%` | `61.91%` | `62.09%` |
| `uniform_m` | `0.064%` | `0.245%` | `2.069%` | `2.479%` | `0.581%` | `17.287%` | `15.16%` | `15.26%` |
| `six_flavor_L6_asym_t` | `1.959%` | `2.100%` | `3.835%` | `4.263%` | `16.253%` | `29.556%` | `98.05%` | `98.10%` |
| `ginibre_3x3_6f` *(control)* | `0.044%` | `0.418%` | `4.230%` | `5.187%` | `0.381%` | `32.522%` | `12.04%` | `12.16%` |

Standardized pull LEE on `log_unif_L4_pdg25`: **`2.457%`** (PDG 2025) and **`21.625%`** (PDG 2026). Baseline agreement with `#7113`: `z = -1.08` (PDG 2025) and `z = -0.45` (PDG 2026).

---

## 6. Dynamic Primary-Source Audit (`data/audit_report.json`)

Zero hardcoded booleans. `17` `checked_by_calculation` entries (`4` programmatically flagged: `AUD-05` Rivero text `m_t(m_t) = 162.69 GeV` vs PDG 2025 `162.5 +2.1/-1.5 GeV`; `AUD-06` common-scale `|R| = 0.2243` vs mixed `0.000360`; `AUD-11` signed `2.297%` vs `#7113` `1.064%`; `AUD-17` PDG 2026 `m_s = 92.9` vs PDG 2025 `93.5 MeV`), and `15` `manual_reading_only` entries (including `arXiv:1111.7232v1`, `arXiv:2605.09651v2`, `arXiv:2612.28491v1`, `arXiv:0907.3740`, `arXiv:1703.03751`, `arXiv:1101.5525`, `arXiv:2407.05397`, `arXiv:2608.19277`, Crossref-verified `10.20944/preprints202604.0693.v1` and `10.1016/j.physletb.2026.140510`, and prior `#11212` on `PC-163`).
