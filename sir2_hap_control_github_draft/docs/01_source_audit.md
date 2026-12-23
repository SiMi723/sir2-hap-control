# Stage I — Source audit and mathematical model extraction

Date of audit: 2026-12-24
Scope: every file in `d:\simi`, plus the Zhou et al. 2023 code archive.

Labels used throughout, per the project's integrity rules:
**[PUB]** published result · **[REP]** reproduced here · **[DER]** mathematical
derivation · **[SIM]** simulation result from code in this repo ·
**[PROP]** proposed design · **[ASM]** assumption · **[Q]** unresolved question.

---

## 1. Inventory

| File | What it is | Status |
|---|---|---|
| `nihms-1617547.pdf` | Li et al. 2020, *Science* 369:325–329 — **author manuscript, main text only (12 pp.)** | Have main text; **supplement missing** |
| `zhou_science_2023.pdf` | Zhou et al. 2023, *Science* 380:376–381 — published article (7 pp.) | Have main text; **supplement missing** |
| `1-s2.0-S2405471224002060-main.pdf` | Liu et al. 2024, *Cell Systems* 15:738–752.e5 — full article **with STAR Methods** | Have main text + methods; **Table S1 missing** |
| `Biomolecular_stabilisation…pdf` | Cuba Samaniego, Delateur, Giordano & Franco, CDC 2019, pp. 958–964 | **Complete** |
| `science_aging_model-main.zip` | Zhou et al. authors' code | **Complete** (4 files) |
| `Project-Idea.pdf` | Your project brief | Complete |
| `Sir2_HAP_Biological_Reading_Progress.pdf` | Your reading notes, 29 Oct 2026 | Complete |
| `Sir2_HAP_Mathematical_Modelling_Plan.pdf` | Your plan, 16 Nov 2026 — **superseded** by the professor's clarification | Complete |

Code archive contents:

| File | Implements | Fully specified? |
|---|---|---|
| `toggle_switch_phase.m` | **Native** Sir2–HAP toggle, Fig. 1B | **Yes** — every parameter on lines 5–23 |
| `oscillator_dde_phase.m` | **Rewired** delayed oscillator, Fig. 1C | **Yes** — lines 3, 79–94 |
| `H-S_monte_carlo.ipynb` | 4-state (mRNA+protein) oscillator; Monte-Carlo parameter sweep for figs. S1–S3 | Yes (cell 8) |
| `README.md` | Maps files to figures; MATLAB R2021b, Python 3.7 | — |

---

## 2. Audit table

| Source | What it establishes | Equations / data we hold | What is missing |
|---|---|---|---|
| **Li 2020** (Paper 1) | Two aging modes; Sir2⊣HAP mutual inhibition + positive autoregulation of each; 7 fixed points for WT of which 3 stable; Fokker–Planck landscape; 2×SIR2 creates a 4th stable state (Mode 3); 2×SIR2 + O/E HAP enriches Mode 3 | Circuit topology (Fig. 3A); phase-plane **figures** with fixed-point markers and axis scales (Fig. 3B–D); qualitative description of all perturbations | **The two ODEs themselves.** Also all parameters, state-variable definitions/units, the stochastic model, the Fokker–Planck setup, and the numerical implementation of 2×SIR2 and O/E HAP. All in *Supplementary Text, Figs. S17–S21, Tables S1–S2*, which we do not hold. |
| **Zhou 2023** (Paper 2) | Rewiring the native toggle into a delayed negative-feedback oscillator; ~557 ± 151 min measured Sir2 period; 82 % lifespan increase in sustained-oscillation cells | **Complete native-toggle model and complete oscillator model, from the authors' code.** Fig. 1B/1C for visual comparison | Supplementary text (the paper's own statement of the model and its parameter table); figs. S1–S18 |
| **Liu 2024** (Paper 3) | A *longevity fixed point* at **intermediate Sir2, intermediate HAP**; it exists only in a narrow glucose window (≈0.1 %) or under 2× Sir2; at 2 % glucose that region is **unstable**; dynamic stabilisation by glucose oscillation | **Equations 1–7 verbatim** (Fig. 3B and STAR Methods); operational definition of the sweet spot (15–70 % of totals, both eigenvalues negative); 2×Sir2 implementation (k = 1.2, γ₂ = 0.6); damage threshold = 5; method (fsolve + Jacobian eigenvalues). **All parameter values now recovered** from the authors' archived code (see below) | Table S1 itself (not needed — values recovered); figs. S6–S13 |
| **Samaniego 2019** (Paper 4) | Two parallel sequestration modules stabilise a bistable system near its unstable equilibrium by *reshaping the equilibrium landscape to a single equilibrium* | **Everything**: reactions, mass-action ODEs (1)–(4), closed-loop ODEs (11)–(16), nondimensional form (17)–(22), Proposition 1, equilibrium conditions (26)–(29), threshold K_c, full 6×6 Jacobian (30), characteristic polynomial (31), Routh tables I/III, Table II | Nothing essential. Table II's symbol→value mapping is garbled by the PDF's layout and should be re-read from the rendered page before any *dimensional* simulation. |

### Classification of what we have

- **Directly reported by a paper:** Liu 2024 Eqs. 1–7 and sweet-spot definition; Samaniego 2019 in full; all qualitative Li 2020 claims.
- **Recovered from published code:** both Zhou 2023 models, complete with parameters.
- **Derived mathematically (here):** analytic Jacobian of the Zhou toggle; closed-form quintic nullclines; the escape directions at each unstable fixed point.
- **New modelling assumption:** none yet. No parameter has been invented and no equation reconstructed.
- **Unresolved:** the entire Li 2020 model; Liu 2024 numerics; target-state choice; controller architecture.

---

## 3. The three models, kept separate

Note the **axis conventions differ between papers** — Li 2020 and Zhou 2023 plot HAP on *x*; Liu 2024 plots Sir2 on *x*. Code in this repo always orders the state `(S, H)`.

### 3.1 Zhou et al. 2023 — native toggle [PUB, verbatim from code]

With `q₁ = 0.35`, `q₂ = 0.95`, `n₃ = 4`, `n₄ = 2`:

```
nS(H) = (q₁·H^n₄ + K_HonS^n₄) / (H^n₄ + K_HonS^n₄)        HAP represses Sir2 synthesis
nH(S) = (q₂·S^n₄ + K_SonH^n₄) / (S^n₄ + K_SonH^n₄)        Sir2 represses HAP synthesis

dS/dt = k_S · nS(H) · S^n₃/(S^n₃ + K_posS^n₃) · (Total − S) + k_S0 − d_S·S
dH/dt = k_H · nH(S) · H^n₃/(H^n₃ + K_posH^n₃)             + k_H0 − d_H·H
```

Parameters: `k_S = 42`, `d_S = 0.015`, `k_S0 = 0.7`, `K_HonS = 400`, `K_posS = 4180`,
`Total = 1200`, `k_H = 80`, `d_H = 0.08`, `k_H0 = 3`, `K_SonH = 328`, `K_posH = 450`.

Three structural facts worth holding onto:

1. **Only Sir2 has a finite pool.** `(Total − S)` caps Sir2 at 1200; HAP is capped only by the production/decay balance.
2. **The inhibition is strongly asymmetric.** HAP can push Sir2 production down to 35 % of maximum; Sir2 can push HAP production down only to 95 %. "Mutual inhibition" is nearly one-way in this parameterisation.
3. **Inhibition multiplies production.** Contrast Liu 2024 below.

Discrepancy: `n1 = 4` is declared on line 18 of the `.m` file and never used. Harmless, but it means the file's variable list is not a reliable parameter list.

### 3.2 Liu et al. 2024 [PUB structure + verbatim code values]

```
dS/dt = (β₁ + S^n₁/(K_S^n₁ + S^n₁))·(S_total(D) − S) − (d_S + γ₁·H)·S
dH/dt = (β₂ + H^n₂/(K_H^n₂ + H^n₂))·(H_total(D) − H) − (d_H + γ₂·S)·H

S_total(D) = a_St·K_St³/(K_St³ + D³) + k_St·D + b_St
H_total(D) = a_Ht·K_Ht³/(K_Ht³ + D³) + k_Ht·D + b_Ht
```

**Parameter values, recovered 2026-12-24** from the authors' archived model
code, `doi:10.5281/zenodo.11090009` → `H_S_glucose_switch_v2.py`, function
`gly_ode` (L50–57) and `piecewise_glucose` (L147–152). Verbatim:

```python
dSdt = 0.01*(St-S) + S**3/(0.52**3+S**3)*(St-S) - (0.1+H)*S
dHdt = 0.01*(Ht-H) + H**3/(0.62**3+H**3)*(Ht-H) - (0.3+gamma2*S)*H
St   = 0.03**3/(0.03**3+D**3)*0.0515 - 0.02036*D + 1.6207
Ht   = 0.04**3/(0.04**3+D**3)*0.126  - 0.06*D    + 1.999
```

so β₁ = β₂ = 0.01, K_S = 0.52, K_H = 0.62, n₁ = n₂ = 3, d_S = 0.1,
d_H = 0.3, γ₁ = γ₂ = 1 (WT). D is glucose in **percent**.
2× Sir2: κ = 1.2 on `S_total` *and* γ₂ → 0.6, exactly as the STAR Methods say.

Two things the code shows that the paper does not: both Hill coefficients are
**3** (the paper only calls them n₁, n₂), and the linear coefficients `k_St`,
`k_Ht` are **negative** (−0.02036, −0.06) although Eqs. 3–4 are written
"+ k·D". Fitted sign, not a typo — but worth knowing before you re-fit.

S, H are the **enzymatically active** pools; `(S_total − S)` is the inactive reserve; D is glucose.

**This is not the same equation as Zhou's, and the difference matters for actuator design:**

| | Zhou 2023 toggle | Liu 2024 |
|---|---|---|
| Mutual inhibition acts on | **production** (Hill repression factor) | **removal**: `(d_S + γ₁H)·S` — HAP accelerates Sir2 *inactivation* |
| Finite pool | Sir2 only | both species |
| "Production" means | synthesis | **activation** of an existing inactive pool |
| Perturbation knob used by the authors | — | `S_total → k·S_total` (k = 1.2 for 2× Sir2) |

**Consequence [DER]:** in Liu's formulation, "the controller expresses more Sir2" is most naturally a change in `S_total`, i.e. a *parameter* change, **not** an additive `+u` term. In Zhou's formulation an additive production term is natural. The brief's `ẋ = f(x;θ) + Bu` abstraction is therefore not innocent — it already commits to one of these two readings. This is a real modelling decision, not a formality.

### 3.3 Zhou et al. 2023 — rewired delayed oscillator [PUB, verbatim from code]

```
K = β/δ_m = 4.6/0.3 = 15.333

dH/dt = K·α_h0 + K·α_h · K_s^n₂/(K_s^n₂ + S(t−τ₂)^n₂) − δ_h·H
dS/dt = K·α_s0 + K·α_s · H(t−τ₁)^n₁/(K_h^n₁ + H(t−τ₁)^n₁) − δ_s·S
```
`α_h = 183, α_s = 30.5, α_h0 = α_s0 = 0.1, δ_h = 3.8, δ_s = 0.2, K_h = 326, K_s = 185, n₁ = 3, n₂ = 4.8, τ₁ = 1 h, τ₂ = 2 h`.

**Different topology.** HAP now *activates* Sir2 (P_CYC1 driving SIR2) and neither species self-activates, so the loop sign is negative. It is not a re-parameterisation of the toggle; it is a different circuit, and its parameters must never be mixed with §3.1.

Discrepancy: the 4-state notebook model uses `β = 3.7` (cell 8) where the DDE file uses `β = 4.6`. Since `K = β/δ_m` scales *every* production term, this is a ~24 % difference in all synthesis rates between the two published implementations of nominally the same circuit. **[Q]** Which is the figure-producing value?

### 3.4 Samaniego et al. 2019 — molecular controller on a Gardner–Collins toggle [PUB]

Nondimensional closed loop, Eqs. (17)–(22):

```
dŷ₁/dτ = α̂₁/(1 + ŷ₂ⁿ) − ŷ₁ + κ̂₁u₁
dŷ₂/dτ = α̂₂/(1 + ŷ₁ⁿ) − ŷ₂ + κ̂₂u₂
du₁/dτ = α̂₂/(1 + ŷ₁ⁿ) − γ̂₁u₁x₁ − u₁
dx₁/dτ = θ̂ − γ̂₁u₁x₁ − x₁
du₂/dτ = θ̂ − γ̂₂u₂x₂ − u₂
dx₂/dτ = α̂₂/(1 + ŷ₁ⁿ) − γ̂₂u₂x₂ − x₂
```

Points that carry over, and points that do not, are developed in Stage IV. Two for now:

- The controller senses **only y₁** (one species), yet drives **both** outputs. Both `u₁` and `x₂` are produced from the promoter repressed by y₁.
- The threshold `K_c = (α̂₂ − θ̂)/θ̂` is set by `θ̂`, the constant production rate of X₁/U₂. The paper itself calls θ̂ "a reference parameter". **[Q] for Stage IV:** is a controller with a threshold parameter a "reference controller" in your professor's sense? Argument that it is not: θ̂ is a *rate constant*, not a value of the regulated state, and the closed-loop equilibrium is not θ̂ — it emerges from the intersection of reshaped nullclines and is not known in advance. That reading matches "we do not know the equilibrium, we will push it close to it" exactly.

---

## 4. Reproduction results [REP], [SIM]

Only one Sir2–HAP model in the source set is fully specified, so only one can be reproduced. Run `python src/run_stage1.py`.

### Native toggle, WT — all seven fixed points

Hand-derived analytic Jacobian agrees with a central finite difference to a worst-case relative error of **5.0 × 10⁻⁶** over all seven points. All residuals ‖f‖∞ ≤ 7 × 10⁻¹⁵.

| # | HAP | Sir2 | λ₁ | λ₂ | Class | Interpretation |
|---|---|---|---|---|---|---|
| 1 | 37.6 | 1126.0 | −0.0796 | −0.1765 | **stable node** | high Sir2 / low HAP — Mode 2 terminal state |
| 2 | 37.6 | 530.7 | +0.0289 | −0.0796 | saddle | separatrix between FP1 and FP3 |
| 3 | 37.6 | 46.7 | −0.0149 | −0.0796 | **stable node** | low Sir2 / low HAP — the shallow well |
| 4 | 384.3 | 46.7 | +0.1085 | −0.0150 | saddle | separatrix between FP3 and FP7 |
| 5 | 394.8 | 645.2 | +0.1020 | +0.0243 | **unstable node** | **intermediate Sir2 / intermediate HAP** |
| 6 | 396.6 | 1075.9 | +0.1007 | −0.0823 | saddle | — |
| 7 | 996.6 | 46.7 | −0.0150 | −0.0677 | **stable node** | low Sir2 / high HAP — Mode 1 terminal state |

**Verdict: 7 fixed points, 3 stable — matches the published claim** (Li et al. 2020 main text p. 4; Zhou et al. 2023 Fig. 1B). Positions agree with Fig. 1B to within the precision of reading the figure. Figure: `results/figures/zhou_toggle_phase_plane.png`.

### Escape directions at the unstable points [DER]

| Point | λ | unit escape direction (δSir2, δHAP) | 1/λ |
|---|---|---|---|
| FP2 | +0.0289 | (+1.000, −0.000) — purely along Sir2 | 34.7 h |
| FP4 | +0.1085 | (+0.000, −1.000) — purely along HAP | 9.2 h |
| **FP5** | +0.1020 | (+0.139, −0.990) — almost pure HAP | 9.8 h |
| **FP5** | +0.0243 | (−1.000, −0.010) — almost pure Sir2 | 41.1 h |
| FP6 | +0.1007 | (+0.102, −0.995) | 9.9 h |

This is directly actionable for Stage IV: **FP5 is an unstable node, not a saddle.** It repels in *both* directions, and the two directions are nearly aligned with the HAP and Sir2 axes respectively, with timescales differing by a factor of ~4. So a controller must have authority over **both** species, the HAP channel must act on a ~10 h timescale and the Sir2 channel on a ~40 h one.

### Rewired oscillator benchmark [SIM]

Run `python src/run_oscillator_check.py`.

- With **delays removed**, the rewired circuit has a **single** equilibrium at (Sir2 = 243.1, HAP = 157.1), eigenvalues −2.000 ± 2.061i — a **stable spiral**. No oscillation.
- With the published delays (τ₁ = 1 h, τ₂ = 2 h), that equilibrium is destabilised and the system settles on a limit cycle: **period 14.12 h**, Sir2 ranging 148 → 886 AU.
- Position of the interior unstable point and the shape/extent of the cycle both agree with Fig. 1C.

**[DER] The delay, not the topology, creates the oscillation** — a delay-induced Hopf bifurcation. Relevant to Stage VIII and to controller design generally: a *fast* feedback controller will not accidentally reproduce this behaviour, but a *slow* one (sensor + actuator lag comparable to the ~10–40 h escape timescales above) could.

Caveat: 14.12 h is the model's period under the DDE file's parameters. The paper reports a *measured* period of 557 ± 151 min (9.3 ± 2.5 h) in cells. These are not the same quantity, and we have no published value for the model's own period, so this is not a discrepancy — just an unverified comparison. The `β` mismatch in §3.3 is one candidate explanation if a discrepancy does turn out to exist.

### Liu et al. 2024 model [REP], [SIM]

Run `python src/run_liu_model.py`. Analytic Jacobian agrees with central
differences to **4.5 × 10⁻¹⁰**; all residuals ≤ 10⁻⁹.

| Condition | S_total | H_total | fixed points | stable | longevity FP? |
|---|---|---|---|---|---|
| 2 % glucose (standard) | 1.580 | 1.879 | 5 | 2 | **no** |
| 0.1 % glucose (optimal CR) | 1.620 | 2.001 | 7 | 3 | **yes**, at (S 0.723, H 0.816) |
| 0.02 % glucose (severe CR) | 1.660 | 2.110 | 5 | 2 | **no** |
| 2 % glucose + 2× Sir2 | 1.896 | 1.879 | 5 | 3 | **yes**, at (S 0.845, H 0.922) |

Fixed-point counts, positions and stability all match Fig. 3C panel by panel.
Figure: `results/figures/liu_phase_planes.png`.

**Bifurcation (compare their Fig. 4A/4B left panels):** scanning glucose from
0.005 % to 5 %, the longevity fixed point exists only for

- **WT: 0.052 % – 0.201 % glucose** — a narrow window that brackets the
  experimentally optimal 0.1 %, which is precisely the paper's claim
  ("emerges within a narrow range of glucose levels into which the optimal
  CR falls", p. 746);
- **2× Sir2: 0.005 % – 4.58 %** — nearly the whole scanned range, matching
  "can exist within a much wider range of glucose levels".

It appears and disappears through a **saddle-node pair**, visible in
`results/figures/liu_bifurcation.png`.

---

## 5. Target-state evidence assembled so far

The brief asks for a state that is **favourable but unstable**. Three independent lines now converge, but they do **not** agree on the location, and this is the most important open issue.

| Source | Favourable state | Where | Stable in WT? | Character |
|---|---|---|---|---|
| Li 2020 | "Mode 3", described in text as **high Sir2 and high HAP** | Fig. 3C filled circle ≈ (HAP 9000, Sir2 150) of ranges (0–14000, 0–450) → ~64 % HAP, ~33 % Sir2 | **No — appears not to exist at all in WT** (read off Fig. 3B); *created* by 2×SIR2 | unknown |
| Liu 2024 [REP] | "longevity fixed point", 15–70 % of both totals | **(Sir2 0.4908, HAP 0.9359)** at 2 % glucose — the only fixed point in the sweet-spot box | **No — present but unstable** at 2 % glucose; a *stable* one appears at (0.723, 0.816) under 0.1 % glucose and at (0.845, 0.922) under 2× Sir2 | **saddle**, λ = +0.455 / −1.354 |
| Zhou toggle [REP] | — | **FP5 at (HAP 394.8, Sir2 645.2)** — 54 % of the Sir2 pool (`Total` = 1200) and 40 % of the Mode-1 HAP level (996.6), so inside Liu's 15–70 % band on both axes | **No** | **unstable node**, λ = +0.102 / +0.024 |

**[Q0 — new, and important] The two reproducible models disagree about the
character of the target.** In Liu's model the favourable point is a *saddle*:
it has a stable direction, so feedback has to cancel only one unstable mode.
In the Zhou toggle it is an *unstable node*: both modes must be cancelled.
Which one is true of the real network is not decidable from the sources we
hold, and it changes the minimum controller requirement. It also changes the
escape timescale by an order of magnitude: 1/λ ≈ 2.2 h (Liu) vs 9.8 h and
41 h (Zhou). The two models use different time normalisations, so these are
not directly comparable in hours either — another thing to pin down.

**Note on what the perturbations actually do.** Under 2× Sir2 the stable point
appears at (0.845, 0.922), *not* at the location of the 2 % saddle
(0.491, 0.936). So even the published "successful" perturbation does not
stabilise the pre-existing unstable point — it produces a *different*
equilibrium elsewhere in the favourable box. That is a published, reproduced
instance of exactly the thing your professor described: you do not know the
equilibrium in advance, you push the system close to a favourable region.

**[Q1] Li's "high Sir2 and high HAP" vs Liu's "intermediate Sir2, intermediate HAP" are different descriptions of what Liu explicitly says is the same thing** ("2-fold overexpression of Sir2 can also create the longevity fixed point … corresponding to long-lived mode 3 aging", citing ref. 17 = Li 2020). Reading Li's Fig. 3C against its own axes supports "intermediate", so the discrepancy may be purely verbal — but it cannot be settled without Li's supplement.

**[Q2] Does the favourable state exist in the native network at all?** This is the sharpest question for the project, because the brief and the professor's framing differ in what they presuppose:

- In **Liu's** model at 2 % glucose, there *is* an unstable fixed point in the favourable region. "Stabilise an existing unstable equilibrium" is literally meaningful.
- In **Li's** WT model, Mode 3 appears to be *created* by the perturbation, not stabilised. There is no fixed point near it in Fig. 3B.
- In the **Zhou toggle** [REP], FP5 does exist in the favourable band and is unstable — consistent with Liu, not with the Li reading.

This matters because it decides what the controller is *for*. See Stage III/IV.

---

## 6. What is blocking what

| Blocker | Blocks | How to clear it |
|---|---|---|
| **Li 2020 Supplementary Text + Tables S1–S2** | Any claim about "the Li 2020 model"; reproducing Fig. 3B–D; the Fokker–Planck landscape; the exact meaning of 2×SIR2 / O/E HAP; settling **[Q0]** and **[Q1]** | Download from <https://pmc.ncbi.nlm.nih.gov/articles/PMC7437498/> → Supplementary Material → `NIHMS1617547-supplement-Supplementary_Material.pdf`. **One manual click in a browser.** Routes already tried and failed: PMC direct `bin/` URL (JS proof-of-work interstitial, with and without session cookies); Europe PMC supplementaryFiles API (*"not open access"*); NCBI OA service (404 / moved); `science.org` supplement URLs (403, Cloudflare); the Hao lab's own site, <https://haolab.ucsd.edu/papers.html>, which hosts `Science_Li et al_2020.pdf` — **main text reprint only, 6 pp., no supplement**. |
| ~~Liu 2024 Table S1~~ | — | **CLEARED 2026-12-24.** Values recovered from <https://doi.org/10.5281/zenodo.11090009>; Figs. 3C and 4A/4B reproduce. |
| **Zhou 2023 supplement** | Confirming the `β = 3.7` vs `4.6` question and the paper's own statement of the toggle parameters | Science supplementary materials |
| **Professor's intent for "non-reference controller"** | Stage IV architecture choice | Ask — see the question list |

---

## 7. Conflict between the brief and the professor's instruction

The brief (§3–4) proposes `u = u* − K(y − y*)` with `f(x*;θ) + Bu* = 0`, i.e. a known target `x*` and an explicit setpoint `y*`. The professor's instruction — *"We will not use a reference-controller, we will design a non-reference controller. We do not know the equilibrium, we will push it close to it"* — rules that out as the final design.

What survives, and why:

- **`f(x;θ) + Bu` as a modelling abstraction** — survives *conditionally*. It is the right shape only if the actuator adds to a production rate. §3.2 shows that under Liu's formulation the natural actuation is a change in `S_total`, which is **not** of the form `Bu` with constant B. Keep it as one of two candidate actuator models, not as the default.
- **`A − BKC` eigenvalue analysis** — survives as a **benchmark and a diagnostic**, not as a design. It answers "is this equilibrium stabilisable at all by feedback through these sensors and actuators?" — a necessary condition that any molecular controller must also satisfy. Use it to screen sensor/actuator choices cheaply before deriving mass-action equations.
- **`u*` and `y*`** — do **not** survive as implementable quantities. They presuppose knowing `x*`.
- **The linearised closed-loop Jacobian** — survives entirely. It is how Samaniego 2019 itself argues (Jacobian (30) → characteristic polynomial (31) → Routh).

The 2019 paper is the model for what "non-reference" can mean concretely: the controller never computes an error against a setpoint. It *reshapes the equilibrium landscape* so that the closed loop has one equilibrium, and that equilibrium happens to land near the open-loop unstable one. You do not specify where it lands; you tune parameters until it lands somewhere good.

---

## 8. Reproducibility

```
pip install -r requirements.txt
python src/run_stage1.py            # native toggle: fixed points, stability, phase plane
python src/run_oscillator_check.py  # rewired oscillator benchmark
```
Outputs land in `results/`. Environment used for the numbers above: Python 3.12, numpy 1.26.4, scipy 1.15.1, matplotlib 3.10.0.
