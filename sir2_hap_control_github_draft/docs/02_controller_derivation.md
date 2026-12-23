# Stage IV groundwork — the sequestration controller, derived and adapted

Date: 2026-12-24. Companion code: `src/controller_modules.py`,
`src/closed_loop_model.py`, `src/sir2hap_controller.py`,
`src/sensor_actuator_screening.py`, `src/run_cdc2019_verify.py`,
`src/run_stage4_groundwork.py`.

Labels: **[PUB]** published · **[REP]** reproduced here · **[DER]** derived ·
**[SIM]** simulated here · **[PROP]** proposed · **[ASM]** assumption ·
**[Q]** open question.

---

## Part 1 — The sequestration module, from scratch

### 1.1 The reaction network

Two species U and X, produced at rates `p_u` and `p_x`, annihilating on
contact, each diluted at rate 1 (time already scaled by the dilution rate):

```
  --p_u-->  U          --p_x-->  X
  U + X  --gamma-->  (waste)
  U --1--> 0           X --1--> 0
```

Mass action:

```
  du/dt = p_u - gamma*u*x - u          (M1)
  dx/dt = p_x - gamma*u*x - x          (M2)
```

### 1.2 Why this is the right primitive [DER]

Subtract (M2) from (M1):

```
  d(u - x)/dt = (p_u - p_x) - (u - x)
```

**The sequestration term cancels exactly.** The difference `u − x` obeys a
linear first-order equation with no `gamma` in it, so at steady state

```
  u - x  =  p_u - p_x          (exact, for every gamma)       (M3)
```

Meanwhile multiplying out the individual balances gives `u·x = (p_u − u)/gamma`,
which → 0 as gamma → ∞. Together with (M3), in that limit

```
  u -> max(0, p_u - p_x),      x -> max(0, p_x - p_u)         (M4)
```

**This is the whole trick, and it is worth stating in one sentence:** a
sequestration pair computes the *signed difference of two production fluxes*
and returns it *split across two non-negative species*.

That matters because of a hard biological constraint the project brief
flags: no molecular species can have negative concentration, so no single
species can encode a signed error. A rectifier pair solves it. `gamma`
controls only the sharpness of the `max(0,·)` corner — "ultrasensitivity" in
the paper's language — not the value of the difference.

### 1.3 Exact steady state [DER]

Eliminating `x = p_x/(1 + gamma·u)` from (M1) at steady state:

```
  u^2 + (1/gamma + p_x - p_u) u - p_u/gamma = 0                (M5)
```

The constant term is strictly negative, so **exactly one positive root**.
This uniqueness is what makes the module safe to use as a component: it can
never itself introduce multistability. Matches the paper's `b_i`, `c_i`.

**[REP]** Verified numerically (`run_cdc2019_verify.py`, check C2):
`u1 − u2 = sigma − theta` to machine precision at every tested value, for
finite gamma.

---

## Part 2 — The two-module controller

### 2.1 Wiring [PUB]

One sensed signal `sigma`, one constant rate `theta`, fed to two modules
**with the roles swapped**:

| | produced at `sigma` | produced at `theta` | output |
|---|---|---|---|
| module 1 | U₁ | X₁ | u₁ → plant species 1 |
| module 2 | X₂ | U₂ | u₂ → plant species 2 |

By (M4):

```
  u1 = max(0, sigma - theta)        active when sigma is ABOVE theta
  u2 = max(0, theta - sigma)        active when sigma is BELOW theta
  u1 - u2 = sigma - theta           always
```

Exactly one channel is on at a time. The pair is a **signed comparator built
from non-negative parts**.

### 2.2 Why both channels are restoring [DER]

In the 2019 design the sensed signal is the output of the promoter that y₁
represses, `sigma(y₁) = α̂₂/(1 + y₁ⁿ)`, which is **decreasing** in y₁.

- y₁ too **low** → sigma **high** → u₁ > 0 → u₁ adds to `dy₁/dt` → y₁ rises.
  *Direct* correction.
- y₁ too **high** → sigma **low** → u₂ > 0 → u₂ adds to `dy₂/dt` → y₂ rises →
  y₂ represses y₁ → y₁ falls. *Indirect* correction, borrowing the plant's
  own mutual inhibition.

So the controller needs only **one sensor**: the plant's internal coupling
supplies the other half of the loop.

### 2.3 Where the threshold sits [DER]

u₁ fires when `sigma(y₁) > theta`, i.e. `y₁ⁿ < (α̂₂ − θ̂)/θ̂`. Writing
`K_c = (α̂₂ − θ̂)/θ̂`, the switchover is at

```
  y1_switch = K_c^(1/n)
```

**Minor correction to the paper.** Eq. (28)–(29) and the surrounding text
state the condition as "y₁ ≤ K_c", omitting the n-th root. For n = 2 and
K_c ≈ 1 the two nearly coincide; in general they differ. Implemented
correctly in `closed_loop_model.threshold_y1`.

---

## Part 3 — How the landscape is reshaped

### 3.1 The equilibrium conditions collapse to one scalar equation [DER]

Because the controller senses **only y₁**, both controller outputs are
functions of y₁ alone (Part 1.3 applied twice). So the 6-D equilibrium
problem reduces to two curves in the (y₁, y₂) plane:

```
  (26)   y2 = [ a1/(y1 - b1*u1(y1)) - 1 ]^(1/n)        from dy1/dt = 0
  (27)   y2 = sigma(y1) + b2*u2(y1)                     from dy2/dt = 0
```

Closed-loop equilibria are the roots of `G(y₁) = (26) − (27)`.

### 3.2 The geometry [DER], and `results/figures/cdc2019_reshaping.png` [SIM]

- **Left of the threshold** u₁ > 0, u₂ = 0. Condition (26) has its
  denominator reduced, so the required y₂ is *larger*: the blue curve is
  **pushed up**. Condition (27) is untouched.
- **Right of the threshold** u₂ > 0, u₁ = 0. Condition (27) gains `+b₂u₂`:
  the red curve is **pushed up**. Condition (26) is untouched.

The controller therefore lifts *one* curve on *each* side of the threshold —
it **scissors** them. Where the open-loop curves crossed three times, the
closed-loop curves cross once, and the crossing is pinned near the threshold
because that is the one place where both corrections vanish.

This is the precise content of "reshaping the equilibrium landscape". Note
what it is **not**: the open-loop saddle is not stabilised. It is destroyed,
along with the two stable states, and replaced by a *new* equilibrium that
happens to lie nearby.

### 3.3 Verification [REP]

`python src/run_cdc2019_verify.py`. Open loop: 3 equilibria, saddle at
y₁ = y₂ = 1.37880, eigenvalues +0.3106 / −2.3106. Analytic 6×6 Jacobian
agrees with finite differences to 5.6 × 10⁻¹¹.

| β̂ | γ̂ | # closed-loop eq. | y₁* | \|y₁* − 1.3788\| | max Re λ |
|---|---|---|---|---|---|
| 0.301 | 18.9 | 3 | — | — | — |
| 0.603 | 18.9 | **1** | 1.3041 | 0.0747 | −0.411 |
| 1.507 | 18.9 | **1** | 1.3654 | **0.0134** | −0.536 |
| 3.013 | 18.9 | **1** | 1.4052 | 0.0264 ↑ | −0.714 |
| 3.013 | 189 | **1** | 1.3695 | **0.0093** ↓ | −0.517 |

The last two rows reproduce the paper's Fig. 5 claim quantitatively: pushing
β̂ too high moves the closed-loop equilibrium *away* again, and raising γ̂
(a sharper rectifier) pulls it back.

### 3.4 A problem with Table II [REP] — reported, not patched

Nondimensionalising Table II as the paper prescribes (α̂ = α/(φκ),
β̂ = β/φ, γ̂ = γκ/φ, θ̂ = θ/(φκ)):

```
  alpha_hat = 4.0000     beta_hat = 0.3013
  gamma_hat = 18.896     theta_hat = 6.0010
```

But `sigma(y₁) = α̂₂/(1 + y₁ⁿ) ≤ α̂₂ = 4.0` for every y₁ ≥ 0, while
θ̂ = 6.0. So `sigma < theta` **always**: module 1 never fires,
`K_c = (4 − 6)/6 = −0.333 < 0`, and the "two-channel" controller degenerates
to one channel. The closed loop is still stable, but its equilibrium sits at
y₁ = 0.214 — distance **1.165** from the open-loop saddle, not "very close"
as Fig. 4 reports. Separately, β̂ = 0.3013 gives **three** equilibria, not one.

So Table II as printed does not reproduce Figs. 4–5. Possible explanations:
a typo in θ; a different normalisation for θ than the one stated; or Table II
listing values for a different panel. **[Q]** Worth asking Christian directly —
he is an author.

For everything downstream we use θ̂ = 1.3788 (chosen so the switchover sits
*at* the open-loop saddle) and β̂ = 1.507, which does reproduce the paper's
qualitative claims. **This is our choice, clearly labelled, not the paper's.**

---

## Part 4 — Is this architecture "non-reference"?

This deserves care, because there is a real tension and it should not be
papered over.

### 4.1 The case that it *is* reference-like

θ does set an implicit target. From §2.3 the switchover is at
`y1_switch = K_c^(1/n)`, a specific value of the regulated state. And in the
high-gain limit the closed-loop equilibrium approaches it. The paper itself
calls θ̂ "a reference parameter of the molecular controller" (p. 961).

### 4.2 The case that it is **not** — and why I think this is the right reading

Four differences from `u = u* − K(y − y*)`, each of which matters:

1. **Nothing computes an error against a state.** The sequestration reaction
   compares two *fluxes*: the promoter output `sigma` and the constant
   production rate `theta`. Both are rates (M/s), not concentrations. There
   is no species whose concentration represents `y − y*`.

2. **No knowledge of the open-loop equilibrium is needed.** A reference
   controller needs `x*` and then `u*` solving `f(x*) + Bu* = 0`. Here you
   need neither. You pick θ and β, and the equilibrium is wherever the
   reshaped curves happen to cross.

3. **The closed-loop equilibrium is not the setpoint, and is not computed.**
   From §3.3: with θ̂ = 1.3788, the switchover is at exactly 1.3788, but the
   closed-loop equilibrium lands at 1.3041, 1.3654 or 1.4052 depending on β̂.
   The offset is a *finite-gain* effect and is not designed away — it is
   accepted. A reference controller would regard a 5 % steady-state offset
   as an error to be integrated out. This design does not.

4. **The target is a region, not a point.** What is actually demanded is
   "one stable equilibrium, somewhere near the favourable region". That is
   satisfiable by a range of (θ, β, γ), with no unique answer.

**Mathematical reading of "we do not know the equilibrium, we will push it
close to it":** we do not solve for `x*` and then design `u` to hold it. We
treat the closed-loop equilibrium as an *implicit function of the controller
parameters*, `x̄ = x̄(θ, β, γ)`, and choose those parameters so that `x̄` lands
inside a favourable set `X_good` and is locally stable. Formally:

```
  find (theta, beta, gamma)  such that
      F(x̄; theta, beta, gamma) = 0  has a UNIQUE solution x̄,
      x̄  in  X_good,
      Re spec( J_closed(x̄) ) < 0.
```

No `x*` appears. This is a **design-by-parameter-selection** problem, not a
tracking problem — and Liu et al.'s 15–70 % sweet-spot box gives us a
published, defensible `X_good`.

### 4.3 What this implies for us

θ is not a reference *signal*, but it is a tuning knob whose value controls
roughly where the equilibrium lands. If the professor's objection is to
*external reference signals and setpoint tracking*, this architecture is
fine. If the objection is to *any* parameter that implicitly encodes a
target level, then even this architecture has one, and we need a different
class of design. **[Q — needs Christian.]** My reading is the former, because
his own 2019 paper uses θ.

---

## Part 5 — Adapting to Sir2–HAP: what transfers and what does not

### 5.1 Structural audit [DER]

| Feature | Gardner–Collins | Sir2–HAP (Liu) | Sir2–HAP (Zhou) |
|---|---|---|---|
| mutual repression | on production, symmetric | on **removal**: `−(d+ρH)S` | on production, strongly asymmetric (0.35 vs 0.95) |
| positive autoregulation | **none** | **yes** | **yes** |
| finite pool | none | both species | Sir2 only |
| equilibria | 3 | 5 (2 % glucose) | 7 |
| target | saddle | saddle | **unstable node** |
| nullclines | monotone | **folded** | **folded** |

### 5.2 Three things that break [REP], `run_stage4_groundwork.py`

**(a) Proposition 1 does not carry over.** The 2019 proof that the system has
one or three equilibria uses Descartes' rule on a quintic that arises
*because the Gardner–Collins nullclines are monotone*. With positive
autoregulation both Sir2–HAP nullclines fold — measured directly: 2 turning
points each in the Liu plant at 2 % glucose. Observed equilibrium counts are
5 and 7, never 3. **The closed-loop equilibrium count must be established
numerically; the 2019 algebraic argument cannot be cited.**

**(b) One sensor no longer determines the plant state.** In Gardner–Collins,
`y₂ = sigma(y₁)` exactly at steady state, so sensing y₁ implicitly gives y₂ —
this is *why* one sensor sufficed. In the Liu plant, for a given S there are
up to **three** values of H satisfying `dH/dt = 0`:

| S | # roots H | roots |
|---|---|---|
| 0.300 | 3 | 0.0312, 0.3048, 1.1071 |
| 0.4908 (target) | 3 | 0.0236, 0.3861, 0.9359 |
| 1.000 | 1 | 0.0144 |

Knowing S does not determine H. One Sir2 sensor is *informationally* weaker
here than in the original. (Whether it is still *sufficient* is a separate,
linear question — see 5.3.)

**(c) The target may be an unstable node, not a saddle.** See
`docs/01_source_audit.md` §5 [Q0]. A saddle has one unstable mode; an
unstable node has two. The 2019 design was built for the former.

### 5.3 Screening: is the hardware adequate at all? [DER], [SIM]

Before deriving anything further, apply the Hautus (PBH) tests at each
candidate target. These are **necessary conditions for any feedback**,
molecular or not, and are the one part of the brief's linear framework that
survives the professor's instruction — as a *screen*, not a design.

**Target A — Liu saddle at (S, H) = (0.4908, 0.9359), λ = +0.455 / −1.354.**
One unstable mode. Stabilizable and detectable for every combination tried.
The informative part is the *margin* (smallest singular value in the PBH
test — how close to failing):

| sensor | actuators | reachability | visibility |
|---|---|---|---|
| Sir2 (rDNA promoter) | Sir2 + Hap4 | 1.000 | **0.823** |
| HAP (HAP promoter) | Sir2 + Hap4 | 1.000 | 0.274 |
| Sir2 | Sir2 only | **0.933** | 0.823 |
| Sir2 | Hap4 only | 0.276 | 0.823 |

→ **One Sir2 sensor and one Sir2 actuator are formally sufficient** for
target A, with healthy margins. Hap4-only actuation is three times weaker.

**Target B — Zhou unstable node at (Sir2, HAP) = (645.2, 394.8),
λ = +0.1020 / +0.0243.** Two unstable modes. Formally still detectable from
one sensor, but look at the margins:

| sensor | visibility of λ=+0.0243 | visibility of λ=+0.1020 |
|---|---|---|
| Sir2 only | 7.8 × 10⁻² | **1.1 × 10⁻²** |
| HAP only | **7.6 × 10⁻⁴** | 7.8 × 10⁻² |
| both | 1.000 | 1.000 |

→ For target B, single-sensor feedback is **formally possible but
numerically hopeless** — a margin of 7.6 × 10⁻⁴ means the mode is visible
only through a near-singular direction, so the required gain would be
enormous and the design would not survive noise. **Target B needs both
sensors.**

**This is the first concrete, quantitative design consequence of the
unresolved [Q0].** The two target interpretations imply different hardware.

---

## Part 6 — The augmented system [PROP], [DER]

### 6.1 Notation

Liu uses γ₁, γ₂ for plant repression; the 2019 paper uses γ₁, γ₂ for
sequestration. Disambiguated here:

- `ρ_S`, `ρ_H` — plant repression strengths (Liu's γ₁, γ₂)
- `γ₁`, `γ₂` — controller sequestration rate constants
- `φ` — controller species turnover

### 6.2 Reaction list [PROP]

```
  sensing      P_rDNA  --sigma(S)-->  U1        (Sir2 silences this promoter)
               P_rDNA  --sigma(S)-->  X2
  reference    P_const --theta-->     X1
               P_const --theta-->     U2
  sequestration  U1 + X1 --gamma1--> waste
                 U2 + X2 --gamma2--> waste
  turnover     U1, X1, U2, X2  --phi--> 0
  actuation    U1 --betaS--> U1 + Sir2
               U2 --betaH--> U2 + Hap4
```

Sensor: `sigma(S) = sig_max / (1 + (S/K_sen)^m)`, **decreasing** in S.
Physical basis: a promoter at the rDNA locus, silenced by Sir2. Zhou et al.
2023 built exactly this element (P_TDH3–HAP4 at the rDNA locus, their
Fig. 1D), so it is not hypothetical hardware.

### 6.3 Augmented ODEs [DER]

State `z = (S, H, u₁, x₁, u₂, x₂)`.

```
dS/dt  = (b1 + S^n1/(KS^n1 + S^n1))·(Stot_eff − S) − (dS + rho_S·H)·S  + A_S
dH/dt  = (b2 + H^n2/(KH^n2 + H^n2))·(Htot_eff − H) − (dH + rho_H·S)·H  + A_H
du1/dt = sigma(S) − gamma1·u1·x1 − phi·u1
dx1/dt = theta    − gamma1·u1·x1 − phi·x1
du2/dt = theta    − gamma2·u2·x2 − phi·u2
dx2/dt = sigma(S) − gamma2·u2·x2 − phi·x2
```

with **two readings of the actuation**, both implemented:

| | `Stot_eff`, `Htot_eff` | `A_S`, `A_H` |
|---|---|---|
| **additive** | `Stot`, `Htot` | `betaS·u1`, `betaH·u2` |
| **pool** | `Stot(1+betaS·u1)`, `Htot(1+betaH·u2)` | 0, 0 |

**Why both.** *Additive* is the project brief's `Bu` form and the 2019 form;
it reads the controller RNA as translated into Sir2/Hap4 that is already in
the **active** pool. *Pool* is more faithful to Liu's semantics, where S is
the *active* fraction of a conserved total and new protein should join the
**total**; it is also the form Liu et al. use for 2× Sir2
(`Stot → 1.2·Stot`), which gives a published calibration point:
`betaS·u1 = 0.2` reproduces their strain. **These are not equivalent.** [Q]

### 6.4 Sign check [DER]

- S too **low** → weak silencing → `sigma` **high** → u₁ > 0 → more Sir2 →
  S rises. *Direct.*
- S too **high** → strong silencing → `sigma` **low** → u₂ > 0 → more Hap4 →
  HAP raises Sir2's inactivation rate `(dS + ρ_S H)` → S falls. *Indirect,
  via the plant.*

Both restoring. The 2019 mechanism survives — note it survives even though
the plant's inhibition acts on *removal* here rather than on production,
because all that is required is that HAP *lower* S at steady state.

### 6.5 Equilibrium conditions [DER]

Because the controller senses only S, its steady state is a function of S
alone. Setting the four controller equations to zero and applying (M5) twice:

```
  u1(S) = ½[ −(phi/gamma1 + theta/phi − sigma(S)/phi)
             + sqrt( (·)² + 4·sigma(S)/(phi·gamma1) ) ]
  u2(S) = ½[ −(phi/gamma2 + sigma(S)/phi − theta/phi)
             + sqrt( (·)² + 4·theta/(phi·gamma2) ) ]
```

(in the sharp-rectifier limit, `u1 → max(0, sigma(S)−theta)/phi`,
`u2 → max(0, theta−sigma(S))/phi`). Substituting into the plant gives two
curves in the (S, H) plane, exactly analogous to (26)–(27):

```
  (C1)   dS/dt = 0  with u1(S) substituted
  (C2)   dH/dt = 0  with u2(S) substituted
```

Closed-loop equilibria are their intersections.

**Important difference from the 2019 case.** There, (26) and (27) could each
be solved explicitly for y₂, so `G(y₁)` was scalar and the whole argument was
1-D. Here the folds (§5.2a) mean (C1) and (C2) are **not** single-valued in
S, so the reduction to one scalar equation fails. Equilibria must be found as
genuine 2-D intersections. Implemented as `closed_loop_plant_rhs` plus
multistart root finding.

### 6.6 Jacobian [DER]

With `σ_S = ∂sigma/∂S`, `act_S`, `act_H` the Hill activation terms and
`act'_S`, `act'_H` their derivatives:

```
P_SS = act'_S·(Stot_eff − S) − act_S − (dS + rho_S·H)
P_SH = −rho_S·S
P_HS = −rho_H·H
P_HH = act'_H·(Htot_eff − H) − act_H − (dH + rho_H·S)
```

```
        |  P_SS   P_SH  |  dS_du1     0        0        0      |
        |  P_HS   P_HH  |    0        0      dH_du2     0      |
        |---------------+----------------------------------------|
  J  =  | sigma_S   0   | −g1x1−phi −g1u1      0        0      |
        |    0      0   | −g1x1   −g1u1−phi    0        0      |
        |    0      0   |    0        0    −g2x2−phi  −g2u2    |
        | sigma_S   0   |    0        0     −g2x2   −g2u2−phi  |
```

where `dS_du1 = betaS` and `dH_du2 = betaH` under *additive* actuation, and
`dS_du1 = act_S·Stot·betaS`, `dH_du2 = act_H·Htot·betaH` under *pool*.

Two structural features worth naming:

- The entries `sigma_S` in rows 3 and 6 are the **only** path from plant to
  controller. If `sigma_S = 0` — a saturated sensor — the loop is open
  regardless of gain. This is the formal version of "place K_sen near the
  target".
- The controller block is **block-diagonal** in (u₁,x₁) versus (u₂,x₂): the
  two modules never interact except through the plant. That is precisely
  what "parallel" means, and it is what keeps the controller from adding
  multistability of its own (§1.3).

**[REP] Verified:** hand-derived Jacobian vs central differences, worst
relative error **5.4 × 10⁻¹⁰** over three test states, both actuation modes.

---

## Part 7 — First closed-loop smoke test [SIM]

**Not a tuned design.** Controller: Sir2/rDNA sensor, `K_sen` at the target
S, `sig_max = 1`, `m = 2`, `γ = 100`, `φ = 1`, additive actuation,
quasi-steady-state controller. Open loop: 5 equilibria, 2 stable, saddle at
(0.4908, 0.9359).

| θ | β_S = β_H | # eq | # stable | nearest eq to target | dist | stable? |
|---|---|---|---|---|---|---|
| 0.3 | 0.1 | 3 | 2 | (0.4530, 0.9706) | 0.051 | no |
| 0.3 | 1.0 | 3 | 2 | (0.8257, 0.6792) | 0.422 | yes |
| 0.5 | 0.1 | 3 | 2 | (0.4840, 0.9479) | 0.014 | no |
| 0.5 | 0.3 | **5** | **3** | (0.4620, 0.9761) | 0.050 | no |
| **0.5** | **1.0** | **1** | **1** | **(0.5957, 0.9590)** | **0.107** | **yes** |
| 0.7 | 1.0 | 1 | 1 | (0.2121, 1.2210) | 0.399 | yes |

Three things this establishes, and nothing more:

1. The derivation runs and the augmented model behaves sensibly.
2. **(θ, β) = (0.5, 1.0) collapses 5 equilibria to 1, stable, at
   (0.596, 0.959)** — inside Liu's 15–70 % sweet-spot box, 0.107 from the
   open-loop saddle. The 2019 result's shape reappears in this plant.
3. The count is **not** restricted to {1, 3} — at (0.5, 0.3) there are 5 with
   3 stable, i.e. the controller *added* a stable state, which is what CR
   does in Liu's model. Confirms §5.2(a) and is a warning: weak controller
   settings can make the landscape *worse*, not just less effective.

---

## Part 8 — Open questions

### Category A — resolvable by analysis once [Q0] is settled

- Full (θ, β, γ, K_sen, m) sweep: map where the closed loop has a unique
  stable equilibrium inside the sweet-spot box.
- Does the sharp-rectifier (QSS) reduction agree with the full 6-state
  system? Requires φ ≫ plant rates; check where it fails.
- Target B: does a two-sensor, two-module variant stabilise an unstable node?
  Needs a second sensed signal and therefore a redesigned comparator.
- Basins of attraction and escape probability under the Liu noise model
  (ε = 0.28 is in their archived code).

### Category B — need Christian

1. **[Q-actuation]** Additive production into the active pool, or modulation
   of the total pool? §6.3. Liu's own 2× Sir2 is pool-modulating; the brief
   and the 2019 paper are additive. They are not equivalent and the choice
   changes B, the Jacobian, and the achievable equilibrium set.
2. **[Q-nonref]** Is θ acceptable? §4.3. It is a rate constant, not a state
   setpoint, and his own 2019 design uses it — but it does implicitly encode
   a target level.
3. **[Q-TableII]** θ̂ = 6.0 > α̂ = 4.0 makes module 1 inert. §3.4. He is an
   author; this is probably a one-line answer.
4. **[Q0]** Saddle or unstable node? Determines whether one sensor or two.
   Needs the Li 2020 supplement.
