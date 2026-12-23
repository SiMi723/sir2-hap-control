"""
Native (uncontrolled) Sir2-HAP network models.

Three DISTINCT models live here. They are deliberately not merged.

    ZhouToggle      Zhou et al. 2023, Science 380, Fig. 1B.
                    The native Sir2-HAP toggle. Fully specified: every
                    parameter is transcribed from the authors' MATLAB file
                    `toggle_switch_phase.m`. This is the only Sir2-HAP model
                    in our source set we can reproduce without assumptions.

    LiuSir2Hap      Liu et al. 2024, Cell Systems 15, Eqs. 1-4.
                    Structurally published, numerically NOT: Table S1 is not
                    in our source set. The class therefore REFUSES to run
                    without an explicit parameter dict. It does not carry
                    defaults, because any default would be invented.

    ZhouOscillator  Zhou et al. 2023, Fig. 1C. The REWIRED circuit, a delayed
                    negative-feedback loop. A different network from the
                    native toggle; benchmark only.

State variable convention used throughout this package:
    S = Sir2 activity / abundance   (AU)
    H = HAP activity / abundance    (AU)
and the state vector is ALWAYS ordered (S, H). Published phase planes differ
in which species they put on the x-axis -- Li 2020 and Zhou 2023 plot HAP on
x, Liu 2024 plots Sir2 on x -- so plotting code must be explicit, but the
model code is not.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, asdict

import numpy as np
import yaml

_CONFIG = os.path.join(os.path.dirname(__file__), "..", "config", "parameters.yaml")


def load_config(path: str = _CONFIG) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


# ---------------------------------------------------------------------------
# Zhou et al. 2023 -- native toggle switch
# ---------------------------------------------------------------------------
@dataclass
class ZhouToggle:
    """Native Sir2-HAP toggle switch, Zhou et al. 2023 (Science 380), Fig. 1B.

    Transcribed from `toggle_switch_phase.m`, lines 5-36. The governing
    equations, exactly as the authors implement them:

        nS(H) = (q1 * H^n4 + KM_HonS^n4) / (H^n4 + KM_HonS^n4)
        nH(S) = (q2 * S^n4 + KM_SonH^n4) / (S^n4 + KM_SonH^n4)

        dS/dt = kS * nS(H) * S^n3/(S^n3 + Kpos_S^n3) * (Total - S)
                + kS0 - dS * S

        dH/dt = kH * nH(S) * H^n3/(H^n3 + Kpos_H^n3)
                + kH0 - dH * H

    Two structural asymmetries are the authors' own and are preserved here:

      1. The Sir2 equation carries a finite-pool factor (Total - S); the HAP
         equation does not. Sir2 is therefore bounded by `Total` by
         construction, HAP only by the balance of production and decay.
      2. q1 = 0.35 and q2 = 0.95, so HAP inhibits Sir2 strongly (down to 35%
         of maximal production) while Sir2 inhibits HAP only weakly (95%).
         The mutual inhibition is markedly asymmetric.

    `nS` and `nH` multiply the *production* term. This is Hill-type
    repression of synthesis -- structurally DIFFERENT from Liu et al. 2024,
    where the antagonist instead raises the inactivation rate. See
    `LiuSir2Hap`.
    """

    k_sir_prod: float = 42.0
    k_sir_deg: float = 0.015
    k_sir_prod_base: float = 0.7
    KM_HonS: float = 400.0
    KM_pos2: float = 4180.0
    Total: float = 1200.0

    k_hap_prod: float = 80.0
    k_hap_deg: float = 0.08
    k_hap_prod_base: float = 3.0
    KM_SonH: float = 328.0
    KM_pos: float = 450.0

    n3: float = 4.0
    n4: float = 2.0
    neg_strength1: float = 0.35
    neg_strength2: float = 0.95

    # --- control inputs (zero = open loop) --------------------------------
    # Additive production of Sir2 and HAP supplied by an external actuator.
    # Stage I/II run with u_S = u_H = 0. They exist so that the identical
    # vector field is used open-loop and closed-loop, with no code fork.
    u_S: float = 0.0
    u_H: float = 0.0

    # -- regulatory functions ---------------------------------------------
    def neg_fac_on_sir2(self, H):
        """Fractional Sir2 production remaining at HAP level H. Range (q1, 1]."""
        Hn = np.power(H, self.n4)
        Kn = self.KM_HonS ** self.n4
        return (self.neg_strength1 * Hn + Kn) / (Hn + Kn)

    def neg_fac_on_hap(self, S):
        """Fractional HAP production remaining at Sir2 level S. Range (q2, 1]."""
        Sn = np.power(S, self.n4)
        Kn = self.KM_SonH ** self.n4
        return (self.neg_strength2 * Sn + Kn) / (Sn + Kn)

    def auto_sir2(self, S):
        """Sir2 positive autoregulation, Hill activation."""
        Sn = np.power(S, self.n3)
        return Sn / (Sn + self.KM_pos2 ** self.n3)

    def auto_hap(self, H):
        """HAP positive autoregulation, Hill activation."""
        Hn = np.power(H, self.n3)
        return Hn / (Hn + self.KM_pos ** self.n3)

    # -- vector field ------------------------------------------------------
    def dS(self, S, H):
        return (self.k_sir_prod * self.neg_fac_on_sir2(H) * self.auto_sir2(S)
                * (self.Total - S)
                + self.k_sir_prod_base - self.k_sir_deg * S + self.u_S)

    def dH(self, S, H):
        return (self.k_hap_prod * self.neg_fac_on_hap(S) * self.auto_hap(H)
                + self.k_hap_prod_base - self.k_hap_deg * H + self.u_H)

    def f(self, x):
        """Vector field, state ordered (S, H)."""
        S, H = x
        return np.array([self.dS(S, H), self.dH(S, H)])

    def rhs(self, t, x):
        """solve_ivp signature."""
        return self.f(x)

    # -- nullclines, solved the authors' way -------------------------------
    def sir2_nullcline_roots(self, H):
        """All roots S of dS/dt = 0 at fixed H.

        Clearing the denominator of the Hill term turns dS/dt = 0 into a
        quintic in S. This reproduces `roots([...])` on line 64 of
        toggle_switch_phase.m exactly:

            (-kS*nS - dS) S^5 + (kS*nS*Total + kS0) S^4 + 0 S^3 + 0 S^2
            + (-dS*Kpos_S^4) S + kS0*Kpos_S^4 = 0

        (valid for n3 = 4, which is what the published file uses).
        """
        if self.n3 != 4:
            raise ValueError("closed-form nullcline is written for n3 = 4")
        nf = self.neg_fac_on_sir2(H)
        K4 = self.KM_pos2 ** 4
        coeffs = [-(self.k_sir_prod * nf) - self.k_sir_deg,
                  self.k_sir_prod * nf * self.Total + self.k_sir_prod_base,
                  0.0, 0.0,
                  -self.k_sir_deg * K4,
                  self.k_sir_prod_base * K4]
        return np.roots(coeffs)

    def hap_nullcline_roots(self, S):
        """All roots H of dH/dt = 0 at fixed S. Reproduces line 83 of the .m."""
        if self.n3 != 4:
            raise ValueError("closed-form nullcline is written for n3 = 4")
        nf = self.neg_fac_on_hap(S)
        K4 = self.KM_pos ** 4
        coeffs = [-self.k_hap_deg,
                  self.k_hap_prod_base + self.k_hap_prod * nf,
                  0.0, 0.0,
                  -self.k_hap_deg * K4,
                  self.k_hap_prod_base * K4]
        return np.roots(coeffs)

    # -- analytic Jacobian -------------------------------------------------
    def jacobian(self, x):
        """Exact analytic Jacobian J = d(f_S, f_H)/d(S, H), state order (S, H).

        Derived by hand and checked against a central finite difference in
        `stability_analysis.check_jacobian`.
        """
        S, H = x
        n3, n4 = self.n3, self.n4

        # --- d(dS)/dS
        Sn = S ** n3
        Kp = self.KM_pos2 ** n3
        g = Sn / (Sn + Kp)                      # autoregulation
        dg = n3 * Kp * S ** (n3 - 1) / (Sn + Kp) ** 2
        nS = self.neg_fac_on_sir2(H)
        dSdS = self.k_sir_prod * nS * (dg * (self.Total - S) - g) - self.k_sir_deg

        # --- d(dS)/dH
        Hn4 = H ** n4
        Kh = self.KM_HonS ** n4
        # nS = (q1 H^n + K^n)/(H^n + K^n);  dnS/dH = n H^(n-1) K^n (q1 - 1)/(H^n+K^n)^2
        dnS = (n4 * H ** (n4 - 1) * Kh * (self.neg_strength1 - 1.0)
               / (Hn4 + Kh) ** 2)
        dSdH = self.k_sir_prod * dnS * g * (self.Total - S)

        # --- d(dH)/dS
        Sn4 = S ** n4
        Ks = self.KM_SonH ** n4
        dnH = (n4 * S ** (n4 - 1) * Ks * (self.neg_strength2 - 1.0)
               / (Sn4 + Ks) ** 2)
        Hn = H ** n3
        Kq = self.KM_pos ** n3
        h = Hn / (Hn + Kq)
        dHdS = self.k_hap_prod * dnH * h

        # --- d(dH)/dH
        dh = n3 * Kq * H ** (n3 - 1) / (Hn + Kq) ** 2
        nH = self.neg_fac_on_hap(S)
        dHdH = self.k_hap_prod * nH * dh - self.k_hap_deg

        return np.array([[dSdS, dSdH],
                         [dHdS, dHdH]])

    def as_dict(self):
        return asdict(self)


# ---------------------------------------------------------------------------
# Liu et al. 2024 -- structure only
# ---------------------------------------------------------------------------
_LIU_REQUIRED = ("beta_1", "beta_2", "K_S", "K_H", "n_1", "n_2",
                 "d_S", "d_H", "gamma_1", "gamma_2", "S_total", "H_total")


class MissingParameterError(RuntimeError):
    """Raised when a model is asked to run with parameters we do not hold."""


@dataclass
class LiuSir2Hap:
    """Sir2-HAP model of Liu et al. 2024, Cell Systems 15, Equations 1-2.

        dS/dt = (b1 + S^n1/(K_S^n1 + S^n1)) * (S_total(D) - S) - (d_S + g1*H)*S
        dH/dt = (b2 + H^n2/(K_H^n2 + H^n2)) * (H_total(D) - H) - (d_H + g2*S)*H

    Read the structure carefully, because it differs from `ZhouToggle` in a
    way that matters for where an actuator can enter:

      * S and H are the ACTIVE pools. (S_total - S) is the inactive reserve.
        Production is really activation: conversion of inactive to active.
      * Mutual inhibition enters the REMOVAL term, (d_S + g1*H)*S, not the
        production term. HAP accelerates Sir2 inactivation; it does not
        repress Sir2 synthesis.
      * Both equations carry the finite-pool factor. ZhouToggle carries it
        only on Sir2.
      * Caloric restriction acts by moving S_total and H_total (Eqs. 3-4),
        i.e. it is a PARAMETER change, not an additive input.

    The last point is the one that bears on controller design: in this model
    "expressing more Sir2" is most naturally k * S_total, which is what Liu
    et al. do for 2x Sir2 (STAR Methods, k = 1.2), NOT an additive +u term.

    Parameter values are NOT in the paper (they are in Table S1). They are
    recovered verbatim from the authors' archived code,
    doi:10.5281/zenodo.11090009, file `H_S_glucose_switch_v2.py`,
    function `gly_ode` (lines 50-57):

        dSdt = 0.01*(St-S) + S**3/(0.52**3+S**3)*(St-S) - (0.1+H)*S
        dHdt = 0.01*(Ht-H) + H**3/(0.62**3+H**3)*(Ht-H) - (0.3+gamma2*S)*H

    which is exactly published Eq. 1-2 with b1 = b2 = 0.01, K_S = 0.52,
    K_H = 0.62, n1 = n2 = 3, d_S = 0.1, d_H = 0.3, g1 = g2 = 1.

    The defaults below are those values, so the class is now runnable. The
    `_require` guard is kept: it still fires if a caller blanks a field.
    """

    beta_1: float = 0.01
    beta_2: float = 0.01
    K_S: float = 0.52
    K_H: float = 0.62
    n_1: float = 3.0
    n_2: float = 3.0
    d_S: float = 0.1
    d_H: float = 0.3
    gamma_1: float = 1.0
    gamma_2: float = 1.0
    S_total: float = None     # set from glucose via `from_glucose`
    H_total: float = None

    # --- additive actuator inputs (zero = open loop) ----------------------
    u_S: float = 0.0
    u_H: float = 0.0

    @staticmethod
    def totals_from_glucose(D):
        """S_total(D), H_total(D) -- published Eqs. 3-4.

        Coefficients verbatim from `piecewise_glucose`, lines 147-152 of the
        archived code:

            St = 0.03**3/(0.03**3+D**3)*0.0515 - 0.02036*D + 1.6207
            Ht = 0.04**3/(0.04**3+D**3)*0.126  - 0.06*D    + 1.999

        D is glucose in percent (2.0 = standard 2 % medium, 0.1 = optimal CR,
        0.02 = severe restriction). Note the linear coefficients are
        NEGATIVE, whereas published Eq. 3-4 are written "+ k*D"; the sign
        lives in the fitted value.
        """
        St = 0.03 ** 3 / (0.03 ** 3 + D ** 3) * 0.0515 - 0.02036 * D + 1.6207
        Ht = 0.04 ** 3 / (0.04 ** 3 + D ** 3) * 0.126 - 0.06 * D + 1.999
        return St, Ht

    @classmethod
    def from_glucose(cls, D, sir2_fold=1.0, gamma_2=None, **kw):
        """Build the model at a glucose level D.

        `sir2_fold` is Liu et al.'s kappa: 1.0 for WT, 1.2 for the "2x Sir2"
        strain (STAR Methods p. e5, and `piecewise_glucose_s` line 193).
        When modelling 2x Sir2 the authors ALSO lower gamma_2 to 0.6, on the
        argument that extra Sir2 competes for NAD+ and so inhibits HAP less
        per molecule. Pass gamma_2 = 0.6 explicitly; it is not applied
        automatically, because the two changes are logically separate and
        the project needs to be able to vary them independently.
        """
        St, Ht = cls.totals_from_glucose(D)
        obj = cls(S_total=sir2_fold * St, H_total=Ht, **kw)
        if gamma_2 is not None:
            obj.gamma_2 = gamma_2
        return obj

    def _require(self):
        missing = [k for k in _LIU_REQUIRED if getattr(self, k) is None]
        if missing:
            raise MissingParameterError(
                "Liu et al. 2024 parameters not available in our source set: "
                + ", ".join(missing)
                + ".\nThey are published in Table S1 of Cell Systems 15:738-752, "
                  "and the model code is archived at doi:10.5281/zenodo.11090009. "
                  "Supply them explicitly; this class will not guess."
            )

    def dS(self, S, H):
        self._require()
        act = self.beta_1 + S ** self.n_1 / (self.K_S ** self.n_1 + S ** self.n_1)
        return act * (self.S_total - S) - (self.d_S + self.gamma_1 * H) * S + self.u_S

    def dH(self, S, H):
        self._require()
        act = self.beta_2 + H ** self.n_2 / (self.K_H ** self.n_2 + H ** self.n_2)
        return act * (self.H_total - H) - (self.d_H + self.gamma_2 * S) * H + self.u_H

    def f(self, x):
        S, H = x
        return np.array([self.dS(S, H), self.dH(S, H)])

    def rhs(self, t, x):
        return self.f(x)

    def jacobian(self, x):
        """Exact analytic Jacobian, state order (S, H).

        Cross-checked against central differences in
        `stability_analysis.check_jacobian`.
        """
        self._require()
        S, H = x
        n1, n2 = self.n_1, self.n_2

        Sn, Ks = S ** n1, self.K_S ** n1
        act_S = self.beta_1 + Sn / (Ks + Sn)
        dact_S = n1 * Ks * S ** (n1 - 1) / (Ks + Sn) ** 2
        dSdS = dact_S * (self.S_total - S) - act_S - (self.d_S + self.gamma_1 * H)
        dSdH = -self.gamma_1 * S

        Hn, Kh = H ** n2, self.K_H ** n2
        act_H = self.beta_2 + Hn / (Kh + Hn)
        dact_H = n2 * Kh * H ** (n2 - 1) / (Kh + Hn) ** 2
        dHdH = dact_H * (self.H_total - H) - act_H - (self.d_H + self.gamma_2 * S)
        dHdS = -self.gamma_2 * H

        return np.array([[dSdS, dSdH],
                         [dHdS, dHdH]])

    def in_sweet_spot(self, x, lo=0.15, hi=0.70):
        """Liu et al.'s operational test for the 'longevity fixed point'
        (STAR Methods, 'Bifurcation analysis'): the point lies within
        15 %-70 % of the Sir2 and HAP total amounts. Stability is checked
        separately."""
        S, H = x
        fS, fH = S / self.S_total, H / self.H_total
        return (lo <= fS <= hi) and (lo <= fH <= hi), (fS, fH)


# ---------------------------------------------------------------------------
# Zhou et al. 2023 -- rewired delayed oscillator (benchmark, NOT the process)
# ---------------------------------------------------------------------------
@dataclass
class ZhouOscillatorDDE:
    """Rewired Sir2-HAP circuit of Zhou et al. 2023, Fig. 1C.

    From `oscillator_dde_phase.m`, lines 79-95, with K = beta/dm:

        dH/dt = K*ah0 + K*ah * Ks^n2/(Ks^n2 + S(t-tau2)^n2) - dh*H
        dS/dt = K*as0 + K*as * H(t-tau1)^n1/(Kh^n1 + H(t-tau1)^n1) - ds*S

    tau1 = 1 h, tau2 = 2 h (`lags = [1 2]` on line 3).

    This is a DIFFERENT TOPOLOGY from the native toggle. HAP now ACTIVATES
    Sir2 (P_CYC1 driving SIR2), Sir2 still represses HAP, and neither species
    self-activates. The loop sign is therefore negative, and with delay it
    oscillates. Do not compare its parameters to the toggle's: they are not
    the same model and share no symbols by design.
    """

    as_: float = 30.5
    ah: float = 183.0
    ah0: float = 0.1
    as0: float = 0.1
    beta: float = 4.6
    dm: float = 0.3
    dh: float = 3.8
    ds: float = 0.2
    Kh: float = 326.0
    Ks: float = 185.0
    n1: float = 3.0
    n2: float = 4.8
    tau_H_on_S: float = 1.0
    tau_S_on_H: float = 2.0

    @property
    def K(self):
        return self.beta / self.dm

    def f_delayed(self, S, H, S_lag, H_lag):
        """Vector field. S_lag = S(t - tau_S_on_H), H_lag = H(t - tau_H_on_S)."""
        K = self.K
        dH = (K * self.ah0
              + K * self.ah * self.Ks ** self.n2 / (self.Ks ** self.n2 + S_lag ** self.n2)
              - self.dh * H)
        dS = (K * self.as0
              + K * self.as_ * H_lag ** self.n1 / (self.Kh ** self.n1 + H_lag ** self.n1)
              - self.ds * S)
        return np.array([dS, dH])

    def f_nodelay(self, x):
        """Same circuit with both delays set to zero (used to show that the
        delay, not the topology alone, is what produces the limit cycle)."""
        S, H = x
        return self.f_delayed(S, H, S, H)
