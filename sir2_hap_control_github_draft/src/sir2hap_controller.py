"""
PROPOSED adaptation of the 2019 sequestration controller to the Sir2-HAP
network.

[PROPOSED DESIGN]. Nothing in this file is a published result. Every
modelling decision is justified in docs/02_controller_derivation.md, and the
ones that are genuinely open are marked [Q] there rather than quietly
resolved here.

SYMBOL CLASH WARNING
--------------------
Liu et al. use gamma_1, gamma_2 for the repression strengths INSIDE the
plant. The 2019 paper uses gamma_1, gamma_2 for the controller's
SEQUESTRATION rate constants. They are different quantities. In this file:

    rho_S, rho_H   plant repression strengths   (Liu's gamma_1, gamma_2)
    gam1, gam2     controller sequestration     (2019's gamma_hat_i)
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from controller_modules import module_steady_state


@dataclass
class Sir2HapSequestrationControl:
    """Two-module sequestration controller wrapped around the Liu et al. plant.

    State vector, in this order:   z = (S, H, u1, x1, u2, x2)

    PLANT (Liu et al. 2024 Eqs. 1-2; parameters from their Zenodo archive):

        dS/dt = (b1 + S^n1/(KS^n1 + S^n1)) * (Stot_eff - S)
                - (dS + rho_S*H)*S              [+ actuation]
        dH/dt = (b2 + H^n2/(KH^n2 + H^n2)) * (Htot_eff - H)
                - (dH + rho_H*S)*H              [+ actuation]

    SENSOR. The controller reads Sir2 through a promoter at the rDNA locus,
    which Sir2 silences, so the output DECREASES with S:

        sigma(S) = sig_max / (1 + (S/Ksen)^m)

    Zhou et al. 2023 built precisely this element (P_TDH3-HAP4 inserted at
    the rDNA locus, silenced by Sir2; their Fig. 1D), so the sensor is not
    hypothetical. The alternative, a HAP-responsive promoter such as P_CYC1
    (also used by Zhou), INCREASES with H and needs the two modules swapped;
    it is available as sensor='hap'.

    CONTROLLER (2019 architecture, two parallel sequestration modules):

        du1/dt = sigma - gam1*u1*x1 - phi*u1
        dx1/dt = theta - gam1*u1*x1 - phi*x1
        du2/dt = theta - gam2*u2*x2 - phi*u2
        dx2/dt = sigma - gam2*u2*x2 - phi*x2

    In the sharp-rectifier limit, u1 -> max(0, sigma-theta)/phi and
    u2 -> max(0, theta-sigma)/phi.

    ACTUATION -- two readings, both implemented, NOT equivalent:

      'additive'  (default; the project brief's `Bu` form, and the 2019 form)
            dS/dt += bS*u1 ;  dH/dt += bH*u2
          i.e. controller RNA is translated into Sir2/Hap4 that is already
          in the ACTIVE pool.

      'pool'      (more faithful to Liu's own semantics)
            Stot_eff = Stot*(1 + bS*u1) ;  Htot_eff = Htot*(1 + bH*u2)
          i.e. new protein joins the TOTAL pool and is then activated by the
          network's own machinery. This is the form Liu et al. use for
          2x Sir2 (Stot -> 1.2*Stot), so it has a published calibration
          point: bS*u1 = 0.2 reproduces their 2x Sir2 strain.

    SIGN CHECK with the rDNA sensor:
        S too LOW  -> weak silencing -> sigma HIGH -> u1 > 0 -> more Sir2;
                      S rises.                                     [direct]
        S too HIGH -> strong silencing -> sigma LOW -> u2 > 0 -> more Hap4
                      -> HAP raises Sir2's inactivation rate -> S falls.
                                                             [via the plant]
    Both channels oppose the deviation; one acts directly, the other borrows
    the plant's own mutual inhibition. That is the 2019 mechanism intact.
    """

    # ---- plant (Liu et al. 2024, 2 % glucose) ---------------------------
    b1: float = 0.01
    b2: float = 0.01
    KS: float = 0.52
    KH: float = 0.62
    n1: float = 3.0
    n2: float = 3.0
    dS: float = 0.1
    dH: float = 0.3
    rho_S: float = 1.0
    rho_H: float = 1.0
    Stot: float = 1.58
    Htot: float = 1.879

    # ---- sensor ---------------------------------------------------------
    sensor: str = "sir2_rdna"
    sig_max: float = 1.0
    Ksen: float = 0.49
    m: float = 2.0

    # ---- controller -----------------------------------------------------
    theta: float = 0.5
    gam1: float = 100.0
    gam2: float = 100.0
    phi: float = 1.0
    bS: float = 1.0
    bH: float = 1.0

    actuation: str = "additive"
    controller_on: bool = True

    # ================= sensor ============================================
    def sense(self, S, H):
        if self.sensor == "sir2_rdna":
            return self.sig_max / (1.0 + (S / self.Ksen) ** self.m)
        if self.sensor == "hap":
            r = (H / self.Ksen) ** self.m
            return self.sig_max * r / (1.0 + r)
        raise ValueError("unknown sensor " + repr(self.sensor))

    def dsense(self, S, H):
        """(dsigma/dS, dsigma/dH)."""
        if self.sensor == "sir2_rdna":
            r = (S / self.Ksen) ** self.m
            return (-self.sig_max * self.m * r / (S * (1.0 + r) ** 2), 0.0)
        r = (H / self.Ksen) ** self.m
        return (0.0, self.sig_max * self.m * r / (H * (1.0 + r) ** 2))

    # ================= plant with actuation ==============================
    def _totals(self, u1, u2):
        if not self.controller_on or self.actuation != "pool":
            return self.Stot, self.Htot
        return (self.Stot * (1.0 + self.bS * u1),
                self.Htot * (1.0 + self.bH * u2))

    def _additive(self, u1, u2):
        if not self.controller_on or self.actuation != "additive":
            return 0.0, 0.0
        return self.bS * u1, self.bH * u2

    def _activation(self, S, H):
        actS = self.b1 + S ** self.n1 / (self.KS ** self.n1 + S ** self.n1)
        actH = self.b2 + H ** self.n2 / (self.KH ** self.n2 + H ** self.n2)
        return actS, actH

    def f(self, z):
        S, H, u1, x1, u2, x2 = z
        Stot, Htot = self._totals(u1, u2)
        aS, aH = self._additive(u1, u2)
        actS, actH = self._activation(S, H)

        dSdt = actS * (Stot - S) - (self.dS + self.rho_S * H) * S + aS
        dHdt = actH * (Htot - H) - (self.dH + self.rho_H * S) * H + aH

        if not self.controller_on:
            return np.array([dSdt, dHdt, 0.0, 0.0, 0.0, 0.0])

        sig = self.sense(S, H)
        return np.array([
            dSdt,
            dHdt,
            sig - self.gam1 * u1 * x1 - self.phi * u1,
            self.theta - self.gam1 * u1 * x1 - self.phi * x1,
            self.theta - self.gam2 * u2 * x2 - self.phi * u2,
            sig - self.gam2 * u2 * x2 - self.phi * x2,
        ])

    def rhs(self, t, z):
        return self.f(z)

    # ================= analytic Jacobian =================================
    def jacobian(self, z):
        """Exact 6x6 Jacobian, hand-derived. FD-checked in the run script.

        Block structure, state order (S, H, u1, x1, u2, x2):

            | P_SS  P_SH | dS_du1    0       0      0    |
            | P_HS  P_HH |   0       0     dH_du2   0    |
            |------------+-------------------------------|
            |  sS    sH  | -g1x1-phi -g1u1    0      0   |
            |   0     0  | -g1x1   -g1u1-phi  0      0   |
            |   0     0  |   0       0    -g2x2-phi -g2u2|
            |  sS    sH  |   0       0    -g2x2  -g2u2-phi|

        Two features worth naming, because they are what makes the closed
        loop work:
          * the (3,1) and (6,1) entries, sS = dsigma/dS, are the ONLY path
            by which the plant talks to the controller. If sS = 0 the loop
            is open regardless of the gains.
          * the controller block is lower-block-triangular in (u1,x1) vs
            (u2,x2): the two modules do not interact except through the
            plant. That is what makes them "parallel".
        """
        S, H, u1, x1, u2, x2 = z
        Stot, Htot = self._totals(u1, u2)
        actS, actH = self._activation(S, H)

        KSn, KHn = self.KS ** self.n1, self.KH ** self.n2
        dactS = self.n1 * KSn * S ** (self.n1 - 1) / (KSn + S ** self.n1) ** 2
        dactH = self.n2 * KHn * H ** (self.n2 - 1) / (KHn + H ** self.n2) ** 2

        P_SS = dactS * (Stot - S) - actS - (self.dS + self.rho_S * H)
        P_SH = -self.rho_S * S
        P_HS = -self.rho_H * H
        P_HH = dactH * (Htot - H) - actH - (self.dH + self.rho_H * S)

        if not self.controller_on:
            J = np.zeros((6, 6))
            J[0, 0], J[0, 1] = P_SS, P_SH
            J[1, 0], J[1, 1] = P_HS, P_HH
            return J

        if self.actuation == "additive":
            dS_du1, dH_du2 = self.bS, self.bH
        else:
            dS_du1 = actS * self.Stot * self.bS
            dH_du2 = actH * self.Htot * self.bH

        sS, sH = self.dsense(S, H)
        g1, g2, phi = self.gam1, self.gam2, self.phi

        J = np.zeros((6, 6))
        J[0, 0], J[0, 1], J[0, 2] = P_SS, P_SH, dS_du1
        J[1, 0], J[1, 1], J[1, 4] = P_HS, P_HH, dH_du2
        J[2, 0], J[2, 1], J[2, 2], J[2, 3] = sS, sH, -g1 * x1 - phi, -g1 * u1
        J[3, 2], J[3, 3] = -g1 * x1, -g1 * u1 - phi
        J[4, 4], J[4, 5] = -g2 * x2 - phi, -g2 * u2
        J[5, 0], J[5, 1], J[5, 4], J[5, 5] = sS, sH, -g2 * x2, -g2 * u2 - phi
        return J

    # ================= plant alone, for screening ========================
    def plant_f(self, y):
        S, H = y
        actS, actH = self._activation(S, H)
        return np.array([
            actS * (self.Stot - S) - (self.dS + self.rho_S * H) * S,
            actH * (self.Htot - H) - (self.dH + self.rho_H * S) * H])

    def plant_jacobian(self, y):
        saved = self.controller_on
        self.controller_on = False
        J = self.jacobian(np.array([y[0], y[1], 0.0, 0.0, 0.0, 0.0]))[:2, :2]
        self.controller_on = saved
        return J

    def B_matrix(self, y):
        """d(plant rhs)/du at operating point y, columns ordered (u1, u2)."""
        S, H = y
        if self.actuation == "additive":
            return np.array([[self.bS, 0.0], [0.0, self.bH]])
        actS, actH = self._activation(S, H)
        return np.array([[actS * self.Stot * self.bS, 0.0],
                         [0.0, actH * self.Htot * self.bH]])

    def C_matrix(self, y):
        """dsigma/d(S,H) at operating point y -- a 1x2 row: ONE sensor."""
        sS, sH = self.dsense(y[0], y[1])
        return np.array([[sS, sH]])

    # ================= controller steady state ============================
    def controller_ss(self, sig):
        """(u1, x1, u2, x2) at steady state for a held sensed value sig."""
        u1, x1 = module_steady_state(sig / self.phi, self.theta / self.phi,
                                     self.gam1 / self.phi)
        u2, x2 = module_steady_state(self.theta / self.phi, sig / self.phi,
                                     self.gam2 / self.phi)
        return u1, x1, u2, x2

    # ================= closed-loop equilibrium condition ==================
    def closed_loop_plant_rhs(self, y):
        """Plant rhs with the controller AT ITS STEADY STATE for this y.

        Valid when the controller is fast relative to the plant
        (quasi-steady-state reduction). Lets the 6-D equilibrium problem be
        posed in the 2-D plant plane, which is where the geometry is
        readable. Full 6-D equilibria are then polished from these.
        """
        S, H = y
        sig = self.sense(S, H)
        u1, x1, u2, x2 = self.controller_ss(sig)
        return self.f(np.array([S, H, u1, x1, u2, x2]))[:2]

    def full_state_from_plant(self, y):
        sig = self.sense(y[0], y[1])
        u1, x1, u2, x2 = self.controller_ss(sig)
        return np.array([y[0], y[1], u1, x1, u2, x2])
