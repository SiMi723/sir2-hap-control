"""
Closed-loop models: plant + molecular sequestration controller.

Two systems live here.

  `Samaniego2019ClosedLoop`
      The ORIGINAL, exactly as published (CDC 2019, Eqs. 17-22). Implemented
      so that the architecture can be verified against the paper before any
      adaptation is attempted. Nothing in it is modified.

  `Sir2HapSequestrationControl`
      The PROPOSED adaptation to the Sir2-HAP network. Derived in
      docs/02_controller_derivation.md. This is a [PROPOSED DESIGN], not a
      published result, and the differences from the original are flagged in
      its docstring rather than buried.

Both expose `.f(x)`, `.jacobian(x)` and `.equilibrium_condition(...)` so the
same analysis code works on either.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from controller_modules import module_steady_state


# ===========================================================================
# PART 1 -- the published controller on the Gardner-Collins toggle
# ===========================================================================
@dataclass
class Samaniego2019ClosedLoop:
    """Cuba Samaniego, Delateur, Giordano & Franco, CDC 2019, Eqs. (17)-(22).

    State vector, in this order throughout:

        z = (y1, y2, u1, x1, u2, x2)

    Nondimensional dynamics, verbatim:

        dy1/dt = a1/(1 + y2^n) - y1 + b1*u1
        dy2/dt = a2/(1 + y1^n) - y2 + b2*u2
        du1/dt = a2/(1 + y1^n) - g1*u1*x1 - u1
        dx1/dt = th              - g1*u1*x1 - x1
        du2/dt = th              - g2*u2*x2 - u2
        dx2/dt = a2/(1 + y1^n) - g2*u2*x2 - x2

    where a1 = alpha_hat_1, a2 = alpha_hat_2, b_i = beta_hat_i,
    g_i = gamma_hat_i, th = theta_hat.

    SENSING. The controller reads the plant only through

        sigma(y1) = a2/(1 + y1^n),

    the output of the promoter that y1 represses. One sensor, one signal.
    Both modules and both outputs derive from it. This is the single most
    important structural fact about the design, and the one least likely to
    transfer unchanged to Sir2-HAP (see docs).

    ACTUATION. u1 adds to dy1/dt with gain b1; u2 adds to dy2/dt with gain
    b2. Both are ADDITIVE PRODUCTION terms, justified in the paper because
    U1, U2 are RNA species that are translated into the proteins Y1, Y2.
    """

    a1: float = 4.0        # alpha_hat_1 = alpha_1/(phi*kappa_1)
    a2: float = 4.0        # alpha_hat_2
    b1: float = 0.3013     # beta_hat_1  = beta_1/phi
    b2: float = 0.3013     # beta_hat_2
    g1: float = 18.9       # gamma_hat_1 = gamma_1*kappa/phi
    g2: float = 18.9       # gamma_hat_2
    th: float = 1.3788     # theta_hat   = theta/(phi*kappa)
    n: float = 2.0

    # -- sensed signal ----------------------------------------------------
    def sigma(self, y1):
        return self.a2 / (1.0 + y1 ** self.n)

    # -- full vector field -------------------------------------------------
    def f(self, z):
        y1, y2, u1, x1, u2, x2 = z
        s = self.sigma(y1)
        return np.array([
            self.a1 / (1.0 + y2 ** self.n) - y1 + self.b1 * u1,
            s - y2 + self.b2 * u2,
            s - self.g1 * u1 * x1 - u1,
            self.th - self.g1 * u1 * x1 - x1,
            self.th - self.g2 * u2 * x2 - u2,
            s - self.g2 * u2 * x2 - x2,
        ])

    def rhs(self, t, z):
        return self.f(z)

    # -- open-loop plant (controller removed) ------------------------------
    def plant_f(self, y):
        y1, y2 = y
        return np.array([self.a1 / (1.0 + y2 ** self.n) - y1,
                         self.a2 / (1.0 + y1 ** self.n) - y2])

    def plant_jacobian(self, y):
        y1, y2 = y
        f1 = self.a1 * self.n * y2 ** (self.n - 1) / (1.0 + y2 ** self.n) ** 2
        f2 = self.a2 * self.n * y1 ** (self.n - 1) / (1.0 + y1 ** self.n) ** 2
        return np.array([[-1.0, -f1], [-f2, -1.0]])

    # -- analytic Jacobian, matching the paper's matrix (30) ---------------
    def jacobian(self, z):
        y1, y2, u1, x1, u2, x2 = z
        n = self.n
        f1 = self.a1 * n * y2 ** (n - 1) / (1.0 + y2 ** n) ** 2
        f2 = self.a2 * n * y1 ** (n - 1) / (1.0 + y1 ** n) ** 2
        g1, g2, b1, b2 = self.g1, self.g2, self.b1, self.b2
        return np.array([
            [-1.0, -f1,  b1,          0.0,         0.0,         0.0],
            [-f2, -1.0,  0.0,         0.0,         b2,          0.0],
            [-f2,  0.0, -g1 * x1 - 1, -g1 * u1,    0.0,         0.0],
            [0.0,  0.0, -g1 * x1,     -g1 * u1 - 1, 0.0,        0.0],
            [0.0,  0.0,  0.0,          0.0,        -g2 * x2 - 1, -g2 * u2],
            [-f2,  0.0,  0.0,          0.0,        -g2 * x2,    -g2 * u2 - 1],
        ])

    # -- controller steady state as a function of y1 alone -----------------
    def controller_ss(self, y1):
        """(u1, x1, u2, x2) at steady state for a held y1.

        Derivation (this is the paper's, rewritten):
          module 1: production of U1 is sigma, of X1 is theta
          module 2: production of U2 is theta, of X2 is sigma
        Each is one call to the generic module solver.
        """
        s = self.sigma(y1)
        u1, x1 = module_steady_state(s, self.th, self.g1)
        u2, x2 = module_steady_state(self.th, s, self.g2)
        return u1, x1, u2, x2

    # -- equilibrium conditions in the (y1, y2) plane ----------------------
    def eq_condition_y1_nullcline(self, y1):
        """Paper's Eq. (26): y2 as a function of y1 along dy1/dt = 0.

            y1 = a1/(1 + y2^n) + b1*u1(y1)
        =>  y2 = [ a1/(y1 - b1*u1(y1)) - 1 ]^(1/n)

        Returns nan where the bracket is negative (no real y2 >= 0).
        """
        u1, _, _, _ = self.controller_ss(y1)
        d = y1 - self.b1 * u1
        if d <= 0:
            return np.nan
        inner = self.a1 / d - 1.0
        if inner < 0:
            return np.nan
        return inner ** (1.0 / self.n)

    def eq_condition_y2_nullcline(self, y1):
        """Paper's Eq. (27): y2 along dy2/dt = 0.

            y2 = a2/(1 + y1^n) + b2*u2(y1) = sigma(y1) + b2*u2(y1)
        """
        _, _, u2, _ = self.controller_ss(y1)
        return self.sigma(y1) + self.b2 * u2

    def equilibrium_residual(self, y1):
        """G(y1) = (26) - (27). Closed-loop equilibria are its roots.

        Both conditions depend on y1 ONLY, because the controller senses
        only y1. So the 6-D equilibrium problem collapses to one scalar
        equation -- which is why the paper can argue about the number of
        equilibria geometrically.
        """
        a = self.eq_condition_y1_nullcline(y1)
        if not np.isfinite(a):
            return np.nan
        return a - self.eq_condition_y2_nullcline(y1)

    def state_from_y1(self, y1):
        """Full 6-D equilibrium state from a root y1 of `equilibrium_residual`."""
        u1, x1, u2, x2 = self.controller_ss(y1)
        y2 = self.eq_condition_y2_nullcline(y1)
        return np.array([y1, y2, u1, x1, u2, x2])

    @property
    def threshold_y1(self):
        """y1 at which the controller switches channels.

        u1 is active when sigma(y1) > theta, i.e.

            a2/(1 + y1^n) > th   <=>   y1^n < (a2 - th)/th

        so the switchover is at y1 = K_c^(1/n) with K_c = (a2 - th)/th.
        The paper writes the condition as "y1 <= K_c", omitting the n-th
        root; for n = 2 and K_c near 1 the two nearly coincide, but they are
        not the same number in general.
        """
        Kc = (self.a2 - self.th) / self.th
        if Kc <= 0:
            return np.nan
        return Kc ** (1.0 / self.n)
