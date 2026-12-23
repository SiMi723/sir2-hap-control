"""
Molecular sequestration modules -- the building block of the Cuba Samaniego
et al. (CDC 2019) controller.

WHAT A SEQUESTRATION MODULE IS, AND WHY IT IS THE RIGHT PRIMITIVE
-----------------------------------------------------------------
A module holds two species U and X that irreversibly annihilate each other:

    (production)    -> U   at rate p_u        -> X   at rate p_x
    (sequestration) U + X --gamma-->  (waste)
    (dilution)      U ->              X ->          both at rate 1 (scaled)

Mass action, in the nondimensional time of the 2019 paper:

    du/dt = p_u - gamma*u*x - u
    dx/dt = p_x - gamma*u*x - x

Subtract:  d(u-x)/dt = (p_u - p_x) - (u - x).
The sequestration term CANCELS. So the *difference* u - x relaxes to exactly
p_u - p_x no matter how large gamma is, while the *individual* levels are
driven toward zero as gamma grows. Hence at steady state

    u - x  =  p_u - p_x        exactly, and
    u*x    =  (p_u - u)/gamma  ->  0   as gamma -> infinity,

so for large gamma whichever of u, x is in excess survives and the other is
titrated away:

    u_ss  ->  max(0, p_u - p_x)
    x_ss  ->  max(0, p_x - p_u)

**This is the whole trick.** The module computes a SIGNED difference of two
production fluxes and returns it SPLIT INTO TWO NON-NEGATIVE CHANNELS. That
is exactly what is needed in a cell, where no species can have negative
concentration and so no single species can encode a signed error.

The sharpness of the max(0, .) corner is set by gamma: finite gamma rounds
the corner over a width ~1/sqrt(gamma). "Ultrasensitivity" in the paper means
this corner being sharp.

Exact steady state (no approximation): eliminating x gives a quadratic in u,

    u^2 + (1/gamma + p_x - p_u) u - p_u/gamma = 0,

whose constant term is negative, so there is exactly ONE positive root. That
uniqueness is why the module is well behaved as a component.
"""

from __future__ import annotations

import numpy as np


def module_steady_state(p_u, p_x, gamma):
    """Exact steady state (u, x) of one sequestration module.

    Parameters
    ----------
    p_u, p_x : production rates of U and X (nondimensional)
    gamma    : sequestration rate constant

    Returns
    -------
    (u, x) at steady state. Always non-negative, always unique.
    """
    b = 1.0 / gamma + p_x - p_u
    c = -p_u / gamma
    u = 0.5 * (-b + np.sqrt(b * b - 4.0 * c))
    # x follows from its own balance, p_x = gamma*u*x + x
    x = p_x / (1.0 + gamma * u)
    return u, x


def module_steady_state_ideal(p_u, p_x):
    """Infinite-gamma limit: the ideal rectifier."""
    d = p_u - p_x
    return max(0.0, d), max(0.0, -d)


# ---------------------------------------------------------------------------
# The 2019 two-module controller, as a standalone input-output object
# ---------------------------------------------------------------------------
class ParallelSequestrationController:
    """Two parallel modules sharing ONE sensed signal and ONE threshold.

    Wiring, from Cuba Samaniego et al. 2019 Sec. III (their Eqs. 19-22):

        module 1:  U1 produced at  sigma   (the sensed signal)
                   X1 produced at  theta   (a constant rate)
                   output u1 drives species 1 of the plant

        module 2:  U2 produced at  theta
                   X2 produced at  sigma
                   output u2 drives species 2 of the plant

    Note the deliberate SWAP: the sensed signal feeds U in module 1 and X in
    module 2. By the rectifier property above, in the ideal limit

        u1 = max(0, sigma - theta)        active when sigma is ABOVE theta
        u2 = max(0, theta - sigma)        active when sigma is BELOW theta

    so exactly one channel is on at a time and the pair together encodes the
    signed quantity (sigma - theta) using only non-negative species.
    Identically, u1 - u2 = sigma - theta.

    The threshold lives in `theta`, a PRODUCTION RATE CONSTANT, and the
    comparison is between two fluxes -- not between a measured concentration
    and a stored setpoint. See docs/02_controller_derivation.md for why that
    distinction matters to the "non-reference" requirement.
    """

    def __init__(self, theta, gamma1, gamma2, beta1, beta2):
        self.theta = theta
        self.gamma1 = gamma1
        self.gamma2 = gamma2
        self.beta1 = beta1       # u1 -> plant species 1 gain
        self.beta2 = beta2       # u2 -> plant species 2 gain

    def outputs(self, sigma):
        """Steady-state (u1, u2) for a held sensed signal sigma."""
        u1, _ = module_steady_state(sigma, self.theta, self.gamma1)
        u2, _ = module_steady_state(self.theta, sigma, self.gamma2)
        return u1, u2

    def outputs_ideal(self, sigma):
        d = sigma - self.theta
        return max(0.0, d), max(0.0, -d)

    def control_effort(self, sigma):
        """beta1*u1 + beta2*u2 -- the total actuation the cell must supply."""
        u1, u2 = self.outputs(sigma)
        return self.beta1 * u1 + self.beta2 * u2
