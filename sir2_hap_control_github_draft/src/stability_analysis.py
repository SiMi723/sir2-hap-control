"""
Local stability of equilibria: Jacobian, eigenvalues, classification.

Why this file bothers with a finite-difference cross-check
----------------------------------------------------------
A hand-derived Jacobian is the single easiest place in this project to make
a silent sign error, and a sign error there turns a saddle into a stable node
with no visible symptom. `check_jacobian` compares the analytic Jacobian
against a central difference at the same point and reports the relative
discrepancy. Run it at every equilibrium before trusting any eigenvalue.
"""

from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------------------
def numerical_jacobian(f, x, rel_step=1e-6):
    """Central-difference Jacobian of f: R^n -> R^n at x."""
    x = np.asarray(x, dtype=float)
    n = x.size
    J = np.zeros((n, n))
    for j in range(n):
        h = rel_step * max(abs(x[j]), 1.0)
        xp, xm = x.copy(), x.copy()
        xp[j] += h
        xm[j] -= h
        J[:, j] = (f(xp) - f(xm)) / (2.0 * h)
    return J


def check_jacobian(model, x, rel_step=1e-6):
    """Compare model.jacobian(x) with a central difference.

    Returns (J_analytic, J_numeric, max_relative_error).
    """
    Ja = model.jacobian(x)
    Jn = numerical_jacobian(model.f, x, rel_step)
    denom = np.maximum(np.abs(Ja), np.abs(Jn))
    denom[denom == 0.0] = 1.0
    return Ja, Jn, float(np.max(np.abs(Ja - Jn) / denom))


# ---------------------------------------------------------------------------
def classify_planar(eigs, zero_tol=1e-9):
    """Classify a planar equilibrium from its two eigenvalues.

    The vocabulary matters for this project, so it is spelled out:

      stable node        both eigenvalues real and negative. Perturbations
                         decay monotonically. A "well" on the landscape.
      unstable node      both real and positive. Repels in every direction.
      saddle             real, opposite signs. Attracts along one direction
                         (the stable manifold) and repels along the other.
                         This is the separatrix-forming point that sits
                         between two wells -- and the kind of point a
                         stabilising controller is usually aimed at.
      stable spiral      complex pair, negative real part. Decaying
                         oscillation.
      unstable spiral    complex pair, positive real part. Growing
                         oscillation; typically encircled by a limit cycle.
      centre / non-hyperbolic
                         a zero real part. Linearisation does NOT settle
                         stability; say so rather than guessing.
    """
    lam = np.asarray(eigs)
    re = lam.real
    im = lam.imag
    complex_pair = np.any(np.abs(im) > zero_tol)

    if np.any(np.abs(re) <= zero_tol):
        return "non-hyperbolic (linearisation inconclusive)"

    if complex_pair:
        return "stable spiral" if np.all(re < 0) else "unstable spiral"

    if np.all(re < 0):
        return "stable node"
    if np.all(re > 0):
        return "unstable node"
    return "saddle"


def analyse_equilibrium(model, x, use_analytic=True):
    """Full local analysis at one equilibrium.

    Returns a dict with the Jacobian, eigenvalues, eigenvectors, the
    classification, the residual of the equilibrium condition, and (when an
    analytic Jacobian exists) the finite-difference agreement.
    """
    x = np.asarray(x, dtype=float)
    out = {"x": x, "residual": float(np.max(np.abs(model.f(x))))}

    if use_analytic and hasattr(model, "jacobian"):
        Ja, Jn, err = check_jacobian(model, x)
        J = Ja
        out["jacobian_fd_rel_error"] = err
        out["jacobian_numeric"] = Jn
    else:
        J = numerical_jacobian(model.f, x)
        out["jacobian_fd_rel_error"] = None

    eigs, vecs = np.linalg.eig(J)
    order = np.argsort(-eigs.real)          # most unstable first
    eigs, vecs = eigs[order], vecs[:, order]

    out["jacobian"] = J
    out["eigenvalues"] = eigs
    out["eigenvectors"] = vecs
    out["trace"] = float(np.trace(J))
    out["det"] = float(np.linalg.det(J))
    out["classification"] = classify_planar(eigs)
    out["stable"] = bool(np.all(eigs.real < 0))
    # Slowest decaying / fastest growing mode sets the local timescale.
    out["dominant_eig"] = eigs[0]
    return out


def unstable_subspace(result, zero_tol=1e-9):
    """Eigenvectors spanning the unstable subspace at an equilibrium.

    For a saddle this is the one direction along which the system runs away
    -- the direction a controller must be able to influence. Returned as a
    list of (eigenvalue, unit eigenvector) pairs.
    """
    pairs = []
    for lam, v in zip(result["eigenvalues"], result["eigenvectors"].T):
        if lam.real > zero_tol:
            v = np.real_if_close(v)
            pairs.append((lam, np.real(v) / np.linalg.norm(np.real(v))))
    return pairs
