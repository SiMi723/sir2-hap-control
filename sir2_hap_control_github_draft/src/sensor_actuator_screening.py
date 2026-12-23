"""
Linear screening of sensor/actuator choices, BEFORE committing to a
mass-action controller.

Why do this at all, given that the professor ruled out reference tracking?
Because stabilizability and detectability are NECESSARY conditions for ANY
feedback law -- linear, nonlinear, molecular, reference-based or not. They
depend only on (A, B, C) at the operating point, not on the controller. If
the unstable subspace is not reachable from the actuators, or not visible in
the sensors, no amount of sequestration chemistry will fix it, and we should
find that out in one line of linear algebra rather than after deriving a
twelve-state model.

This is the part of the project brief's linear framework that survives the
professor's instruction: not `u = u* - K(y - y*)` as a design, but
`(A, B, C)` as a screen.

Definitions used here, all at a chosen operating point x0:

    A = df/dx |x0        plant Jacobian
    B                    actuator matrix: which states the controller can
                         inject into, and with what gain
    C = dh/dx |x0        sensor matrix: what the controller can read

  STABILIZABLE from B : every eigenvalue of A with Re >= 0 has
                        rank[A - lambda I, B] = n   (Hautus test)
  DETECTABLE from C   : every eigenvalue of A with Re >= 0 has
                        rank[[A - lambda I]; C] = n (Hautus test)

The Hautus (PBH) form is used rather than Kalman matrices because it tells
you WHICH mode fails, which is the actionable part.
"""

from __future__ import annotations

import numpy as np


def hautus_controllability(A, B, tol=1e-9):
    """Per-eigenvalue PBH test for reachability. Returns list of dicts."""
    n = A.shape[0]
    eigs = np.linalg.eigvals(A)
    out = []
    for lam in eigs:
        M = np.hstack([A - lam * np.eye(n), B])
        s = np.linalg.svd(M, compute_uv=False)
        out.append({"eigenvalue": lam,
                    "unstable": lam.real > tol,
                    "rank": int(np.sum(s > tol * max(1.0, s[0]))),
                    "needed": n,
                    "ok": int(np.sum(s > tol * max(1.0, s[0]))) == n,
                    "margin": float(s[-1])})
    return out


def hautus_observability(A, C, tol=1e-9):
    """Per-eigenvalue PBH test for observability."""
    n = A.shape[0]
    eigs = np.linalg.eigvals(A)
    out = []
    for lam in eigs:
        M = np.vstack([A - lam * np.eye(n), C])
        s = np.linalg.svd(M, compute_uv=False)
        out.append({"eigenvalue": lam,
                    "unstable": lam.real > tol,
                    "rank": int(np.sum(s > tol * max(1.0, s[0]))),
                    "needed": n,
                    "ok": int(np.sum(s > tol * max(1.0, s[0]))) == n,
                    "margin": float(s[-1])})
    return out


def screen(A, B, C, label="", tol=1e-9):
    """Full screen. Returns (stabilizable, detectable, report_lines)."""
    lines = []
    n = A.shape[0]
    eigs = np.linalg.eigvals(A)
    lines.append(f"  plant eigenvalues: " +
                 ", ".join(f"{v.real:+.5f}{v.imag:+.5f}j" for v in eigs))
    n_unstable = int(np.sum(eigs.real > tol))
    lines.append(f"  unstable modes to be cancelled: {n_unstable}")

    ctrl = hautus_controllability(A, B, tol)
    obs = hautus_observability(A, C, tol)

    stabilizable = all(r["ok"] for r in ctrl if r["unstable"])
    detectable = all(r["ok"] for r in obs if r["unstable"])

    for r in ctrl:
        if r["unstable"]:
            lines.append(f"  mode lambda = {r['eigenvalue'].real:+.5f}: "
                         f"reachable from actuators = {r['ok']} "
                         f"(smallest singular value {r['margin']:.3e})")
    for r in obs:
        if r["unstable"]:
            lines.append(f"  mode lambda = {r['eigenvalue'].real:+.5f}: "
                         f"visible in sensors   = {r['ok']} "
                         f"(smallest singular value {r['margin']:.3e})")

    lines.append(f"  => STABILIZABLE: {stabilizable}    DETECTABLE: {detectable}")
    if stabilizable and detectable:
        lines.append("  => a stabilising feedback through this sensor/actuator "
                     "pair EXISTS (necessary conditions met).")
    else:
        lines.append("  => NO feedback through this sensor/actuator pair can "
                     "stabilise this point. Change the hardware, not the gains.")
    return stabilizable, detectable, lines


def unstable_mode_geometry(A, B, C, tol=1e-9):
    """For each unstable mode: its eigenvector, how strongly the actuators
    can push along it, and how strongly the sensors can see it.

    `actuator_alignment` is |w^H B| where w is the LEFT eigenvector: the
    left eigenvector is what determines how an input excites a mode.
    `sensor_alignment` is |C v| where v is the RIGHT eigenvector.
    Both are the quantities that go to zero when a mode is uncontrollable
    or unobservable, so they measure how close to useless the hardware is.
    """
    eigs, V = np.linalg.eig(A)
    W = np.linalg.inv(V).conj().T          # columns are left eigenvectors
    out = []
    for k, lam in enumerate(eigs):
        if lam.real <= tol:
            continue
        v = V[:, k]
        w = W[:, k]
        out.append({
            "eigenvalue": lam,
            "right_eigenvector": v / np.linalg.norm(v),
            "actuator_alignment": float(np.linalg.norm(w.conj() @ B)
                                        / np.linalg.norm(w)),
            "sensor_alignment": float(np.linalg.norm(C @ v)
                                      / np.linalg.norm(v)),
        })
    return out
