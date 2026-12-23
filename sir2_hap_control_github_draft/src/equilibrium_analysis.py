"""
Equilibrium location for planar Sir2-HAP models.

Strategy, in order of trust:

  1. `nullcline_intersections` -- for ZhouToggle only. Both nullclines reduce
     to quintic polynomials with closed-form coefficients (the authors do
     exactly this in MATLAB), so we can enumerate nullcline branches to high
     accuracy and intersect them. This finds equilibria without needing a
     good initial guess, which matters: the WT toggle has seven of them and
     three sit within ~40 AU of each other.

  2. `multistart_fsolve` -- model-agnostic fallback. Dense grid of starts,
     scipy fsolve, deduplicate, then REJECT anything whose residual is not
     small. A root-finder that "converges" to a point where |f| is 1e-2 has
     not found an equilibrium; it has found a slow region.

Every returned equilibrium carries its residual so that the caller can see
how well it is actually satisfied. Nothing is reported as a fixed point
without that number.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import fsolve, brentq


def _dedup(points, tol):
    """Collapse points that are within `tol` (Euclidean) of one another."""
    kept = []
    for p in points:
        if not any(np.linalg.norm(p - q) < tol for q in kept):
            kept.append(p)
    return kept


def multistart_fsolve(model, s_range, h_range, n_grid=60,
                      dedup_tol=1e-3, residual_tol=1e-6, nonneg=True):
    """Find equilibria of a planar model by multistart root finding.

    Parameters
    ----------
    model : object with .f(x) -> array of shape (2,)
    s_range, h_range : (lo, hi) search box for S and H
    n_grid : starts per axis (n_grid**2 total)
    residual_tol : max ||f(x)||_inf for a candidate to be accepted
    nonneg : drop roots with a negative component (unphysical concentrations)

    Returns
    -------
    list of dict with keys: x (ndarray), residual (float)
    """
    starts_s = np.linspace(*s_range, n_grid)
    starts_h = np.linspace(*h_range, n_grid)
    raw = []
    for s0 in starts_s:
        for h0 in starts_h:
            try:
                sol, info, ier, _ = fsolve(model.f, np.array([s0, h0]),
                                           full_output=True, xtol=1e-13)
            except Exception:
                continue
            if ier != 1:
                continue
            if nonneg and np.any(sol < -1e-9):
                continue
            raw.append(sol)

    scale = max(abs(s_range[1] - s_range[0]), abs(h_range[1] - h_range[0]))
    kept = _dedup(raw, dedup_tol * scale)

    out = []
    for x in kept:
        r = float(np.max(np.abs(model.f(x))))
        if r <= residual_tol:
            out.append({"x": np.array(x, dtype=float), "residual": r})
    out.sort(key=lambda d: (d["x"][0], d["x"][1]))
    return out


def _real_positive_roots(poly_roots, imag_tol=1e-6, upper=None):
    """Keep roots that are real (within tol), strictly positive, and <= upper."""
    out = []
    for r in poly_roots:
        if abs(r.imag) > imag_tol * max(1.0, abs(r.real)):
            continue
        v = r.real
        if v <= 0:
            continue
        if upper is not None and v > upper:
            continue
        out.append(v)
    return sorted(out)


def nullcline_branches(toggle, h_grid=None, s_grid=None):
    """Sample both nullclines of a ZhouToggle via its closed-form quintics.

    Returns
    -------
    dict with
      'sir2'  : list of (H, S) points where dS/dt = 0
      'hap'   : list of (S, H) points where dH/dt = 0
    Each is an unordered point cloud: the Sir2 nullcline is multivalued in H
    (it folds), so it cannot be stored as a single curve S(H).
    """
    if h_grid is None:
        h_grid = np.linspace(0.0, 1200.0, 4001)
    if s_grid is None:
        s_grid = np.linspace(0.0, toggle.Total, 4001)

    sir2_pts = []
    for H in h_grid:
        for S in _real_positive_roots(toggle.sir2_nullcline_roots(H),
                                      upper=toggle.Total * 1.0001):
            sir2_pts.append((H, S))

    hap_pts = []
    for S in s_grid:
        for H in _real_positive_roots(toggle.hap_nullcline_roots(S)):
            hap_pts.append((S, H))

    return {"sir2": np.array(sir2_pts), "hap": np.array(hap_pts)}


def nullcline_intersections(toggle, h_lo=0.0, h_hi=1200.0, n_scan=6000,
                            residual_tol=1e-6):
    """Enumerate ZhouToggle equilibria by intersecting nullcline branches.

    Method
    ------
    For each H on a fine scan, solve the Sir2 quintic for every admissible
    Sir2-nullcline branch value S_k(H). On that branch define

        g_k(H) = dH/dt evaluated at (S_k(H), H)

    An equilibrium is a sign change of g_k, bracketed and polished with
    Brent's method, then refined with fsolve on the full 2-D system. This
    is robust where a plain multistart is not, because it follows the folded
    branch structure instead of hoping a start lands in the right basin.
    """
    Hs = np.linspace(h_lo, h_hi, n_scan)

    # Branch count can change along H (fold points), so group roots by rank
    # after sorting, and only bracket between consecutive H where the number
    # of admissible roots is the same.
    rootsets = [_real_positive_roots(toggle.sir2_nullcline_roots(H),
                                     upper=toggle.Total * 1.0001)
                for H in Hs]

    candidates = []
    for i in range(len(Hs) - 1):
        a, b = rootsets[i], rootsets[i + 1]
        if len(a) == 0 or len(a) != len(b):
            continue
        for k in range(len(a)):
            ga = toggle.dH(a[k], Hs[i])
            gb = toggle.dH(b[k], Hs[i + 1])
            if ga == 0.0:
                candidates.append((a[k], Hs[i]))
            elif ga * gb < 0:
                def g(H, k=k):
                    rs = _real_positive_roots(toggle.sir2_nullcline_roots(H),
                                              upper=toggle.Total * 1.0001)
                    if len(rs) <= k:
                        return np.nan
                    return toggle.dH(rs[k], H)
                try:
                    Hstar = brentq(g, Hs[i], Hs[i + 1], xtol=1e-12)
                except Exception:
                    continue
                rs = _real_positive_roots(toggle.sir2_nullcline_roots(Hstar),
                                          upper=toggle.Total * 1.0001)
                if len(rs) > k:
                    candidates.append((rs[k], Hstar))

    polished = []
    for S0, H0 in candidates:
        sol, _, ier, _ = fsolve(toggle.f, np.array([S0, H0]),
                                full_output=True, xtol=1e-14)
        if ier == 1 and np.all(sol > -1e-9):
            polished.append(sol)

    kept = _dedup(polished, 1e-4 * max(toggle.Total, h_hi))
    out = []
    for x in kept:
        r = float(np.max(np.abs(toggle.f(x))))
        if r <= residual_tol:
            out.append({"x": np.array(x, dtype=float), "residual": r})
    out.sort(key=lambda d: (d["x"][1], d["x"][0]))   # sort by H then S
    return out
