"""
Verification of the Cuba Samaniego et al. (CDC 2019) controller, in its
ORIGINAL form on the Gardner-Collins toggle.

Purpose: understand the mechanism and confirm the published claims before
adapting anything. Specifically we check:

  C1  the open-loop toggle has three equilibria (two stable, one saddle)
  C2  the two sequestration modules act as a rectifier pair:
      u1 = max(0, sigma - theta), u2 = max(0, theta - sigma), and
      u1 - u2 = sigma - theta exactly
  C3  the closed loop has a SINGLE equilibrium for suitable parameters
  C4  that equilibrium is stable (eigenvalues of the 6x6 Jacobian)
  C5  it falls near the open-loop unstable equilibrium
  C6  increasing beta_hat pushes it AWAY again, and increasing gamma_hat
      pulls it back (the paper's Fig. 5 claim)

Run:  python src/run_cdc2019_verify.py
"""

from __future__ import annotations

import os
import sys
import numpy as np
from scipy.optimize import brentq, fsolve

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from closed_loop_model import Samaniego2019ClosedLoop                 # noqa: E402
from controller_modules import module_steady_state                    # noqa: E402
from stability_analysis import (numerical_jacobian, classify_planar,   # noqa: E402
                                check_jacobian)
from equilibrium_analysis import multistart_fsolve                     # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
FIG = os.path.join(ROOT, "results", "figures")
LOG = os.path.join(ROOT, "results", "logs")
for d in (FIG, LOG):
    os.makedirs(d, exist_ok=True)

_lines = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    _lines.append(s)


# ---------------------------------------------------------------------------
# Table II of the paper, and its reduction to nondimensional parameters
# ---------------------------------------------------------------------------
TABLE_II = dict(beta=1.16e-4,      # /s
                alpha=3.85e-10,    # M/s
                theta=5.776e-10,   # M/s
                gamma=2.91e4,      # /M/s
                phi=3.85e-4,       # /s   (degradation)
                kappa=250e-9,      # M
                n=2)


def nondimensionalise(t=TABLE_II):
    """alpha_hat = alpha/(phi*kappa), beta_hat = beta/phi,
       gamma_hat = gamma*kappa/phi, theta_hat = theta/(phi*kappa)."""
    phi, kap = t["phi"], t["kappa"]
    return dict(a=t["alpha"] / (phi * kap),
                b=t["beta"] / phi,
                g=t["gamma"] * kap / phi,
                th=t["theta"] / (phi * kap))


def find_roots_1d(fn, lo, hi, n=4000):
    """All sign-change roots of a scalar function on [lo, hi]."""
    xs = np.linspace(lo, hi, n)
    vals = np.array([fn(x) for x in xs])
    roots = []
    for i in range(len(xs) - 1):
        a, b = vals[i], vals[i + 1]
        if not (np.isfinite(a) and np.isfinite(b)):
            continue
        if a == 0.0:
            roots.append(xs[i])
        elif a * b < 0:
            try:
                roots.append(brentq(fn, xs[i], xs[i + 1], xtol=1e-14))
            except Exception:
                pass
    out = []
    for r in roots:
        if not any(abs(r - q) < 1e-7 for q in out):
            out.append(r)
    return out


def closed_loop_equilibria(m, lo=1e-4, hi=6.0):
    """All closed-loop equilibria, via the scalar condition G(y1) = 0."""
    ys = find_roots_1d(m.equilibrium_residual, lo, hi)
    out = []
    for y1 in ys:
        z = m.state_from_y1(y1)
        r = float(np.max(np.abs(m.f(z))))
        if r < 1e-8:
            out.append((z, r))
    return out


# ---------------------------------------------------------------------------
def main():
    nd = nondimensionalise()
    say("=" * 84)
    say("CDC 2019 CONTROLLER -- verification in its ORIGINAL form")
    say("=" * 84)
    say("\nTable II (p. 963) reduced to nondimensional parameters:")
    say(f"   alpha_hat = alpha/(phi*kappa) = {nd['a']:.4f}")
    say(f"   beta_hat  = beta/phi          = {nd['b']:.4f}")
    say(f"   gamma_hat = gamma*kappa/phi   = {nd['g']:.4f}")
    say(f"   theta_hat = theta/(phi*kappa) = {nd['th']:.4f}")

    # ---------------- C1: open-loop toggle -------------------------------
    m = Samaniego2019ClosedLoop(a1=nd["a"], a2=nd["a"], b1=nd["b"], b2=nd["b"],
                                g1=nd["g"], g2=nd["g"], th=nd["th"], n=2.0)
    say("\n" + "-" * 84)
    say("C1  Open-loop Gardner-Collins toggle (controller removed)")
    say("-" * 84)
    say(f"  bistability for the symmetric toggle with n=2 needs alpha_hat > 2;"
        f"  here alpha_hat = {nd['a']:.3f}")

    class Plant:
        f = staticmethod(m.plant_f)
    ol = multistart_fsolve(Plant, (0.0, 6.0), (0.0, 6.0), n_grid=40,
                           residual_tol=1e-10)
    ol_unstable = None
    for e in ol:
        J = m.plant_jacobian(e["x"])
        lam = np.linalg.eigvals(J)
        cls = classify_planar(lam)
        say(f"  (y1, y2) = ({e['x'][0]:.5f}, {e['x'][1]:.5f})   "
            f"eig = {lam[0]:+.4f}, {lam[1]:+.4f}   {cls}")
        if cls == "saddle":
            ol_unstable = e["x"]
    say(f"  -> {len(ol)} equilibria; the unstable one is at "
        f"y1 = y2 = {ol_unstable[0]:.5f}")

    # ---------------- C2: the rectifier property -------------------------
    say("\n" + "-" * 84)
    say("C2  The two modules form a rectifier pair")
    say("-" * 84)
    say("     sigma   u1(exact)  u2(exact)   u1-u2   sigma-theta   ideal u1  ideal u2")
    for s in [0.2, 0.8, 1.2, m.th, 1.6, 2.5, 4.0]:
        u1, _ = module_steady_state(s, m.th, m.g1)
        u2, _ = module_steady_state(m.th, s, m.g2)
        say(f"  {s:7.4f} {u1:10.5f} {u2:10.5f} {u1-u2:8.4f} "
            f"{s-m.th:13.4f} {max(0,s-m.th):10.4f} {max(0,m.th-s):9.4f}")
    say("\n  NOTE u1 - u2 = sigma - theta holds to machine precision for every")
    say("  gamma: subtracting the two balances cancels the sequestration term.")
    say("  Finite gamma only rounds the corner of each individual channel.")
    say(f"  Controller switchover at y1 = {m.threshold_y1:.5f}  "
        f"(open-loop unstable equilibrium is at {ol_unstable[0]:.5f})")

    # ---------------- C3/C4/C5: the closed loop --------------------------
    say("\n" + "-" * 84)
    say("C3-C5  Closed loop with Table II values")
    say("-" * 84)
    eqs = closed_loop_equilibria(m)
    report_closed_loop(m, eqs, ol_unstable)

    # ---------------- the Table II theta problem -------------------------
    say("\n" + "-" * 84)
    say("CHECK  Does Table II's theta, taken literally, work at all?")
    say("-" * 84)
    th_lit = nd["th"]
    say(f"  theta_hat from Table II = {th_lit:.4f}, alpha_hat = {nd['a']:.4f}")
    say(f"  Module 1 can only fire when sigma(y1) > theta_hat, and")
    say(f"  sigma <= alpha_hat = {nd['a']:.4f} for all y1 >= 0.")
    if th_lit >= nd["a"]:
        say(f"  Since theta_hat ({th_lit:.3f}) >= alpha_hat ({nd['a']:.3f}), u1 == 0")
        say("  for EVERY y1: module 1 is dead and only module 2 ever acts.")
        say("  K_c = (alpha_hat - theta_hat)/theta_hat = "
            f"{(nd['a']-th_lit)/th_lit:+.4f}  (negative -> no valid threshold)")
        say("\n  >>> Table II as printed does NOT give a working two-channel")
        say("  >>> controller under the nondimensionalisation stated in the")
        say("  >>> paper. Reported, not patched. See docs for what we did.")
    m_lit = Samaniego2019ClosedLoop(a1=nd["a"], a2=nd["a"], b1=nd["b"],
                                    b2=nd["b"], g1=nd["g"], g2=nd["g"],
                                    th=th_lit, n=2.0)
    eqs_lit = closed_loop_equilibria(m_lit)
    say(f"\n  Closed loop with theta_hat = {th_lit:.4f}: "
        f"{len(eqs_lit)} equilibria")
    for z, r in eqs_lit:
        lam = np.linalg.eigvals(m_lit.jacobian(z))
        say(f"    y1 = {z[0]:.5f}, y2 = {z[1]:.5f}   "
            f"max Re(lambda) = {max(lam.real):+.5f}   "
            f"{'stable' if max(lam.real) < 0 else 'UNSTABLE'}")

    # ---------------- theta sweep ----------------------------------------
    say("\n" + "-" * 84)
    say("SWEEP  theta_hat: number of closed-loop equilibria and where they land")
    say("-" * 84)
    say(f"  (open-loop unstable equilibrium at y1 = {ol_unstable[0]:.4f})")
    say(f"  {'theta_hat':>10} {'y1_switch':>10} {'#eq':>5} "
        f"{'y1 of eq(s)':>26} {'stable?':>9}")
    for th in [0.4, 0.8, 1.0, 1.2, 1.3788, 1.5, 2.0, 3.0, 4.0, 6.0]:
        mm = Samaniego2019ClosedLoop(a1=nd["a"], a2=nd["a"], b1=nd["b"],
                                     b2=nd["b"], g1=nd["g"], g2=nd["g"],
                                     th=th, n=2.0)
        ee = closed_loop_equilibria(mm)
        ys = ", ".join(f"{z[0]:.3f}" for z, _ in ee)
        stab = all(max(np.linalg.eigvals(mm.jacobian(z)).real) < 0
                   for z, _ in ee) if ee else False
        sw = mm.threshold_y1
        sw_s = f"{sw:.4f}" if np.isfinite(sw) else "none"
        say(f"  {th:>10.4f} {sw_s:>10} {len(ee):>5} {ys:>26} "
            f"{'yes' if stab else 'no':>9}")

    # ---------------- C6: beta and gamma sweeps --------------------------
    say("\n" + "-" * 84)
    say("C6  Paper's Fig. 5 claim: large beta_hat moves the closed-loop")
    say("    equilibrium AWAY from the open-loop unstable point; larger")
    say("    gamma_hat (sharper rectifier) pulls it back.")
    say("-" * 84)
    th_use = 1.3788
    say(f"  using theta_hat = {th_use} (see docs); target y1 = "
        f"{ol_unstable[0]:.4f}")
    say(f"  {'beta_hat':>9} {'gamma_hat':>10} {'#eq':>4} {'y1*':>9} "
        f"{'|y1*-y1_ol|':>12} {'max Re lam':>11}")
    for bmul in [1, 2, 5, 10]:
        for g in [nd["g"], 10 * nd["g"]]:
            mm = Samaniego2019ClosedLoop(a1=nd["a"], a2=nd["a"],
                                         b1=bmul * nd["b"], b2=bmul * nd["b"],
                                         g1=g, g2=g, th=th_use, n=2.0)
            ee = closed_loop_equilibria(mm)
            if len(ee) == 1:
                z, _ = ee[0]
                lam = np.linalg.eigvals(mm.jacobian(z))
                say(f"  {bmul*nd['b']:>9.4f} {g:>10.2f} {len(ee):>4} "
                    f"{z[0]:>9.4f} {abs(z[0]-ol_unstable[0]):>12.4f} "
                    f"{max(lam.real):>+11.5f}")
            else:
                say(f"  {bmul*nd['b']:>9.4f} {g:>10.2f} {len(ee):>4} "
                    f"{'--':>9} {'--':>12} {'--':>11}")

    make_reshaping_figure(nd, ol_unstable)

    with open(os.path.join(LOG, "cdc2019_verify.log"), "w",
              encoding="utf-8") as fh:
        fh.write("\n".join(_lines) + "\n")
    say(f"\nwrote {LOG}\\cdc2019_verify.log")
    say(f"wrote {FIG}\\cdc2019_reshaping.png")


def make_reshaping_figure(nd, ol_unstable):
    """The mechanism, drawn: how the controller scissors the two equilibrium
    conditions so that three intersections become one."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    y1 = np.linspace(0.02, 4.6, 1400)
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.1), sharex=True, sharey=True)

    cases = [("open loop  (no controller)", 0.0, nd["g"], 1.3788),
             ("closed loop, beta_hat = 0.60", 2 * nd["b"], nd["g"], 1.3788),
             ("closed loop, beta_hat = 3.01", 10 * nd["b"], nd["g"], 1.3788)]

    for ax, (title, b, g, th) in zip(axes, cases):
        m = Samaniego2019ClosedLoop(a1=nd["a"], a2=nd["a"], b1=b, b2=b,
                                    g1=g, g2=g, th=th, n=2.0)
        c26 = np.array([m.eq_condition_y1_nullcline(v) for v in y1])
        c27 = np.array([m.eq_condition_y2_nullcline(v) for v in y1])
        ax.plot(y1, c26, color="#2874A6", lw=2.2,
                label="cond. (26): dy1/dt = 0")
        ax.plot(y1, c27, color="#CB4335", lw=2.2,
                label="cond. (27): dy2/dt = 0")

        if b > 0:
            ax.axvline(m.threshold_y1, color="#27AE60", ls="--", lw=1.3,
                       label=f"controller switchover y1 = {m.threshold_y1:.3f}")
        ax.axvline(ol_unstable[0], color="0.55", ls=":", lw=1.3,
                   label=f"open-loop saddle y1 = {ol_unstable[0]:.3f}")

        for z, _ in closed_loop_equilibria(m):
            lam = np.linalg.eigvals(m.jacobian(z))
            stab = max(lam.real) < 0
            ax.plot(z[0], z[1], "o", ms=11,
                    mfc=("k" if stab else "white"), mec="k", mew=1.8, zorder=6)

        ax.set_xlim(0, 4.6)
        ax.set_ylim(0, 4.6)
        ax.set_xlabel("y1")
        ax.set_title(title, fontsize=11)
    axes[0].set_ylabel("y2")
    axes[0].legend(fontsize=8.5, loc="upper right", framealpha=0.95)
    axes[1].legend(fontsize=8.5, loc="upper right", framealpha=0.95)
    fig.suptitle("How the 2019 controller reshapes the equilibrium landscape: "
                 "three intersections become one, near the open-loop saddle "
                 "(filled = stable)", fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "cdc2019_reshaping.png"), dpi=170)
    plt.close(fig)


def report_closed_loop(m, eqs, ol_unstable):
    say(f"  closed-loop equilibria found: {len(eqs)}")
    for z, r in eqs:
        Ja, Jn, err = check_jacobian(m, z)
        lam = np.linalg.eigvals(Ja)
        order = np.argsort(-lam.real)
        lam = lam[order]
        say(f"    y1={z[0]:.5f} y2={z[1]:.5f} u1={z[2]:.5f} x1={z[3]:.5f} "
            f"u2={z[4]:.5f} x2={z[5]:.5f}")
        say(f"      residual {r:.2e}, analytic-vs-FD Jacobian error {err:.2e}")
        say("      eigenvalues: " +
            ", ".join(f"{v.real:+.4f}{v.imag:+.4f}j" for v in lam))
        say(f"      -> {'STABLE' if max(lam.real) < 0 else 'UNSTABLE'}; "
            f"distance from open-loop unstable point in y1: "
            f"{abs(z[0]-ol_unstable[0]):.4f}")


if __name__ == "__main__":
    main()
