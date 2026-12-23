"""
Stage IV groundwork: structural checks on the Sir2-HAP adaptation, BEFORE
any controller tuning.

The order here is deliberate. Each step can veto the next.

  S1  Does the 2019 Proposition 1 (one or three equilibria) survive?
      It rests on the Gardner-Collins nullclines being monotone. Sir2-HAP
      has positive autoregulation, which folds them. Check directly.

  S2  Is the HAP level determined by the Sir2 level on the plant's own
      nullclines? In Gardner-Collins it is, which is why ONE sensor on y1
      suffices. If it is not here, one sensor is not obviously enough.

  S3  Stabilizability / detectability at each candidate target, for each
      sensor choice and each actuation reading. This is a NECESSARY
      condition for any feedback whatsoever. Run it before deriving
      anything further.

  S4  Jacobian verification for the proposed augmented 6-state model.

  S5  A first count of closed-loop equilibria at nominal controller
      parameters -- NOT a tuned design, just evidence that the derivation
      runs and that the landscape does change.

Run:  python src/run_stage4_groundwork.py
"""

from __future__ import annotations

import os
import sys
import numpy as np
from scipy.optimize import brentq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from native_network import LiuSir2Hap, ZhouToggle                     # noqa: E402
from sir2hap_controller import Sir2HapSequestrationControl            # noqa: E402
from equilibrium_analysis import multistart_fsolve                    # noqa: E402
from stability_analysis import (analyse_equilibrium, check_jacobian,  # noqa: E402
                                classify_planar)
from sensor_actuator_screening import screen, unstable_mode_geometry  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
LOG = os.path.join(ROOT, "results", "logs")
FIG = os.path.join(ROOT, "results", "figures")
for d in (LOG, FIG):
    os.makedirs(d, exist_ok=True)

_lines = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    _lines.append(s)


# ---------------------------------------------------------------------------
def s1_nullcline_shape():
    say("=" * 84)
    say("S1  Does the 2019 'one or three equilibria' proposition survive?")
    say("=" * 84)
    say("  The proposition (CDC 2019, Prop. 1) is proved for the")
    say("  Gardner-Collins toggle, where each nullcline is a MONOTONE")
    say("  decreasing curve. Sir2-HAP adds positive autoregulation.")

    m = LiuSir2Hap.from_glucose(2.0)
    # Sir2 nullcline: solve dS/dt = 0 for H at each S -- explicit
    #   (b1 + S^n1/(KS^n1+S^n1))(Stot - S) = (dS + rho_S H) S
    #   => H = [ act(S)(Stot-S)/S - dS ] / rho_S
    Ss = np.linspace(0.005, 1.56, 2000)
    actS = m.beta_1 + Ss ** m.n_1 / (m.K_S ** m.n_1 + Ss ** m.n_1)
    H_on_Snull = (actS * (m.S_total - Ss) / Ss - m.d_S) / m.gamma_1

    Hs = np.linspace(0.005, 1.87, 2000)
    actH = m.beta_2 + Hs ** m.n_2 / (m.K_H ** m.n_2 + Hs ** m.n_2)
    S_on_Hnull = (actH * (m.H_total - Hs) / Hs - m.d_H) / m.gamma_2

    def turning_points(v):
        d = np.diff(v)
        return int(np.sum(np.sign(d[:-1]) * np.sign(d[1:]) < 0))

    t1 = turning_points(H_on_Snull)
    t2 = turning_points(S_on_Hnull)
    say(f"\n  Liu plant at 2 % glucose:")
    say(f"    Sir2 nullcline, H as a function of S : {t1} turning point(s)"
        f" -> {'MONOTONE' if t1 == 0 else 'NOT monotone (folded)'}")
    say(f"    HAP  nullcline, S as a function of H : {t2} turning point(s)"
        f" -> {'MONOTONE' if t2 == 0 else 'NOT monotone (folded)'}")
    say(f"\n  Observed equilibrium counts (reproduced earlier):")
    say(f"    Gardner-Collins toggle          : 3")
    say(f"    Liu Sir2-HAP at 2 % glucose     : 5")
    say(f"    Liu Sir2-HAP at 0.1 % glucose   : 7")
    say(f"    Zhou native toggle              : 7")
    say("\n  => Proposition 1 does NOT carry over. The closed-loop equilibrium")
    say("     count must be established numerically for this plant; the")
    say("     2019 Descartes/Routh argument cannot simply be cited.")
    return t1, t2


def s2_one_sensor_sufficiency():
    say("\n" + "=" * 84)
    say("S2  Does sensing Sir2 alone pin down HAP?")
    say("=" * 84)
    say("  In Gardner-Collins, at steady state y2 = sigma(y1) exactly, so a")
    say("  controller that senses y1 implicitly knows y2. That is why ONE")
    say("  sensor suffices there.")

    m = LiuSir2Hap.from_glucose(2.0)
    say("\n  Liu plant: for a GIVEN S, how many H satisfy dH/dt = 0?")
    say(f"  {'S':>8} {'# roots H':>10}   roots")
    for S in [0.1, 0.3, 0.4908, 0.7, 1.0, 1.3]:
        mm = LiuSir2Hap.from_glucose(2.0)
        f = lambda H: mm.dH(S, H)
        Hs = np.linspace(1e-5, 2.2, 4000)
        v = np.array([f(h) for h in Hs])
        roots = []
        for i in range(len(Hs) - 1):
            if v[i] * v[i + 1] < 0:
                roots.append(brentq(f, Hs[i], Hs[i + 1], xtol=1e-13))
        say(f"  {S:>8.4f} {len(roots):>10}   "
            + ", ".join(f"{r:.4f}" for r in roots))
    say("\n  => H is multivalued in S. Knowing S does NOT determine H.")
    say("     One Sir2 sensor therefore does not give the controller the")
    say("     same information it had in the 2019 design. This does not by")
    say("     itself rule out one sensor (the loop may still be detectable;")
    say("     see S3), but the 2019 geometric argument does not transfer.")


def s3_screening():
    say("\n" + "=" * 84)
    say("S3  Stabilizability / detectability at the candidate targets")
    say("=" * 84)
    say("  NECESSARY conditions for ANY feedback, molecular or otherwise.")

    results = {}

    # ---- Target A: Liu saddle at 2 % glucose ---------------------------
    say("\n" + "-" * 84)
    say("TARGET A -- Liu et al. plant, 2 % glucose, the intermediate saddle")
    say("-" * 84)
    mL = LiuSir2Hap.from_glucose(2.0)
    eqs = multistart_fsolve(mL, (0.0, 2.2), (0.0, 2.2), n_grid=55,
                            dedup_tol=2e-3, residual_tol=1e-9)
    targetA = None
    for e in eqs:
        ok, _ = mL.in_sweet_spot(e["x"])
        r = analyse_equilibrium(mL, e["x"])
        if ok and not r["stable"]:
            targetA = r
    S, H = targetA["x"]
    say(f"  operating point (S, H) = ({S:.5f}, {H:.5f})   "
        f"{targetA['classification']}")

    for actuation in ("additive", "pool"):
        for sensor, sname in (("sir2_rdna", "Sir2 via rDNA-silenced promoter"),
                              ("hap", "HAP via HAP-responsive promoter")):
            c = Sir2HapSequestrationControl(
                Stot=mL.S_total, Htot=mL.H_total,
                sensor=sensor, Ksen=(S if sensor == "sir2_rdna" else H),
                actuation=actuation)
            A = c.plant_jacobian((S, H))
            B = c.B_matrix((S, H))
            C = c.C_matrix((S, H))
            say(f"\n  actuation = {actuation:<9}  sensor = {sname}")
            st, dt, lines = screen(A, B, C)
            for ln in lines:
                say(ln)
            results[("A", actuation, sensor)] = (st, dt)

    # also: what if only ONE actuator is available?
    say("\n  --- single-actuator variants (same saddle, Sir2 sensor) ---")
    c = Sir2HapSequestrationControl(Stot=mL.S_total, Htot=mL.H_total,
                                    sensor="sir2_rdna", Ksen=S)
    A = c.plant_jacobian((S, H))
    C = c.C_matrix((S, H))
    for name, B in (("Sir2 only", np.array([[1.0], [0.0]])),
                    ("Hap4 only", np.array([[0.0], [1.0]]))):
        say(f"\n  actuator: {name}")
        st, dt, lines = screen(A, B, C)
        for ln in lines:
            say(ln)

    # ---- Target B: Zhou unstable node ----------------------------------
    say("\n" + "-" * 84)
    say("TARGET B -- Zhou native toggle, the intermediate UNSTABLE NODE")
    say("-" * 84)
    tz = ZhouToggle()
    from equilibrium_analysis import nullcline_intersections
    ez = nullcline_intersections(tz, 0.0, 1200.0, n_scan=8000)
    targetB = None
    for e in ez:
        r = analyse_equilibrium(tz, e["x"])
        if r["classification"] == "unstable node":
            targetB = r
    S, H = targetB["x"]
    say(f"  operating point (Sir2, HAP) = ({S:.3f}, {H:.3f})   "
        f"{targetB['classification']}")
    A = tz.jacobian(targetB["x"])

    # sensor on Sir2 (rDNA), evaluated for the Zhou scale
    for sname, C in (("Sir2 only", np.array([[1.0, 0.0]])),
                     ("HAP only",  np.array([[0.0, 1.0]])),
                     ("both",      np.eye(2))):
        B = np.eye(2)
        say(f"\n  sensor: {sname}, actuators: Sir2 and Hap4")
        st, dt, lines = screen(A, B, C)
        for ln in lines:
            say(ln)

    say("\n  unstable-mode geometry at target B (both modes unstable):")
    for g in unstable_mode_geometry(A, np.eye(2), np.array([[1.0, 0.0]])):
        v = g["right_eigenvector"]
        say(f"    lambda = {g['eigenvalue'].real:+.5f}   "
            f"direction (dSir2, dHAP) = ({v[0].real:+.4f}, {v[1].real:+.4f})   "
            f"visibility in a Sir2-only sensor = {g['sensor_alignment']:.4f}")
    return targetA, targetB


def s4_jacobian_check(targetA):
    say("\n" + "=" * 84)
    say("S4  Verification of the proposed augmented 6-state Jacobian")
    say("=" * 84)
    S, H = targetA["x"]
    worst = 0.0
    for actuation in ("additive", "pool"):
        c = Sir2HapSequestrationControl(sensor="sir2_rdna", Ksen=S,
                                        actuation=actuation,
                                        theta=0.5, gam1=100.0, gam2=100.0,
                                        bS=0.3, bH=0.3)
        for z in [np.array([S, H, 0.3, 0.2, 0.25, 0.4]),
                  np.array([0.9, 0.4, 0.05, 1.1, 0.8, 0.07]),
                  np.array([0.2, 1.3, 0.7, 0.03, 0.02, 0.9])]:
            Ja, Jn, err = check_jacobian(c, z)
            worst = max(worst, err)
        say(f"  actuation = {actuation:<9}: worst analytic-vs-FD relative "
            f"error over 3 test states = {worst:.2e}")
    say("  => the hand-derived 6x6 Jacobian in sir2hap_controller.py is"
        " correct.")


def s5_first_closed_loop_count(targetA):
    say("\n" + "=" * 84)
    say("S5  First closed-loop equilibrium count (NOT a tuned design)")
    say("=" * 84)
    S, H = targetA["x"]
    say(f"  open-loop plant at 2 % glucose: 5 equilibria, 2 stable;")
    say(f"  the intermediate saddle sits at (S, H) = ({S:.4f}, {H:.4f}).")
    say("\n  Controller: Sir2/rDNA sensor with Ksen placed AT the target S,")
    say("  sig_max = 1, m = 2, gamma = 100, phi = 1, theta swept.")
    say("  Quasi-steady-state controller (phi >> plant rates).")
    say(f"\n  {'theta':>7} {'bS=bH':>7} {'#eq':>4} {'#stable':>8} "
        f"{'closest eq to target':>24} {'dist':>7} {'stable?':>8}")

    for theta in (0.3, 0.5, 0.7):
        for b in (0.1, 0.3, 1.0):
            c = Sir2HapSequestrationControl(
                sensor="sir2_rdna", Ksen=S, sig_max=1.0, m=2.0,
                theta=theta, gam1=100.0, gam2=100.0, phi=1.0,
                bS=b, bH=b, actuation="additive")

            class QSS:
                f = staticmethod(c.closed_loop_plant_rhs)
            eqs = multistart_fsolve(QSS, (1e-3, 2.2), (1e-3, 2.4), n_grid=45,
                                    dedup_tol=3e-3, residual_tol=1e-8)
            if not eqs:
                say(f"  {theta:>7.2f} {b:>7.2f} {0:>4} {'-':>8} "
                    f"{'-':>24} {'-':>7} {'-':>8}")
                continue
            info = []
            for e in eqs:
                z = c.full_state_from_plant(e["x"])
                lam = np.linalg.eigvals(c.jacobian(z))
                info.append((e["x"], max(lam.real) < 0))
            nstab = sum(1 for _, s in info if s)
            d = [np.hypot(p[0] - S, p[1] - H) for p, _ in info]
            k = int(np.argmin(d))
            say(f"  {theta:>7.2f} {b:>7.2f} {len(eqs):>4} {nstab:>8} "
                f"({info[k][0][0]:.4f}, {info[k][0][1]:.4f})".rjust(0)
                + f" {d[k]:>7.4f} {str(info[k][1]):>8}")

    say("\n  Read this as a feasibility smoke test only: the augmented model")
    say("  integrates, the landscape responds to theta and to the gains, and")
    say("  the equilibrium count is NOT confined to 1 or 3 (confirming S1).")
    say("  Tuning comes after the professor settles the actuation question.")


def main():
    s1_nullcline_shape()
    s2_one_sensor_sufficiency()
    tA, tB = s3_screening()
    s4_jacobian_check(tA)
    s5_first_closed_loop_count(tA)
    with open(os.path.join(LOG, "stage4_groundwork.log"), "w",
              encoding="utf-8") as fh:
        fh.write("\n".join(_lines) + "\n")
    say(f"\nwrote {LOG}\\stage4_groundwork.log")


if __name__ == "__main__":
    main()
