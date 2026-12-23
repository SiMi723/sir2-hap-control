"""
Benchmark check: Zhou et al. 2023 rewired delayed oscillator (Fig. 1C).

Two questions, both answerable from the authors' own parameters:

  Q1  Does the published DDE actually produce a sustained limit cycle, and
      with roughly the period the paper reports?
  Q2  Is the delay necessary, or would the rewired topology oscillate on its
      own? This matters for Stage VIII: if the topology alone is enough, a
      stabilising controller risks accidentally oscillating; if the delay is
      what does it, then a fast controller is safe from this particular
      failure mode.

Integration: method of steps with a fixed-step RK4 and linear interpolation
of the history buffer. Crude but adequate -- with dt = 1e-3 h against delays
of 1 and 2 h the interpolation error is far below the features of interest.

Run:  python src/run_oscillator_check.py
"""

from __future__ import annotations

import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from native_network import ZhouOscillatorDDE                       # noqa: E402
from stability_analysis import (numerical_jacobian,                # noqa: E402
                                classify_planar)
from equilibrium_analysis import multistart_fsolve                 # noqa: E402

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


def integrate_dde(model, y0, t_end=120.0, dt=1e-3):
    """Method of steps, RK4, linear interpolation into the history buffer."""
    n = int(round(t_end / dt))
    t = np.linspace(0.0, t_end, n + 1)
    Y = np.zeros((n + 1, 2))
    Y[0] = y0

    k1 = int(round(model.tau_H_on_S / dt))   # delay on H acting on dS/dt
    k2 = int(round(model.tau_S_on_H / dt))   # delay on S acting on dH/dt

    def lagged(i, k, comp):
        j = i - k
        return Y[j][comp] if j >= 0 else y0[comp]      # constant history

    def field(i, y):
        S_lag = lagged(i, k2, 0)
        H_lag = lagged(i, k1, 1)
        return model.f_delayed(y[0], y[1], S_lag, H_lag)

    for i in range(n):
        # Delayed terms are held at the step's left endpoint; with
        # dt = 1e-3 and delays of O(1) this is a negligible approximation.
        a = field(i, Y[i])
        b = field(i, Y[i] + 0.5 * dt * a)
        c = field(i, Y[i] + 0.5 * dt * b)
        d = field(i, Y[i] + dt * c)
        Y[i + 1] = Y[i] + (dt / 6.0) * (a + 2 * b + 2 * c + d)
    return t, Y


def dominant_period(t, y):
    """Period from mean-crossings of the second half of a trace."""
    half = len(t) // 2
    tt, yy = t[half:], y[half:]
    m = yy.mean()
    s = np.sign(yy - m)
    up = np.where((s[:-1] < 0) & (s[1:] >= 0))[0]
    if len(up) < 2:
        return None, (yy.max() - yy.min())
    # linear interpolation of each crossing time
    tc = []
    for i in up:
        f = (m - yy[i]) / (yy[i + 1] - yy[i])
        tc.append(tt[i] + f * (tt[i + 1] - tt[i]))
    tc = np.array(tc)
    return float(np.mean(np.diff(tc))), float(yy.max() - yy.min())


def main():
    osc = ZhouOscillatorDDE()
    say("=" * 78)
    say("REWIRED DELAYED OSCILLATOR -- Zhou et al. 2023, Fig. 1C (benchmark)")
    say("source: oscillator_dde_phase.m (verbatim params), K = beta/dm ="
        f" {osc.K:.4f}")
    say("=" * 78)

    # ---- Q2 first: the same circuit with delays removed ------------------
    say("\n[Q2] Same topology, delays set to zero")
    eqs = multistart_fsolve(osc_nodelay_wrapper(osc), (0, 1500), (0, 1500),
                            n_grid=40, residual_tol=1e-7)
    say(f"  equilibria of the non-delayed ODE: {len(eqs)}")
    for e in eqs:
        J = numerical_jacobian(osc.f_nodelay, e["x"])
        lam = np.linalg.eigvals(J)
        S, H = e["x"]
        say(f"    Sir2={S:8.2f}  HAP={H:8.2f}   "
            f"eig = {lam[0]:.5f}, {lam[1]:.5f}   -> {classify_planar(lam)}")

    # ---- Q1: the published DDE ------------------------------------------
    say("\n[Q1] Published DDE, history held at y0 = (Sir2, HAP) = (1000, 600)")
    t, Y = integrate_dde(osc, np.array([1000.0, 600.0]), t_end=120.0, dt=1e-3)
    per_S, amp_S = dominant_period(t, Y[:, 0])
    per_H, amp_H = dominant_period(t, Y[:, 1])
    say(f"  Sir2  period = {per_S:.3f} h    peak-to-trough = {amp_S:.1f} AU")
    say(f"  HAP   period = {per_H:.3f} h    peak-to-trough = {amp_H:.1f} AU")
    say(f"  Sir2 range over last half: "
        f"[{Y[len(t)//2:,0].min():.1f}, {Y[len(t)//2:,0].max():.1f}]")
    say("\n  Reported experimentally (Zhou et al. 2023, Fig. 2C): mean period")
    say("  557 +/- 151 min = 9.28 +/- 2.52 h for Sir2 pulses in the")
    say("  engineered strain. NOTE this is the measured biological period,")
    say("  not a published value of the model's period, so agreement or")
    say("  disagreement here is suggestive only.")

    make_figure(osc, t, Y, eqs)
    with open(os.path.join(LOG, "oscillator_check.log"), "w",
              encoding="utf-8") as fh:
        fh.write("\n".join(_lines) + "\n")
    say(f"\nwrote {FIG}\\zhou_oscillator.png")


class osc_nodelay_wrapper:
    """Adapts ZhouOscillatorDDE.f_nodelay to the .f(x) interface."""

    def __init__(self, osc):
        self.osc = osc

    def f(self, x):
        return self.osc.f_nodelay(x)


def make_figure(osc, t, Y, eqs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.2))

    ax = axes[0]
    half = len(t) // 2
    ax.plot(Y[half:, 1], Y[half:, 0], "-", lw=1.1, color="#17202A",
            label="limit cycle (t > 60 h)")
    for e in eqs:
        S, H = e["x"]
        ax.plot(H, S, "o", ms=10, mfc="white", mec="k", mew=1.8,
                label="equilibrium of non-delayed ODE")
    ax.set_xlabel("HAP (AU)")
    ax.set_ylabel("Sir2 (AU)")
    ax.set_xlim(0, 1100)
    ax.set_ylim(0, 1200)
    ax.set_title("Rewired circuit, phase plane\n(compare Zhou et al. 2023 Fig. 1C)",
                 fontsize=11)
    ax.legend(fontsize=9, loc="upper right")

    ax = axes[1]
    ax.plot(t, Y[:, 0], lw=1.1, color="#A62B21", label="Sir2")
    ax.plot(t, Y[:, 1], lw=1.1, color="#0E74C8", label="HAP")
    ax.set_xlabel("time (h)")
    ax.set_ylabel("level (AU)")
    ax.set_xlim(0, 120)
    ax.set_title("Time traces, delayed negative feedback", fontsize=11)
    ax.legend(fontsize=9)

    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "zhou_oscillator.png"), dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()
