"""
Reproduction of Liu et al. 2024 (Cell Systems 15:738-752), Figures 3C and 4A.

Parameters are verbatim from the authors' archived code,
doi:10.5281/zenodo.11090009 -- NOT guessed. See `native_network.LiuSir2Hap`.

This is the most directly relevant published result for the project: at the
standard 2 % glucose condition the intermediate-Sir2/intermediate-HAP region
contains an UNSTABLE fixed point, and caloric restriction (or 2x Sir2) makes
a stable "longevity fixed point" appear there. That unstable point is the
natural control target.

Produces:
  results/tables/liu_fixed_points.csv
  results/figures/liu_phase_planes.png
  results/figures/liu_bifurcation.png
  results/logs/liu_model.log

Run:  python src/run_liu_model.py
"""

from __future__ import annotations

import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from native_network import LiuSir2Hap                              # noqa: E402
from equilibrium_analysis import multistart_fsolve                 # noqa: E402
from stability_analysis import analyse_equilibrium                 # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
FIG = os.path.join(ROOT, "results", "figures")
TAB = os.path.join(ROOT, "results", "tables")
LOG = os.path.join(ROOT, "results", "logs")
for d in (FIG, TAB, LOG):
    os.makedirs(d, exist_ok=True)

_lines = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    _lines.append(s)


CONDITIONS = [
    ("2 % glucose (standard)",      2.00, 1.0, 1.0),
    ("0.1 % glucose (optimal CR)",  0.10, 1.0, 1.0),
    ("0.02 % glucose (severe CR)",  0.02, 1.0, 1.0),
    ("2 % glucose + 2x Sir2",       2.00, 1.2, 0.6),
]


def equilibria_of(model, box=(0.0, 2.2)):
    eqs = multistart_fsolve(model, box, box, n_grid=55,
                            dedup_tol=2e-3, residual_tol=1e-9)
    return [analyse_equilibrium(model, e["x"]) for e in eqs]


def main():
    say("=" * 86)
    say("LIU et al. 2024, Cell Systems 15 -- Sir2-HAP model with glucose")
    say("parameters: zenodo.11090009 / H_S_glucose_switch_v2.py (verbatim)")
    say("=" * 86)

    rows = [("condition", "glucose_pct", "sir2_fold", "gamma_2",
             "Sir2", "HAP", "frac_Stot", "frac_Htot", "residual",
             "lambda1_re", "lambda1_im", "lambda2_re", "lambda2_im",
             "classification", "in_sweet_spot", "jac_fd_rel_err")]

    all_results = {}
    worst_jac = 0.0

    for label, D, fold, g2 in CONDITIONS:
        m = LiuSir2Hap.from_glucose(D, sir2_fold=fold, gamma_2=g2)
        res = equilibria_of(m)
        all_results[label] = (m, res)

        say(f"\n{'-'*86}")
        say(f"{label}   S_total = {m.S_total:.4f}   H_total = {m.H_total:.4f}"
            f"   gamma_2 = {m.gamma_2}")
        say(f"{'-'*86}")
        say(f"{'Sir2':>8} {'HAP':>8} {'%Stot':>7} {'%Htot':>7} "
            f"{'lambda_1':>11} {'lambda_2':>11}  {'class':<16} sweet-spot")

        for r in res:
            S, H = r["x"]
            ok, (fS, fH) = m.in_sweet_spot(r["x"])
            worst_jac = max(worst_jac, r["jacobian_fd_rel_error"])
            l1, l2 = r["eigenvalues"]
            flag = "YES" if ok else "-"
            star = "   <== longevity fixed point" if (ok and r["stable"]) else ""
            say(f"{S:>8.4f} {H:>8.4f} {100*fS:>6.1f}% {100*fH:>6.1f}% "
                f"{l1.real:>11.5f} {l2.real:>11.5f}  "
                f"{r['classification']:<16} {flag}{star}")
            rows.append((label, D, fold, g2, f"{S:.6f}", f"{H:.6f}",
                         f"{fS:.4f}", f"{fH:.4f}", f"{r['residual']:.2e}",
                         f"{l1.real:.8f}", f"{l1.imag:.8f}",
                         f"{l2.real:.8f}", f"{l2.imag:.8f}",
                         r["classification"], "yes" if ok else "no",
                         f"{r['jacobian_fd_rel_error']:.2e}"))

        n_stab = sum(1 for r in res if r["stable"])
        sweet = [r for r in res
                 if m.in_sweet_spot(r["x"])[0] and r["stable"]]
        say(f"  total {len(res)} fixed points, {n_stab} stable; "
            f"longevity fixed point present: {'YES' if sweet else 'no'}")

    say(f"\nanalytic Jacobian vs central difference, worst relative error "
        f"over all points and conditions: {worst_jac:.2e}")

    # ---- the comparison that matters for target selection ---------------
    say("\n" + "=" * 86)
    say("TARGET-STATE CHECK (the claim the project rests on)")
    say("=" * 86)
    m2, r2 = all_results["2 % glucose (standard)"]
    cand = [r for r in r2 if m2.in_sweet_spot(r["x"])[0]]
    say("\nLiu et al. state (p. 746): 'the system does not have the longevity")
    say("fixed point at either 2% or 0.02% glucose levels and is unstable in")
    say("the intermediate Sir2, intermediate HAP range.'")
    say(f"\nAt 2 % glucose, fixed points inside the 15-70 % sweet-spot box: "
        f"{len(cand)}")
    for r in cand:
        S, H = r["x"]
        say(f"   (Sir2 = {S:.4f}, HAP = {H:.4f})  {r['classification']}  "
            f"eigenvalues {r['eigenvalues'][0]:.5f}, {r['eigenvalues'][1]:.5f}")
        if not r["stable"]:
            say("   -> UNSTABLE and favourably located: this is the control "
                "target candidate.")
            for lam, v in zip(r["eigenvalues"], r["eigenvectors"].T):
                if lam.real > 0:
                    v = np.real(v) / np.linalg.norm(np.real(v))
                    say(f"      escape direction (dSir2, dHAP) = "
                        f"({v[0]:+.4f}, {v[1]:+.4f}), 1/lambda = "
                        f"{1/lam.real:.2f} h")

    with open(os.path.join(TAB, "liu_fixed_points.csv"), "w",
              encoding="utf-8") as fh:
        for row in rows:
            fh.write(",".join(str(c) for c in row) + "\n")

    make_phase_figure(all_results)
    make_bifurcation_figure()

    with open(os.path.join(LOG, "liu_model.log"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(_lines) + "\n")
    say(f"\nwrote {TAB}\\liu_fixed_points.csv")
    say(f"wrote {FIG}\\liu_phase_planes.png")
    say(f"wrote {FIG}\\liu_bifurcation.png")


# ---------------------------------------------------------------------------
def make_phase_figure(all_results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 4, figsize=(19.5, 5.0))
    grid = np.linspace(1e-4, 1.8, 700)

    for ax, (label, (m, res)) in zip(axes, all_results.items()):
        SS, HH = np.meshgrid(grid, grid)
        dS = m.dS(SS, HH)
        dH = m.dH(SS, HH)
        # Liu et al. plot Sir2 on x, HAP on y -- follow that here.
        ax.contour(SS, HH, dS, levels=[0.0], colors="#2874A6", linewidths=2.0)
        ax.contour(SS, HH, dH, levels=[0.0], colors="#CB4335", linewidths=2.0)

        q = np.linspace(0.02, 1.75, 13)
        QS, QH = np.meshgrid(q, q)
        U, V = m.dS(QS, QH), m.dH(QS, QH)
        N = np.hypot(U, V)
        N[N == 0] = 1.0
        ax.quiver(QS, QH, U / N, V / N, color="#A6ACAF", width=0.005,
                  scale=26, zorder=1)

        for r in res:
            S, H = r["x"]
            ok, _ = m.in_sweet_spot(r["x"])
            if r["stable"]:
                ax.plot(S, H, "o", ms=10, mfc="k", mec="k", zorder=5)
            else:
                ax.plot(S, H, "o", ms=10, mfc="white", mec="k", mew=1.8,
                        zorder=5)
            if ok:
                ax.plot(S, H, "o", ms=19, mfc="none",
                        mec="#27AE60", mew=2.0, zorder=4)

        # the 15-70 % sweet-spot box
        import matplotlib.patches as mpatches
        ax.add_patch(mpatches.Rectangle(
            (0.15 * m.S_total, 0.15 * m.H_total),
            0.55 * m.S_total, 0.55 * m.H_total,
            fill=False, ls="--", ec="#27AE60", lw=1.1, zorder=2))

        ax.set_xlim(0, 1.8)
        ax.set_ylim(0, 2.1)
        ax.set_xlabel("Sir2 (AU)")
        ax.set_ylabel("HAP (AU)")
        ax.set_title(label, fontsize=10)

    axes[0].plot([], [], color="#2874A6", lw=2, label="Sir2 nullcline")
    axes[0].plot([], [], color="#CB4335", lw=2, label="HAP nullcline")
    axes[0].plot([], [], "o", ms=8, mfc="k", mec="k", label="stable")
    axes[0].plot([], [], "o", ms=8, mfc="white", mec="k", label="unstable")
    axes[0].plot([], [], "s", ms=8, mfc="none", mec="#27AE60",
                 label="15-70% sweet spot")
    axes[0].legend(fontsize=8, loc="upper right", framealpha=0.95)

    fig.suptitle("Liu et al. 2024 Sir2-HAP model, reproduced from the authors' "
                 "archived parameters (compare their Fig. 3C)", fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "liu_phase_planes.png"), dpi=165)
    plt.close(fig)


def make_bifurcation_figure():
    """Reproduce the structure of Liu et al. Fig. 4A/4B left panels:
    fixed-point Sir2 value against glucose, WT vs 2x Sir2."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.0), sharey=True)
    Ds = np.logspace(np.log10(0.005), np.log10(5.0), 160)

    for ax, (title, fold, g2) in zip(
            axes, [("WT", 1.0, 1.0), ("2x Sir2  (kappa=1.2, gamma_2=0.6)", 1.2, 0.6)]):
        sweet_D = []
        for D in Ds:
            m = LiuSir2Hap.from_glucose(D, sir2_fold=fold, gamma_2=g2)
            for e in multistart_fsolve(m, (0.0, 2.2), (0.0, 2.2), n_grid=26,
                                       dedup_tol=3e-3, residual_tol=1e-9):
                r = analyse_equilibrium(m, e["x"])
                S, H = r["x"]
                ok, _ = m.in_sweet_spot(r["x"])
                col = "k" if r["stable"] else "0.65"
                ax.plot(D, S, ".", color=col, ms=3.5, zorder=3)
                if ok and r["stable"]:
                    sweet_D.append(D)
        if sweet_D:
            ax.axvspan(min(sweet_D), max(sweet_D), color="#AED6F1", alpha=0.55,
                       zorder=0,
                       label=f"longevity FP exists\n({min(sweet_D):.3f}-"
                             f"{max(sweet_D):.3f} % glucose)")
            ax.legend(fontsize=9, loc="upper right")
        ax.set_xscale("log")
        ax.set_xlabel("glucose (%)")
        ax.set_title(title, fontsize=11)
    axes[0].set_ylabel("Sir2 at fixed point (AU)")
    fig.suptitle("Bifurcation of the Sir2-HAP fixed points with glucose "
                 "(black = stable, grey = unstable) -- compare Liu Fig. 4A/4B",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "liu_bifurcation.png"), dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    main()
