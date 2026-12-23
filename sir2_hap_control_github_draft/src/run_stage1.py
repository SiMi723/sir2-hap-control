"""
Stage I/II reproduction run: native Sir2-HAP toggle switch of Zhou et al. 2023.

Produces:
  results/tables/zhou_toggle_fixed_points.csv
  results/tables/zhou_toggle_jacobian_check.txt
  results/figures/zhou_toggle_phase_plane.png
  results/logs/stage1.log

Run:  python src/run_stage1.py
"""

from __future__ import annotations

import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from native_network import ZhouToggle, load_config                 # noqa: E402
from equilibrium_analysis import (nullcline_intersections,          # noqa: E402
                                  multistart_fsolve, nullcline_branches)
from stability_analysis import analyse_equilibrium, unstable_subspace  # noqa: E402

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


def main():
    cfg = load_config()["zhou2023_toggle"]
    tog = ZhouToggle(
        k_sir_prod=cfg["k_sir_prod"], k_sir_deg=cfg["k_sir_deg"],
        k_sir_prod_base=cfg["k_sir_prod_base"], KM_HonS=cfg["KM_HonS"],
        KM_pos2=cfg["KM_pos2"], Total=cfg["Total"],
        k_hap_prod=cfg["k_hap_prod"], k_hap_deg=cfg["k_hap_deg"],
        k_hap_prod_base=cfg["k_hap_prod_base"], KM_SonH=cfg["KM_SonH"],
        KM_pos=cfg["KM_pos"], n3=cfg["n3"], n4=cfg["n4"],
        neg_strength1=cfg["neg_strength1"], neg_strength2=cfg["neg_strength2"])

    say("=" * 78)
    say("NATIVE Sir2-HAP TOGGLE  --  Zhou et al. 2023, Science 380, Fig. 1B")
    say("source: science_aging_model-main/toggle_switch_phase.m (verbatim params)")
    say("=" * 78)

    # ---------------- equilibria -----------------------------------------
    eqs = nullcline_intersections(tog, h_lo=0.0, h_hi=1200.0, n_scan=8000)
    say(f"\nnullcline-intersection method found {len(eqs)} equilibria "
        f"with |f|_inf <= 1e-6")

    cross = multistart_fsolve(tog, (0.0, 1200.0), (0.0, 1200.0), n_grid=70)
    say(f"independent multistart-fsolve cross-check found {len(cross)}")

    # ---------------- stability ------------------------------------------
    say("\n" + "-" * 78)
    say(f"{'#':>2} {'HAP (x)':>10} {'Sir2 (y)':>10} {'residual':>10} "
        f"{'lambda_1':>12} {'lambda_2':>12}  classification")
    say("-" * 78)

    rows = [("idx", "HAP", "Sir2", "residual", "lambda1_re", "lambda1_im",
             "lambda2_re", "lambda2_im", "trace", "det", "classification",
             "jac_fd_rel_err")]
    results = []
    maxerr = 0.0
    for i, e in enumerate(eqs, 1):
        r = analyse_equilibrium(tog, e["x"])
        results.append(r)
        S, H = r["x"]
        l1, l2 = r["eigenvalues"]
        maxerr = max(maxerr, r["jacobian_fd_rel_error"])
        say(f"{i:>2} {H:>10.2f} {S:>10.2f} {r['residual']:>10.1e} "
            f"{l1.real:>12.5f} {l2.real:>12.5f}  {r['classification']}")
        rows.append((i, f"{H:.6f}", f"{S:.6f}", f"{r['residual']:.3e}",
                     f"{l1.real:.8f}", f"{l1.imag:.8f}",
                     f"{l2.real:.8f}", f"{l2.imag:.8f}",
                     f"{r['trace']:.8f}", f"{r['det']:.8e}",
                     r["classification"], f"{r['jacobian_fd_rel_error']:.2e}"))

    n_stable = sum(1 for r in results if r["stable"])
    say("-" * 78)
    say(f"total fixed points : {len(results)}")
    say(f"stable             : {n_stable}")
    say(f"unstable           : {len(results) - n_stable}")
    say(f"\nhand-derived Jacobian vs central difference, worst relative"
        f" error over all equilibria: {maxerr:.2e}")

    say("\nPublished claim (Li et al. 2020 main text, p.4; Zhou et al. 2023"
        " Fig. 1B):")
    say("  'there are seven fixed points for WT, among which three are stable'")
    verdict = "MATCH" if (len(results) == 7 and n_stable == 3) else "MISMATCH"
    say(f"  reproduction verdict: {verdict}")

    # ---------------- unstable directions at the saddles -----------------
    say("\n" + "-" * 78)
    say("Unstable directions (where a controller must have authority)")
    say("-" * 78)
    for i, r in enumerate(results, 1):
        us = unstable_subspace(r)
        if not us:
            continue
        S, H = r["x"]
        for lam, v in us:
            # v is in (S, H) order
            say(f"  FP{i} at (HAP={H:8.2f}, Sir2={S:8.2f})  "
                f"lambda={lam.real:+.5f}  escape direction "
                f"(dSir2, dHAP) = ({v[0]:+.4f}, {v[1]:+.4f})   "
                f"timescale 1/lambda = {1.0/lam.real:8.2f} h")

    with open(os.path.join(TAB, "zhou_toggle_fixed_points.csv"), "w",
              encoding="utf-8") as fh:
        for row in rows:
            fh.write(",".join(str(c) for c in row) + "\n")

    # ---------------- figure ---------------------------------------------
    make_figure(tog, results)

    with open(os.path.join(LOG, "stage1.log"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(_lines) + "\n")
    say(f"\nwrote {TAB}\\zhou_toggle_fixed_points.csv")
    say(f"wrote {FIG}\\zhou_toggle_phase_plane.png")
    say(f"wrote {LOG}\\stage1.log")


def make_figure(tog, results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.integrate import solve_ivp

    nc = nullcline_branches(tog,
                            h_grid=np.linspace(0, 1100, 3000),
                            s_grid=np.linspace(0, 1200, 3000))

    fig, ax = plt.subplots(figsize=(7.2, 6.4))

    # vector field, plotted the authors' way (HAP on x, Sir2 on y)
    hq = np.linspace(0, 1100, 16)
    sq = np.linspace(0, 1200, 16)
    X, Y = np.meshgrid(hq, sq)
    U = tog.dH(Y, X)
    V = tog.dS(Y, X)
    N = np.hypot(U, V)
    N[N == 0] = 1.0
    ax.quiver(X, Y, U / N, V / N, color="#99A3A4", width=0.0032,
              scale=34, zorder=1)

    ax.plot(nc["sir2"][:, 0], nc["sir2"][:, 1], ".", ms=1.1,
            color="#CB4335", zorder=2, label="Sir2 nullcline  (dS/dt = 0)")
    ax.plot(nc["hap"][:, 1], nc["hap"][:, 0], ".", ms=1.1,
            color="#2874A6", zorder=2, label="HAP nullcline  (dH/dt = 0)")

    # a few trajectories
    for s0, h0 in [(600, 150), (600, 500), (900, 300), (200, 600),
                   (1100, 900), (300, 200), (700, 380), (100, 1000)]:
        sol = solve_ivp(tog.rhs, (0, 4000), [s0, h0], rtol=1e-9, atol=1e-9,
                        dense_output=True, max_step=5.0)
        ax.plot(sol.y[1], sol.y[0], "-", lw=0.8, color="0.35", alpha=0.75,
                zorder=3)

    for r in results:
        S, H = r["x"]
        if r["stable"]:
            ax.plot(H, S, "o", ms=11, mfc="#17202A", mec="k", mew=1.4, zorder=5)
        else:
            ax.plot(H, S, "o", ms=11, mfc="white", mec="k", mew=1.8, zorder=5)

    ax.set_xlim(0, 1100)
    ax.set_ylim(0, 1200)
    ax.set_xlabel("HAP (AU)")
    ax.set_ylabel("Sir2 (AU)")
    ax.set_title("Native Sir2-HAP toggle, reproduced from Zhou et al. 2023\n"
                 "filled = stable, open = unstable", fontsize=11)
    ax.legend(loc="upper right", fontsize=9, framealpha=0.95)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "zhou_toggle_phase_plane.png"), dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
