"""Tower spectrum from the OrthoITE legs.

Each leg's finalE extraction gives one number -- the top of its tower: leg A -> level 1, leg B ->
level 2, leg C -> level 3. Here the four seeds of each leg are model-averaged (the same weighted
average as scripts/analysis/03_energy_modelaveraging.py.ipynb) and the three levels are plotted on
one figure. There is no measured vacuum in this workflow; the free-theory levels are drawn as
reference lines only.
"""

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import json

import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.style.use(snakemake.params.mplstyle)

import sys
sys.path.append(snakemake.params.module_path)
from statistic.errorformat import error_format_symmetricsystematic

estimates = [snakemake.input.est_A, snakemake.input.est_B, snakemake.input.est_C]
bootstraps = [snakemake.input.bs_A, snakemake.input.bs_B, snakemake.input.bs_C]
n_levels = len(estimates)

bare_mass = float(snakemake.wildcards.bare_mass)
ainvsquared = float(snakemake.wildcards.ainvsquared)
ndof = int(snakemake.wildcards.ndof)
lbd = float(snakemake.wildcards.lbd)

# Model average the seeds of one level, exactly as 03_energy_modelaveraging: inverse-error weighting,
# bootstrap through the average for the statistical error, pseudo-bootstrap for the systematic.
rng = np.random.default_rng(0)

central = np.zeros(n_levels)
stat_err = np.zeros(n_levels)
sys_err = np.zeros(n_levels)
boot_centrals = None
pseudo_centrals = None

for lvl, (est_files, bs_files) in enumerate(zip(estimates, bootstraps)):
    means = np.array([np.load(f)[0, 0] for f in est_files])
    stds = np.array([np.load(f)[0, 1] for f in est_files])
    systematics = np.array([np.load(f)[0, 2] for f in est_files])
    boots = np.array([np.load(f)[0] for f in bs_files])          # (n_seeds, n_boot)
    n_seeds, n_boot = boots.shape

    if boot_centrals is None:
        boot_centrals = np.zeros((n_levels, n_boot))
        pseudo_centrals = np.zeros((n_levels, n_boot))

    weights = 1 / np.sqrt(stds**2 + systematics**2)
    central[lvl] = np.average(means, weights=weights)

    boot_centrals[lvl] = np.array([np.average(boots[:, k], weights=weights) for k in range(n_boot)])
    stat_err[lvl] = np.std(boot_centrals[lvl], ddof=1)

    pseudo_shifts = rng.normal(0, 1, size=(n_boot, n_seeds)) * systematics[None, :]
    pseudo_centrals[lvl] = np.array([np.average(means + pseudo_shifts[k], weights=weights)
                                     for k in range(n_boot)])
    sys_err[lvl] = np.std(pseudo_centrals[lvl], ddof=1)

total_err = np.sqrt(stat_err**2 + sys_err**2)

# Free-theory reference: omega_k is the exact lattice dispersion, e_gs the vacuum. Level n is the
# n-particle-at-rest state, e_gs + n * omega_0. Only meaningful at lbd = 0, m_b^2 > 0.
omega_k = lambda beta, k, N: np.sqrt(bare_mass - 2 * beta * (np.cos(2 * np.pi * k / N) - 1))
has_reference = (lbd == 0.0) and (bare_mass > 0.0)
if has_reference:
    e_gs = float((0.5 * omega_k(ainvsquared, np.arange(0, ndof, 1), ndof)).sum())
    omega_0 = float(omega_k(ainvsquared, 0, ndof))
    expect = [e_gs + (n + 1) * omega_0 for n in range(n_levels)]

# Same figure as scripts/analysis/04_spectrum.py.ipynb: left region one narrow column per state
# (the excitation above the vacuum), right region the absolute energies with the reference lines.
# There is no measured vacuum here, so the left panel uses the exact free vacuum e_gs and only
# appears for the free theory; the interacting theories get the absolute panel alone.
from matplotlib.gridspec import GridSpec

e_labels = [f"$E_{{{n + 1}}}$" for n in range(n_levels)]
level_energies = "\n".join(
    f"$E_{n + 1} = {error_format_symmetricsystematic(central[n], stat_err[n], sys_err[n])}$"
    for n in range(n_levels))

fig = plt.figure()
plt.suptitle("Tower spectrum from OrthoITE"
             "\n" fr"$m_b = {snakemake.wildcards.bare_mass}$, $\lambda_b = {snakemake.wildcards.lbd}$"
             r", $a_{I,b} = " f"{snakemake.wildcards.ainvsquared}$")

if has_reference:
    exc = central - e_gs
    gs1 = GridSpec(n_levels, n_levels, hspace=0.0, left=0.05, right=0.48)
    gs2 = GridSpec(n_levels, n_levels, left=0.55, right=0.98)
    for n in range(n_levels):
        ax1 = fig.add_subplot(gs1[:, n])
        ax1.errorbar(e_labels[n], exc[n], stat_err[n], fmt="o", fillstyle="none", color="C0")
        ax1.errorbar(e_labels[n], exc[n], total_err[n], fmt="o", fillstyle="none", color="C0")
        ax1.tick_params(axis="x", labelrotation=30)
        ax1.axhline(expect[n] - e_gs, color="k")
    ax2 = fig.add_subplot(gs2[:, :])
else:
    ax2 = fig.add_subplot(1, 1, 1)

ax2.errorbar(e_labels, central, stat_err, fmt="^", fillstyle="none", color="C0")
ax2.errorbar(e_labels, central, total_err, fmt="^", fillstyle="none", color="C0", label=level_energies)
ax2.set_ylabel("$E$")
ax2.legend()
if has_reference:
    for e in expect:
        ax2.axhline(e, color="k", lw=.7)
    ax2.axhline(e_gs, color="k", lw=.7)

plt.savefig(snakemake.output.plot)

result = {
    "bare_mass": bare_mass, "ainvsquared": ainvsquared, "lbd": lbd, "ndof": ndof,
    "model_layout": snakemake.wildcards.model_layout,
    "t_stop": float(snakemake.wildcards.t_stop), "steps": int(snakemake.wildcards.steps),
    "levels": {f"E{n + 1}": {"E": float(central[n]), "err_stat": float(stat_err[n]),
                             "err_sys": float(sys_err[n])} for n in range(n_levels)},
}
if has_reference:
    result["free_reference"] = {"vacuum": e_gs,
                                **{f"E{n + 1}": expect[n] for n in range(n_levels)}}
with open(snakemake.output.results, "w") as fp:
    json.dump(result, fp, indent=2)

np.save(snakemake.output.gap, np.stack([central, stat_err, sys_err], axis=1))
np.save(snakemake.output.gap_bootstraps, np.stack([boot_centrals, pseudo_centrals], axis=1))
