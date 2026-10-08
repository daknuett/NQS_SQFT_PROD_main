import os

import json

import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.style.use(snakemake.params.mplstyle)

import sys
sys.path.append(snakemake.params.module_path)
from statistic.errorformat import error_format_symmetricsystematic

levels_files = [snakemake.input.gs_A, snakemake.input.gs_B, snakemake.input.gs_C]
n_levels = len(levels_files)

bare_mass = float(snakemake.wildcards.bare_mass)
ainvsquared = float(snakemake.wildcards.ainvsquared)
lbd = float(snakemake.wildcards.lbd)
ndof = int(snakemake.wildcards.ndof)

central = np.zeros(n_levels)
stat_err = np.zeros(n_levels)
sys_err = np.zeros(n_levels)
degeneracy = np.zeros(n_levels, dtype=int)
for n, f in enumerate(levels_files):
    clusters = np.load(f)                        # (n_clusters, 4): E, stat, sys, degeneracy
    top = clusters[np.argmax(clusters[:, 3])]    # the consensus cluster (most seeds)
    central[n], stat_err[n], sys_err[n] = top[0], top[1], top[2]
    degeneracy[n] = int(top[3])
total_err = np.sqrt(stat_err**2 + sys_err**2)

omega_k = lambda beta, k, N: np.sqrt(bare_mass - 2 * beta * (np.cos(2 * np.pi * k / N) - 1))
has_reference = (lbd == 0.0) and (bare_mass > 0.0)
if has_reference:
    e_gs = float((0.5 * omega_k(ainvsquared, np.arange(0, ndof, 1), ndof)).sum())
    omega_0 = float(omega_k(ainvsquared, 0, ndof))
    expect = [e_gs + (n + 1) * omega_0 for n in range(n_levels)]

e_labels = [f"$E_{{{n + 1}}}$" for n in range(n_levels)]
level_energies = "\n".join(
    f"$E_{n + 1} = {error_format_symmetricsystematic(central[n], stat_err[n], sys_err[n])}$"
    for n in range(n_levels))

fig, ax = plt.subplots()
plt.suptitle("Tower spectrum from OrthoITE (clustered)"
             "\n" fr"$m_b = {snakemake.wildcards.bare_mass}$, $\lambda_b = {snakemake.wildcards.lbd}$"
             r", $a_{I,b} = " f"{snakemake.wildcards.ainvsquared}$")
ax.errorbar(e_labels, central, stat_err, fmt="^", fillstyle="none", color="C0")
ax.errorbar(e_labels, central, total_err, fmt="^", fillstyle="none", color="C0", label=level_energies)
ax.set_ylabel("$E$")
ax.legend()
if has_reference:
    for e in expect:
        ax.axhline(e, color="k", lw=.7)
    ax.axhline(e_gs, color="k", lw=.7)
plt.savefig(snakemake.output.plot)

result = {
    "bare_mass": bare_mass, "ainvsquared": ainvsquared, "lbd": lbd, "ndof": ndof,
    "model_layout": snakemake.wildcards.model_layout,
    "t_stop": float(snakemake.wildcards.t_stop), "steps": int(snakemake.wildcards.steps),
    "levels": {f"E{n + 1}": {"E": float(central[n]), "err_stat": float(stat_err[n]),
                             "err_sys": float(sys_err[n]), "degeneracy": int(degeneracy[n])}
               for n in range(n_levels)},
}
if has_reference:
    result["free_reference"] = {"vacuum": e_gs, **{f"E{n + 1}": expect[n] for n in range(n_levels)}}
with open(snakemake.output.results, "w") as fp:
    json.dump(result, fp, indent=2)
