import os


import json

import numpy as np
import matplotlib
import matplotlib.pyplot as plt

matplotlib.style.use(snakemake.params.mplstyle)

import sys
sys.path.append(snakemake.params.module_path)
from statistic.errorformat import error_format_symmetricsystematic

labels = list(snakemake.params.labels)
gs_spectra = [json.load(open(f)) for f in snakemake.input.gs]
ortho_spectra = [json.load(open(f)) for f in snakemake.input.ortho]
assert len(gs_spectra) == len(ortho_spectra) == len(labels)


def gs_excitations(s, skip_extra=False):
    name_tex = {"rest": "$k=0$", "k1": "$k=1$", "k2": "$k=2$"}
    out = [(name_tex[n], st["excitation"], st["excitation_err_stat"], st["excitation_err_sys"])
           for n, st in s["states"].items() if n != "vacuum"]
    if not skip_extra:
        out += [(f"$k={e['selector'][-1]}$:{e['level']}", e["excitation"], e["excitation_err_stat"],
                 e["excitation_err_sys"]) for e in s.get("extra_levels", [])]
    return out


def ortho_excitations(s, skip_extra=False):
    out = [(f"$E_{n[-1]}$", st["excitation"], st["excitation_err_stat"], st["excitation_err_sys"])
           for n, st in s["states"].items() if n != "vacuum"]
    if not skip_extra:
        out += [(f"$E_{e['selector'][-1]}$:{e['level']}", e["excitation"], e["excitation_err_stat"],
                 e["excitation_err_sys"]) for e in s.get("extra_levels", [])]
    return out


fig, ax = plt.subplots(figsize=(12, 11))
plt.suptitle(snakemake.params.title)

gs_done, ortho_done = False, False
for i, (label, gs, ortho) in enumerate(zip(labels, gs_spectra, ortho_spectra)):
    for _, e, stat, sys in gs_excitations(gs):
        total = np.sqrt(stat ** 2 + sys ** 2)
        ax.errorbar([i - 0.15], [e], [stat], fmt="o", fillstyle="none", color="C0")
        ax.errorbar([i - 0.15], [e], [total], fmt="o", fillstyle="none", color="C0",
                    label=None if gs_done else "Modified Hamiltonian")
        gs_done = True
    for _, e, stat, sys in ortho_excitations(ortho):
        total = np.sqrt(stat ** 2 + sys ** 2)
        ax.errorbar([i + 0.15], [e], [stat], fmt="^", fillstyle="none", color="C1")
        ax.errorbar([i + 0.15], [e], [total], fmt="^", fillstyle="none", color="C1",
                    label=None if ortho_done else "OrthoITE")
        ortho_done = True

ax.set_xticks(range(len(labels)), labels)
ax.set_xlim(-0.5, len(labels) - 0.5)
ax.set_ylabel(r"$aE$")
ax.legend(loc="best")

plt.savefig(snakemake.output.plot)


# One row per level, one column group per theory: NQS, analytic (free theory only), HMC.
# The HMC cells are left blank until the HMC results exist.
ndof, ainvsquared = snakemake.params.ndof, snakemake.params.ainvsquared
bare_masses, lbds = list(snakemake.params.bare_masses), list(snakemake.params.lbds)
has_analytic = [lbd == 0.0 and m > 0.0 for m, lbd in zip(bare_masses, lbds)]
omega_k = lambda m, k: np.sqrt(m + 4 * ainvsquared * np.sin(np.pi * k / ndof) ** 2)

levels = [("Unmodified Hamiltonian", r"$\tilde{E}_\Omega$")]
levels += [("Modified Hamiltonian" if i == 0 else "", name)
           for i, (name, _, _, _) in enumerate(gs_excitations(gs_spectra[0], skip_extra=True))]
levels += [("OrthoITE" if i == 0 else "", name)
           for i, (name, _, _, _) in enumerate(ortho_excitations(ortho_spectra[0], skip_extra=True))]

cells = [[] for _ in levels]
for gs, ortho, m, analytic in zip(gs_spectra, ortho_spectra, bare_masses, has_analytic):
    vac = gs["states"]["vacuum"]
    nqs = [(r"$\tilde{E}_\Omega$", vac["E"], vac["err_stat"], vac["err_sys"])]
    nqs += gs_excitations(gs, skip_extra=True) + ortho_excitations(ortho, skip_extra=True)
    assert [name for name, _, _, _ in nqs] == [name for _, name in levels]
    if analytic:
        # Free theory: level E_n of the OrthoITE tower is the n-particle-at-rest state n * omega_0.
        exact = {r"$\tilde{E}_\Omega$": 0.5 * sum(omega_k(m, k) for k in range(ndof))}
        exact |= {f"$k={k}$": omega_k(m, k) for k in range(ndof)}
        exact |= {f"$E_{n}$": n * omega_k(m, 0) for n in range(1, 10)}
    for i, (name, e, stat, sys) in enumerate(nqs):
        cells[i].append("$" + error_format_symmetricsystematic(e, stat, sys) + "$")
        if analytic:
            cells[i].append(f"${exact[name]:.5f}$")
        cells[i].append("--" if i == 0 else "")

rows = [" & ".join([method, name] + c) + r" \\" for (method, name), c in zip(levels, cells)]
header_theory = " & ".join(["$aE$", ""] + [f"\\multicolumn{{{3 if a else 2}}}{{c}}{{{label}}}"
                                            for label, a in zip(labels, has_analytic)]) + r" \\"
header_method = " & ".join(["method", "level"] + [c for a in has_analytic
                                                  for c in (["NQS", "analytic", "HMC"] if a
                                                            else ["NQS", "HMC"])]) + r" \\"
n_cols = 2 + sum(3 if a else 2 for a in has_analytic)

with open(snakemake.output.table, "w") as fp:
    fp.write(r"\begin{tabular}{ll" + "c" * (n_cols - 2) + "}\n")
    fp.write("\\hline\n")
    fp.write(header_theory + "\n")
    fp.write(header_method + "\n")
    fp.write("\\hline\n")
    fp.write("\n".join(rows) + "\n")
    fp.write("\\hline\n")
    fp.write(r"\end{tabular}" + "\n")

print(open(snakemake.output.table).read())
