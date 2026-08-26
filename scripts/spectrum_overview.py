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


def ortho_excitations(s, vacuum):
    return [(f"$E_{n[-1]}$", st["E"] - vacuum, st["err_stat"], st["err_sys"])
            for n, st in s["levels"].items()]


fig, ax = plt.subplots(figsize=(12, 11))
plt.suptitle(snakemake.params.title)

gs_done, ortho_done = False, False
for i, (label, gs, ortho) in enumerate(zip(labels, gs_spectra, ortho_spectra)):
    vacuum = gs["states"]["vacuum"]["E"]
    for _, e, stat, sys in gs_excitations(gs):
        total = np.sqrt(stat ** 2 + sys ** 2)
        ax.errorbar([i - 0.15], [e], [stat], fmt="o", fillstyle="none", color="C0")
        ax.errorbar([i - 0.15], [e], [total], fmt="o", fillstyle="none", color="C0",
                    label=None if gs_done else "Modified Hamiltonian")
        gs_done = True
    for _, e, stat, sys in ortho_excitations(ortho, vacuum):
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


rows = []
for label, gs, ortho in zip(labels, gs_spectra, ortho_spectra):
    vac = gs["states"]["vacuum"]
    rows.append(f"{label} & Unmodified Hamiltonian & $\\tilde{{E}}_\\Omega$ & $"
                + error_format_symmetricsystematic(vac["E"], vac["err_stat"], vac["err_sys"]) + r"$ \\")
    label = ""
    lbl = "Modified Hamiltonian"
    for name, e, stat, sys in gs_excitations(gs, skip_extra=True):
        rows.append(f"{label} & {lbl} & {name} & $"
                    + error_format_symmetricsystematic(e, stat, sys) + r"$ \\")
        lbl = ""
    lbl = "OrthoITE"
    for name, e, stat, sys in ortho_excitations(ortho, vac["E"]):
        rows.append(f"{label} & {lbl} & {name} & $"
                    + error_format_symmetricsystematic(e, stat, sys) + r"$ \\")
        lbl = ""
    rows.append("\\hline")

with open(snakemake.output.table, "w") as fp:
    fp.write(r"\begin{tabular}{llcc}" + "\n")
    fp.write("\\hline\n")
    fp.write(r"theory & method & level & $aE$ \\" + "\n")
    fp.write("\\hline\n")
    fp.write("\n".join(rows) + "\n")
    fp.write("\\hline\n")
    fp.write(r"\end{tabular}" + "\n")

print(open(snakemake.output.table).read())
