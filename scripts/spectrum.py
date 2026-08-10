"""(b) DELIVERABLE: the one-particle spectrum of all three theories, collected into one place.

Reads each workflow's results file and writes:

  results/spectrum.json          every extracted number with its statistical and systematic error
  plots_publication/spectrum.pdf the dispersion E(k) - E_vac for the three theories side by side

Nothing is fitted here. Each workflow owns its own extraction and error model; this script only
assembles what they produced, so a change in how a number is obtained is made in one place and
shows up here unchanged.

The free branch additionally carries the gap-fit cross-check from 01_01: the same mass obtained
by fitting the ITE relaxation rather than by subtracting two plateau energies. The two routes are
statistically independent in their systematics, so a disagreement between them is informative in
a way that either number alone is not.
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import json

import numpy as np
import matplotlib
import matplotlib.pyplot as plt

matplotlib.style.use(snakemake.params.mplstyle)

labels = list(snakemake.params.labels)
spectra = [json.load(open(f)) for f in snakemake.input.spectra]
gap = json.load(open(snakemake.input.gap))

assert len(spectra) == len(labels), (len(spectra), labels)


def total_error(err_stat, err_sys):
    """Statistical and systematic added in quadrature, for display only.

    They are kept separate in the JSON: the systematic comes from the manifold error along the
    ITE trajectory and is correlated between states of the same run, so quadrature is right for
    one number in isolation and wrong for a difference of two.
    """
    return float(np.sqrt(err_stat ** 2 + err_sys ** 2))


# ------------------------------------------------------------------------------------------
# results/spectrum.json
# ------------------------------------------------------------------------------------------
result = {"theories": {}}
for label, s in zip(labels, spectra):
    result["theories"][label] = {
        "bare_mass": s["bare_mass"],
        "lbd": s["lbd"],
        "ndof": s["ndof"],
        "model_layout": s["model_layout"],
        "t_stop": s["t_stop"],
        "steps": s["steps"],
        "states": s["states"],
        "mass": s["mass"],
        **({"free_reference": s["free_reference"]} if "free_reference" in s else {}),
    }

# The free branch's second route to the same mass.
result["theories"]["free"]["gap_fit_routes"] = gap["routes"]

with open(snakemake.output.results, "w") as fp:
    json.dump(result, fp, indent=2)


# ------------------------------------------------------------------------------------------
# plots_publication/spectrum.pdf
# ------------------------------------------------------------------------------------------
# Excitation energies rather than total energies: E_vac differs by O(1) between the theories
# (different couplings, same lattice), so plotting E itself would put the three on scales that
# hide the structure being compared. E - E_vac is the physical spectrum.
fig, (ax_disp, ax_mass) = plt.subplots(nrows=1, ncols=2)
plt.suptitle("One-particle spectrum, lattice units")

for i, (label, s) in enumerate(zip(labels, spectra)):
    states = s["states"]
    ks, vals, errs = [], [], []
    for k, key in [(0, "rest"), (1, "k1"), (2, "k2")]:
        if key not in states:
            continue
        st = states[key]
        ks.append(k)
        vals.append(st["excitation"])
        errs.append(total_error(st["excitation_err_stat"], st["excitation_err_sys"]))
    ax_disp.errorbar(ks, vals, errs, fmt="o", fillstyle="none", color=f"C{i}", label=label)

    if "free_reference" in s:
        ref = s["free_reference"]
        ref_k = [k for k in ks if f"k{k}" in ref or k == 0]
        ref_v = [ref[f"k{k}"] - ref["vacuum"] for k in ref_k]
        ax_disp.plot(ref_k, ref_v, "k_", ms=14, ls="none",
                     label="free theory" if i == 0 else None)

ax_disp.set_xlabel("momentum mode $k$")
ax_disp.set_ylabel(r"$E(k) - E_\Omega$")
ax_disp.set_xticks([0, 1, 2])
ax_disp.legend()

# The mass, per theory, plus the free branch's independent gap-fit routes.
mass_labels, mass_vals, mass_errs, mass_colors = [], [], [], []
for i, (label, s) in enumerate(zip(labels, spectra)):
    mass_labels.append(label)
    mass_vals.append(s["mass"]["m_0"])
    mass_errs.append(total_error(s["mass"]["err_stat"], s["mass"]["err_sys"]))
    mass_colors.append(f"C{i}")

ax_mass.errorbar(mass_labels, mass_vals, mass_errs, fmt="o", fillstyle="none", color="C0",
                 ls="none")
for x, y, e, c in zip(mass_labels, mass_vals, mass_errs, mass_colors):
    ax_mass.errorbar([x], [y], [e], fmt="o", fillstyle="none", color=c)

# The free branch's other two routes to m_0, offset so they are distinguishable at the same x.
routes = gap["routes"]
for j, (name, marker) in enumerate((("gap_fit", "D"), ("superposition", "^")), start=1):
    if "gap" not in routes.get(name, {}):
        continue
    ax_mass.plot([0], [routes[name]["gap"]], marker, color="C0", fillstyle="none",
                 label=f"free, {name}")

if "free_reference" in spectra[0]:
    ax_mass.plot([0], [spectra[0]["free_reference"]["k0"] - spectra[0]["free_reference"]["vacuum"]],
                 "k_", ms=14, label="free theory")

ax_mass.set_ylabel("$m_0$")
ax_mass.legend()

plt.savefig(snakemake.output.plot)
print(json.dumps(result, indent=2))
