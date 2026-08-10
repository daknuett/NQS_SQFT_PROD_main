"""(b) DELIVERABLE: vacuum energy and mass of all three theories, collected into one place.

The rest-frame-only counterpart of `spectrum.py`. Reads each workflow's rest-frame results file
and writes:

  results/spectrum_restframe.json           E_Omega and m_0 per theory, with both errors
  plots_publication/spectrum_restframe.pdf  the two of them, three theories side by side

Nothing is fitted here -- each workflow owns its extraction, this only assembles. The momentum
legs and 01_01's gap-fit cross-check are deliberately absent: they are not measured yet. Once they
are, `spectrum.py` supersedes this file rather than extending it.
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

assert len(spectra) == len(labels), (len(spectra), labels)


def total_error(err_stat, err_sys):
    """Statistical and systematic added in quadrature, for display only.

    They are kept separate in the JSON: the systematic comes from the manifold error along the ITE
    trajectory and is correlated between states of the same run, so quadrature is right for one
    number in isolation and wrong for a difference of two. The mass below is NOT formed here for
    that reason -- it is taken from the workflow, which propagated it through the bootstrap.
    """
    return float(np.sqrt(err_stat ** 2 + err_sys ** 2))


# ------------------------------------------------------------------------------------------
# results/spectrum_restframe.json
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
        "states": {"vacuum": s["states"]["vacuum"], "rest": s["states"]["rest"]},
        "mass": s["mass"],
        **({"free_reference": s["free_reference"]} if "free_reference" in s else {}),
    }

with open(snakemake.output.results, "w") as fp:
    json.dump(result, fp, indent=2)


# ------------------------------------------------------------------------------------------
# plots_publication/spectrum_restframe.pdf
# ------------------------------------------------------------------------------------------
# Two panels rather than one: E_Omega and m_0 differ by more than an order of magnitude, so a
# shared axis would compress the mass -- the number of interest -- into the thickness of a marker.
fig, (ax_vac, ax_mass) = plt.subplots(nrows=1, ncols=2)
plt.suptitle("Vacuum energy and one-particle mass, lattice units")

for i, (label, s) in enumerate(zip(labels, spectra)):
    vac = s["states"]["vacuum"]
    ax_vac.errorbar([label], [vac["E"]], [vac["err_stat"]], fmt="^", fillstyle="none",
                    color=f"C{i}")
    ax_vac.errorbar([label], [vac["E"]], [total_error(vac["err_stat"], vac["err_sys"])],
                    fmt="^", fillstyle="none", color=f"C{i}")

    m = s["mass"]
    ax_mass.errorbar([label], [m["m_0"]], [m["err_stat"]], fmt="o", fillstyle="none",
                     color=f"C{i}")
    ax_mass.errorbar([label], [m["m_0"]], [total_error(m["err_stat"], m["err_sys"])],
                     fmt="o", fillstyle="none", color=f"C{i}")

# The free theory is the one branch with an exact answer to compare against.
for i, s in enumerate(spectra):
    if "free_reference" not in s:
        continue
    ref = s["free_reference"]
    ax_vac.axhline(ref["vacuum"], color="k", lw=.7)
    ax_mass.axhline(ref["k0"] - ref["vacuum"], color="k", lw=.7,
                    label="free theory")

ax_vac.set_ylabel(r"$E_\Omega$")
ax_mass.set_ylabel("$m_0$")
for ax in (ax_vac, ax_mass):
    ax.tick_params(axis="x", labelrotation=30)
ax_mass.legend()

plt.savefig(snakemake.output.plot)
print(json.dumps(result, indent=2))
