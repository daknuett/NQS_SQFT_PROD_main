# Root aggregator: the one-particle spectrum of all three theories in one figure and one file.

# (b) DELIVERABLE. Each workflow extracts its own numbers and writes them to a small JSON; this
# file only collects them. Nothing is re-fitted here.
#
# Each numbered directory is a self-contained Snakemake workflow that MUST run from inside itself
# (its rules reference ../lib, ../assets, ../workflow_common by relative path). Snakemake 8
# removed the `subworkflow` directive that used to express this, and `module`/`use rule` is not a
# replacement here because modules do not change the working directory -- every relative path in
# every rule would have to be rewritten. So the root shells out instead, which keeps each workflow
# independently runnable and keeps this file honest about what it does: it runs them, it does not
# absorb them.

import os
import sys

sys.path.insert(0, os.path.abspath("lib"))

from renorm import BARE_MASS, BARE_MASS_STRONG, AINVSQUARED, LBD_FREE, LBD_WEAK, LBD_STRONG

NDOF = 8
MODEL_LAYOUT = "C8R4E"
N_SAMPLES = 500
BOUNDARY = 10.0


def _results(bare_mass, lbd, t_stop, steps, name):
    return (f"data/{NDOF}_{bare_mass}_{AINVSQUARED}_{lbd}/{MODEL_LAYOUT}"
            f"/{N_SAMPLES}_{BOUNDARY}/results/{name}_{t_stop}_{steps}.json")


# The three theories, in the order they appear in the spectrum figure.
SPECTRUM_WORKFLOWS = {
    "02_01_spectrum_free": dict(label="free",
                                results=_results(BARE_MASS, LBD_FREE, 20.0, 2000, "spectrum")),
    "02_02_spectrum_weak": dict(label="weak",
                                results=_results(BARE_MASS, LBD_WEAK, 20.0, 2000, "spectrum")),
    "02_03_spectrum_strong": dict(label="strong",
                                  results=_results(BARE_MASS_STRONG, LBD_STRONG, 20.0, 2000,
                                                   "spectrum")),
}

# The gap-fit cross-check: a second, independent route to the free-theory mass.
GAP_WORKFLOW = "01_01_energy_gap_fits"
GAP_RESULTS = _results(BARE_MASS, LBD_FREE, 20.0, 2000, "gap")

WORKFLOWS = list(SPECTRUM_WORKFLOWS) + [GAP_WORKFLOW]


wildcard_constraints:
    wf = "|".join(WORKFLOWS),


rule all:
    input:
        "plots_publication/spectrum_gs.pdf",
        "data_publication/spectrum.tex",


# 01_01 reads ../02_01_spectrum_free's converged legs rather than recomputing them, so it cannot
# start until that workflow has produced them. Declaring the dependency here is what makes a
# single root invocation build the two in the right order.
def _workflow_prereqs(wc):
    if wc.wf == GAP_WORKFLOW:
        return [os.path.join("02_01_spectrum_free",
                             SPECTRUM_WORKFLOWS["02_01_spectrum_free"]["results"])]
    return []


rule build_workflow_results:
    input:
        _workflow_prereqs,
    output:
        "{wf}/data/{point}/results/{name}.json",
    # `{sys.executable} -m snakemake` rather than `uv run snakemake`: the child then provably runs
    # in the same environment as this workflow, and needs no `uv` on PATH.
    shell:
        "cd {wildcards.wf} && "
        "{sys.executable} -m snakemake -c1 data/{wildcards.point}/results/{wildcards.name}.json"


# The rest-frame-only counterpart of `rule spectrum` below: vacuum energy and mass for the three
# theories, with no momentum legs and no gap-fit cross-check. It exists because those two are not
# available yet -- the momentum selectors are untuned and 01_01 has not run -- while the rest-frame
# numbers are finished. Build it with `uv run snakemake -c1 spectrum_restframe`.
rule spectrum_restframe:
    params:
        mplstyle = os.path.abspath("assets/notes.mplstyle"),
        labels = [c["label"] for c in SPECTRUM_WORKFLOWS.values()],
    input:
        spectra = [os.path.join(wf, c["results"].replace("/spectrum_", "/spectrum_restframe_"))
                   for wf, c in SPECTRUM_WORKFLOWS.items()],
    output:
        results = "results/spectrum_restframe.json",
        plot = "plots_publication/spectrum_restframe.pdf",
    script:
        "scripts/spectrum_restframe.py"


# The Gram-Schmidt counterpart of `rule spectrum`: the three spectra next to each other on one
# axis, built from the levels the orthonormalized seeds resolved rather than from the model
# average over them. Figure only -- the numbers stay in each workflow's own spectrum_gs JSON.
rule spectrum_gs:
    params:
        mplstyle = os.path.abspath("assets/notes.mplstyle"),
        labels = ["free", "weak", "strong"],
    input:
        spectra = [
            "02_01_spectrum_free/" + _results(BARE_MASS, LBD_FREE, 20.0, 2000, "spectrum_gs"),
            "02_02_spectrum_weak/" + _results(BARE_MASS, LBD_WEAK, 20.0, 2000, "spectrum_gs"),
            "02_03_spectrum_strong/" + _results(BARE_MASS_STRONG, LBD_STRONG, 20.0, 2000,
                                                "spectrum_gs"),
        ],
    output:
        plot = "plots_publication/spectrum_gs.pdf",
        table = "data_publication/spectrum.tex",
    notebook:
        "scripts/spectrum_gs.py.ipynb"


rule spectrum:
    params:
        mplstyle = os.path.abspath("assets/notes.mplstyle"),
        labels = [c["label"] for c in SPECTRUM_WORKFLOWS.values()],
    input:
        spectra = [os.path.join(wf, c["results"]) for wf, c in SPECTRUM_WORKFLOWS.items()],
        gap = os.path.join(GAP_WORKFLOW, GAP_RESULTS),
    output:
        results = "results/spectrum.json",
        plot = "plots_publication/spectrum.pdf",
    script:
        "scripts/spectrum.py"
