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


SPECTRUM_WORKFLOWS = {
    "02_01_spectrum_free": dict(label="free",
                                results=_results(BARE_MASS, LBD_FREE, 20.0, 2000, "spectrum")),
    "02_02_spectrum_weak": dict(label="weak",
                                results=_results(BARE_MASS, LBD_WEAK, 20.0, 2000, "spectrum")),
    "02_03_spectrum_strong": dict(label="strong",
                                  results=_results(BARE_MASS_STRONG, LBD_STRONG, 20.0, 2000,
                                                   "spectrum")),
}


WORKFLOWS = list(SPECTRUM_WORKFLOWS)


wildcard_constraints:
    wf = "|".join(WORKFLOWS),


rule all:
    input:
        "plots_publication/spectrum_gs.pdf",
        "data_publication/spectrum.tex",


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
