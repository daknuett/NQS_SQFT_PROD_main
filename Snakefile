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


# The OrthoITE tower spectrum lives under orthoseq_tower/ and is fixed to the RETRAIN config; t_stop
# and steps are its own (20.0/1000), not the 20.0/2000 of the 01_0X main ITE.
ORTHO_RETRAIN = "10_1e-06_2_0.0"


def _ortho_results(bare_mass, lbd):
    return (f"data/{NDOF}_{bare_mass}_{AINVSQUARED}_{lbd}/{MODEL_LAYOUT}/orthoseq_tower"
            f"/{N_SAMPLES}_{BOUNDARY}/{ORTHO_RETRAIN}/results/spectrum_20.0_1000.json")


SPECTRUM_WORKFLOWS = {
    "01_01_spectrum_free": dict(label="free",
                                results=_results(BARE_MASS, LBD_FREE, 20.0, 2000, "spectrum")),
    "01_02_spectrum_weak": dict(label="weak",
                                results=_results(BARE_MASS, LBD_WEAK, 20.0, 2000, "spectrum")),
    "01_03_spectrum_strong": dict(label="strong",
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
        "plots_publication/spectrum_overview.pdf",
        "data_publication/spectrum_overview.tex",


rule spectrum_gs:
    params:
        mplstyle = os.path.abspath("assets/notes.mplstyle"),
        labels = ["free", "weak", "strong"],
    input:
        spectra = [
            "01_01_spectrum_free/" + _results(BARE_MASS, LBD_FREE, 20.0, 2000, "spectrum_gs"),
            "01_02_spectrum_weak/" + _results(BARE_MASS, LBD_WEAK, 20.0, 2000, "spectrum_gs"),
            "01_03_spectrum_strong/" + _results(BARE_MASS_STRONG, LBD_STRONG, 20.0, 2000,
                                                "spectrum_gs"),
        ],
    output:
        plot = "plots_publication/spectrum_gs.pdf",
        table = "data_publication/spectrum.tex",
    notebook:
        "scripts/spectrum_gs.py.ipynb"


rule spectrum_overview:
    # The Gram-Schmidt and OrthoITE spectra of all three theories on one figure, plus a table.
    params:
        mplstyle = os.path.abspath("assets/notes.mplstyle"),
        module_path = os.path.abspath("lib"),
        labels = ["free", "weak", "strong"],
    input:
        gs = [
            "01_01_spectrum_free/" + _results(BARE_MASS, LBD_FREE, 20.0, 2000, "spectrum_gs"),
            "01_02_spectrum_weak/" + _results(BARE_MASS, LBD_WEAK, 20.0, 2000, "spectrum_gs"),
            "01_03_spectrum_strong/" + _results(BARE_MASS_STRONG, LBD_STRONG, 20.0, 2000,
                                                "spectrum_gs"),
        ],
        ortho = [
            "02_01_orthoITE_free/" + _ortho_results(BARE_MASS, LBD_FREE),
            "02_02_orthoITE_weak/" + _ortho_results(BARE_MASS, LBD_WEAK),
            "02_03_orthoITE_strong/" + _ortho_results(BARE_MASS_STRONG, LBD_STRONG),
        ],
    output:
        plot = "plots_publication/spectrum_overview.pdf",
        table = "data_publication/spectrum_overview.tex",
    script:
        "scripts/spectrum_overview.py"
