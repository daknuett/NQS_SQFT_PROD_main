"""(b) DELIVERABLE: the gap by each extraction route, machine readable.

Deliberately separate from the publication figure that shows the same numbers. The figure is
presentation and will be reworked; this file is the result, and the root Snakefile reads it. A
rework of the plot must not be able to change or break the deliverable.

Three routes to one number:

  plateau        independent plateau fits of the vacuum and the alpha-selected at-rest leg,
                 subtracted (both produced by the spectrum workflow, read here)
  gap_fit        two-state fit of the vacuum leg's relaxation, which sees E_0 and E_1 together
  superposition  the same two-state fit on a prepared |vac> + |0> state, whose relaxation carries
                 the gap in its decay rate rather than in a level difference

Agreement between the three is the check that no single route is biased.

Model-averaged files are [n_states, 3] = [central value, statistical error, systematic error].
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import json

import numpy as np

data_e_vac = np.load(snakemake.input[0])
data_e_rest = np.load(snakemake.input[1])
data_e_gap = np.load(snakemake.input[2])
data_e_gap_sup = np.load(snakemake.input[3])

ndof = int(snakemake.params.ndof)
bare_mass = float(snakemake.params.bare_mass)
ainvsquared = float(snakemake.params.ainvsquared)
lbd = float(snakemake.params.lbd)


def two_state(d):
    """A gap-fit result: the fitted ground state, the fitted excited state, and their difference.

    The two come out of ONE fit, so the gap is not a difference of independently fitted numbers
    and its error is not the quadrature sum -- that is the whole point of this route.
    """
    out = {"E_vac": float(d[0, 0]), "E_vac_err_stat": float(d[0, 1]),
           "E_vac_err_sys": float(d[0, 2])}
    if d.shape[0] > 1:
        out.update(E_excited = float(d[1, 0]), E_excited_err_stat = float(d[1, 1]),
                   E_excited_err_sys = float(d[1, 2]), gap = float(d[1, 0] - d[0, 0]))
    return out


result = {
    "bare_mass": bare_mass,
    "ainvsquared": ainvsquared,
    "lbd": lbd,
    "ndof": ndof,
    "model_layout": snakemake.params.model_layout,
    "t_stop": float(snakemake.params.t_stop),
    "steps": int(snakemake.params.steps),
    "routes": {
        "plateau": {
            "E_vac": float(data_e_vac[0, 0]),
            "E_vac_err_stat": float(data_e_vac[0, 1]),
            "E_vac_err_sys": float(data_e_vac[0, 2]),
            "E_rest": float(data_e_rest[0, 0]),
            "E_rest_err_stat": float(data_e_rest[0, 1]),
            "E_rest_err_sys": float(data_e_rest[0, 2]),
            "gap": float(data_e_rest[0, 0] - data_e_vac[0, 0]),
        },
        "gap_fit": two_state(data_e_gap),
        "superposition": two_state(data_e_gap_sup),
    },
}

# Free-theory reference. Exact only at lbd = 0, and only where m_b^2 > 0.
if lbd == 0.0 and bare_mass > 0.0:
    omega_k = lambda k: np.sqrt(bare_mass + 4 * ainvsquared * np.sin(np.pi * k / ndof) ** 2)
    result["free_reference"] = {
        "E_vac": float(0.5 * sum(omega_k(k) for k in range(ndof))),
        "gap": float(omega_k(0)),
    }

with open(snakemake.output.results, "w") as fp:
    json.dump(result, fp, indent=2)
print(json.dumps(result, indent=2))
