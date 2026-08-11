# Shared configuration for every workflow in this repository.
#

import math
import os
import sys

sys.path.insert(0, os.path.abspath("../lib"))

# Renormalized parameters (lattice units, ainvsquared = 1)
from renorm import (BARE_MASS, BARE_MASS_STRONG, AINVSQUARED, LBD_FREE, LBD_WEAK, LBD_STRONG,
                    SCALE)

MODULE_PATH = os.path.abspath("../lib")
MPLSTYLE = os.path.abspath("../assets/notes.mplstyle")


wildcard_constraints:
    model_layout = r"C\d+(R|P)\d+E?",
    n_samples = r"\d+",
    steps = r"\d+",
    ndof = r"\d+",
    ainvsquared = r"\d+\.?\d*",
    t_stop = r"\d+\.?\d*",
    alpha = r"\d+\.?\d*",
    # negative: the momentum projector selects its target sector with a NEGATIVE coefficient
    malpha = r"-?\d+\.?\d*",
    kmom = r"\d+",
    # negative: the strongly interacting branch is tachyonic (m_b^2 < 0)
    bare_mass = r"-?\d+\.?\d*",
    lbd = r"\d+\.?\d*",
    boundary = r"\d+\.?\d*",
    seed = r"\d+",


# Path scheme
#   data|plots/<PARAMS>/<MODEL>/<POINT>/<stage>/<file>_<t_stop>_<steps>_<seed>.<ext>
#
# POINT names the state: which symmetry knobs select it and in which sampler box it was produced.
# SCAN drops the point, since a scan ranges over points.
PARAMS = "{ndof}_{bare_mass}_{ainvsquared}_{lbd}/{model_layout}"
POINT = PARAMS + "/{alpha}_{malpha}_{kmom}_{n_samples}_{boundary}"
WARMUP = PARAMS + "/initial/{alpha}_{malpha}_{kmom}_{n_samples}_{boundary}"
SCAN = PARAMS + "/{n_samples}_{boundary}"
SUPERPOSITION = PARAMS + "/superposition/{n_samples}_{boundary}"
STAMP = "{t_stop}_{steps}_{seed}"


WARMUP_SAMPLER = dict(
    svd_cut = 1e-5,
    regulator = 1e-4,
    save_every_t = 0.2,
    restart_importance_sampling_every_t = 0.424,
    sampling_rwr_sigma = .824,
    sampling_rwr_sweeps = 7,
    sampling_sigma_radial = .15,
    sampling_trajs_equilibrate = 40,
    ramp_start_bare_mass = 0.056,
)

WARMUP_SAMPLER_TACHYONIC = dict(
    WARMUP_SAMPLER,
    restart_importance_sampling_every_t = 0.1,
    sampling_rwr_sigma = .27,
    sampling_rwr_sweeps = 18,
    sampling_sigma_radial = 1.6,
    sampling_trajs_equilibrate = 60,
)

ES_SAMPLER = dict(
    svd_cut = 1e-4,
    regulator = 1e-5,
    save_every_t = 0.2,
    esubtract_dampening = 0.01,
    restart_importance_sampling_every_t = 0.1,
    sampling_hmc_delta = 1.0e-1,
    sampling_hmc_steps = 6,
    sampling_rwr_sigma = .54,
    sampling_rwr_sweeps = 18,
    sampling_sigma_radial = 1.6,
    sampling_trajs_equilibrate = 60,
    sampling_trajs_decorr = 4,
)

ITE_SAMPLER = dict(
    svd_cut = 1e-5,
    regulator = 1e-4,
    save_every_t = 0.5,
    esubtract_dampening = 0.01,
    restart_importance_sampling_every_t = 0.1,
    sampling_hmc_delta = 1.4e-1,
    sampling_hmc_steps = 6,
    sampling_rwr_sigma = .54,
    sampling_rwr_sweeps = 18,
    sampling_sigma_radial = 1.6,
    sampling_trajs_equilibrate = 60,
    sampling_trajs_decorr = 4,
)

# How much smaller the analysis stage's sample spaces are than the ITE's. 
ANALYSIS_SAMPLE_SPACE_DIVISOR = 2


def analysis_n_sample(wildcards):
    """Walkers per analysis sample space -- the ITE's {n_samples}, divided down."""
    return int(wildcards.n_samples) // ANALYSIS_SAMPLE_SPACE_DIVISOR


ANALYSIS_SAMPLER = dict(
    n_trials = 40,
    sampling_hmc_delta = 1.2e-1,
    sampling_hmc_steps = 6,
    sampling_rwr_sigma = .54,
    sampling_rwr_sweeps = 18,
    sampling_sigma_radial = 1.6,
    sampling_trajs_equilibrate = 40,
    sampling_trajs_decorr = 8,
)

def ansatz_params():
    return dict(activation = ACTIVATION, envelope = ENVELOPE_INIT)


# ---------------------------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------------------------
def rescale(xs):
    """Old-unit couplings -> lattice units. See lib/renorm.py: energies and the energy-scale
    symmetry knobs (`alpha`, `malpha`) all carry one factor of SCALE = 1/sqrt(ainvsquared_old)."""
    return [round(x * SCALE, 7) for x in xs]


def omega_free(k, ndof, bare_mass, ainvsquared=1.0):
    """Free lattice dispersion omega_k = sqrt(m_b^2 + 4 a_Ib^2 sin^2(pi k / N)).

    Only a sanity reference for where a momentum level crossing should sit in the FREE theory. The
    interacting branches shift it, and for the tachyonic branch omega_0 is imaginary outright, so
    the grids are tuned from the measured scan rather than from this -- see the malpha comment in
    each workflow's Snakefile.
    """
    return math.sqrt(bare_mass + 4 * ainvsquared * math.sin(math.pi * k / ndof) ** 2)
