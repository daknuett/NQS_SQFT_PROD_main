# Shared configuration for every workflow in this repository.
#
# A workflow's Snakefile sets its own values for the names listed under "required" below, then
# `include:`s this file followed by its rule set. Included files share one global namespace, so
# the rules see those names directly.
#
# Everything that is NOT a per-workflow choice lives here: the wildcard grammar, the path scheme,
# the sampler settings, and the helpers. If two workflows would otherwise differ in one of these,
# that is a bug to reconcile, not a value to override -- see WORKFLOW.md on why the reference
# workflows drifted apart.

import math
import os
import sys

sys.path.insert(0, os.path.abspath("../lib"))

# Renormalized parameters (lattice units, ainvsquared = 1) -- single source of truth. Re-exported
# here so a workflow Snakefile only has to include this file.
from renorm import (BARE_MASS, BARE_MASS_STRONG, AINVSQUARED, LBD_FREE, LBD_WEAK, LBD_STRONG,
                    SCALE)

MODULE_PATH = os.path.abspath("../lib")
MPLSTYLE = os.path.abspath("../assets/notes.mplstyle")


# ---------------------------------------------------------------------------------------------
# Wildcard grammar
# ---------------------------------------------------------------------------------------------
# One grammar for all workflows. `malpha`/`kmom` are part of it everywhere: a rest-frame state is
# simply the point malpha=0.0, kmom=0, which is what lets the site-parity and momentum legs share
# a single rule set instead of two near-identical copies.
#
# There is deliberately no `integrator` wildcard. Every workflow pins Euler1 and every ITE script
# hard-codes it, so the wildcard only ever added a constant path segment.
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


# ---------------------------------------------------------------------------------------------
# Path scheme
# ---------------------------------------------------------------------------------------------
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


# ---------------------------------------------------------------------------------------------
# Unified sampler settings
# ---------------------------------------------------------------------------------------------
# Baseline: 02_L_siteparity_symmetry_envelope, the newest of the reference workflows and the one
# the envelope ansatz was developed in. It is 02_01's lineage plus two measured fixes:
#
#   - excited_suppress svd_cut 1e-5 -> 1e-4 (02_K_siteparity_symmetry_tanhshrink);
#   - the warm-up handover retuned to boundary 10.0 / t_stop 0.425 / 400 steps. At the older
#     20.598 the warm-up's |H psi|^2 sampling puts most walkers far outside the region holding the
#     state's probability and the TDVP fit grows a halo there, which the ES stage then inherits
#     (02_I RESEARCH_LOG Sec. 70-71). The physical state has r_rms 2.2 (vacuum) / 3.0 (massive),
#     so r < 10 is still 3-4 sigma.
#
# Where two working values existed, the cheaper one is taken: sampling_trajs_decorr 4 (02 used
# 6-8) and save_every_t 0.25 for the main run (03 used 0.2).
WARMUP_SAMPLER = dict(
    svd_cut = 1e-5,
    regulator = 1e-4,
    save_every_t = 0.2,
    restart_importance_sampling_every_t = 0.424,
    sampling_rwr_sigma = .824,
    sampling_rwr_sweeps = 7,
    sampling_sigma_radial = .15,
    sampling_trajs_equilibrate = 40,
    # The ramp anchor is itself a renormalized quantity: the old-units mild-well mass 1.0 becomes
    # 1/18 = 0.0556 once a_Ib^2 = 18 is absorbed. A literal 1.0 here is an 18x too stiff well.
    ramp_start_bare_mass = 0.056,
)

# The tachyonic (strongly interacting) branch cannot use the warm-up sampler above: with m_b^2 < 0
# the target is a double well, and the narrow radial proposal that suits a single well barely
# moves the walkers between the two lobes. 01_C_physics_tune documents this branch diverging or
# crashing with NaN at most alphas until the warm-up was retuned onto the main-run sampler's
# broader proposals. Same script, different numbers -- hence a second rule rather than a fork.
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
    save_every_t = 0.25,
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

# How much smaller the analysis stage's sample spaces are than the ITE's. The ITE's {n_samples} is
# path-encoded and sizes the walker ensemble the TDVP linear system is fitted from; the analysis
# stage re-draws its own ensembles from a frozen checkpoint and has no such constraint, so the two
# numbers are independent and only the ITE's belongs in the path.
#
# This is the knob for the analysis stage's cost, NOT `n_trials`. Cost is linear in both, but they
# buy different things: n_trials is the number of independent replicas, and hence how well the
# error on <H> is DETERMINED, while the sample-space size sets how large that error is. Halving
# the replicas would degrade the error estimate itself; halving the size widens the error by
# sqrt(2) and leaves it just as well measured.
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

# The two rules that build a model from a checkpoint need to build the SAME model. Checkpoints are
# state_dicts, so an ansatz or activation mismatch loads silently and evaluates a different
# function -- these two values must reach every stage that constructs a model.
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
