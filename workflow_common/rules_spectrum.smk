NONTACHYONIC = r"\d+\.?\d*"
TACHYONIC = r"-\d+\.?\d*"

SCAN_POINT = (f"{NDOF}_{BARE_MASS_HERE}_{AINVSQUARED}_{LBD_HERE}/{MODEL_LAYOUT}"
              f"/{N_SAMPLES}_{BOUNDARY}")


# Targets
RESTFRAME_STATES = [(0.0, 0.0, 0), (ALPHA_REST, 0.0, 0)]
MOMENTUM_STATES = [(0.0, MALPHA_REST_BY_K[k], k) for k in KMODES]
SELECTED_STATES = RESTFRAME_STATES + MOMENTUM_STATES


def _selected(template, states=None, **extra):
    """`template` with this workflow's fixed values filled in, once per selected state."""
    return [template.format(ndof=NDOF, bare_mass=BARE_MASS_HERE, ainvsquared=AINVSQUARED,
                            lbd=LBD_HERE, model_layout=MODEL_LAYOUT, alpha=a, malpha=ma, kmom=k,
                            n_samples=N_SAMPLES, boundary=BOUNDARY, t_stop=T_STOP, steps=STEPS,
                            **extra)
            for (a, ma, k) in (SELECTED_STATES if states is None else states)]


# Seeds to leave out of one selected state, as {(alpha, malpha, kmom): [seed, ...]} in the
# workflow's Snakefile, with the three selectors as the STRINGS that appear in the path -- the
# lookup below stringifies, so a float key silently never matches. A seed lands here when its leg produced no energy estimate at all -- the
# extraction refused it, or its main ITE never finished -- so the per-seed targets cannot be built
# and the model average cannot be assembled while it is on the input list.
#
# This PRUNES THE MODEL AVERAGE and therefore biases it: the excluded seeds are exactly the ones
# that converged worst, so the spread over the survivors understates the seed dependence. Entries
# here are a way to get the rest of the pipeline moving, not a fix. Each one needs a reason.
def state_seeds(alpha, malpha, kmom):
    skip = globals().get("SKIP_SEEDS", {})
    key = (str(alpha), str(malpha), str(kmom))
    return [s for s in SEEDS if s not in skip.get(key, [])]


def _average_inputs(wc, subdir, prefix):
    """One per-seed analysis file per seed that this state actually has, in seed order."""
    point = POINT.format(**dict(wc.items()))
    return [f"data/{point}/analysis/{subdir}/{prefix}_{wc.t_stop}_{wc.steps}_{seed}.npy"
            for seed in state_seeds(wc.alpha, wc.malpha, wc.kmom)]


def _per_seed(template, states=None):
    """`_selected`, but once per (state, seed) with that state's skipped seeds left out."""
    return [p
            for (a, ma, k) in (SELECTED_STATES if states is None else states)
            for seed in state_seeds(a, ma, k)
            for p in _selected(template, [(a, ma, k)], seed=seed)]


# (b) the numbers, and (c) the publication example figures.
DELIVERABLE_TARGETS = [
    f"data/{SCAN_POINT}/results/spectrum_{T_STOP}_{STEPS}.json",
    f"plots/{SCAN_POINT}/analysis/spectrum_{T_STOP}_{STEPS}.pdf",
    "plots_publication/alpha_siteparity_scan.pdf",
    "plots_publication/momentum_scan.pdf",
]

# (b) the second route to the same spectrum: levels, degeneracies and the extra detected states
# from the orthonormalized seeds rather than from a model average over them.
GRAMSCHMIDT_TARGETS = [
    f"data/{SCAN_POINT}/results/spectrum_gs_{T_STOP}_{STEPS}.json",
    f"plots/{SCAN_POINT}/analysis/spectrum_gs_{T_STOP}_{STEPS}.pdf",
]

# (a) internal checks that a run went cleanly. Not deliverables.
DIAGNOSTIC_TARGETS = (
    # the two scans, which are also how the selectors above were chosen
    [f"plots/{SCAN_POINT}/energy_result/energy_alpha_dependency_{SCAN_T_STOP}_{SCAN_STEPS}_{SCAN_SEED}.pdf"]
    + [f"plots/{SCAN_POINT}/energy_result/energy_malpha_dependency_{k}_{SCAN_T_STOP}_{SCAN_STEPS}_{SCAN_SEED}.pdf"
       for k in KMODES]
    # per selected state, per seed: energy fit, manifold error, systematic error
    + _per_seed("plots/" + POINT + "/analysis/energy/e_{t_stop}_{steps}_{seed}.pdf")
    + _per_seed("plots/" + POINT + "/manifold_error_traj/mfe_{t_stop}_{steps}_{seed}.png")
    + _per_seed("plots/" + POINT + "/analysis/energy_systematic/e_{t_stop}_{steps}_{seed}.png")
    # model-averaged energy per selected state
    + _selected("plots/" + POINT + "/analysis/energy_modelaveraged/e_{t_stop}_{steps}.pdf")
)

# Everything that does not depend on a momentum selector: the vacuum, the particle at rest, and
# scan A. This is the part of the workflow that can be built while MALPHA_REST_BY_K is still a
# guess -- the momentum legs would otherwise burn a full ITE per seed at a selector that the
# tuning loop is going to move. It is a subset of `all`, not a different calculation.
#
# The (b) deliverable is deliberately absent: `spectrum` reports E(k=1) and E(k=2) alongside the
# mass, so it cannot be produced from the rest frame alone.
RESTFRAME_TARGETS = (
    [f"plots/{SCAN_POINT}/energy_result/energy_alpha_dependency_{SCAN_T_STOP}_{SCAN_STEPS}_{SCAN_SEED}.pdf",
     "plots_publication/alpha_siteparity_scan.pdf"]
    + _per_seed("plots/" + POINT + "/analysis/energy/e_{t_stop}_{steps}_{seed}.pdf",
                RESTFRAME_STATES)
    + _per_seed("plots/" + POINT + "/manifold_error_traj/mfe_{t_stop}_{steps}_{seed}.png",
                RESTFRAME_STATES)
    + _per_seed("plots/" + POINT + "/analysis/energy_systematic/e_{t_stop}_{steps}_{seed}.png",
                RESTFRAME_STATES)
    + _selected("plots/" + POINT + "/analysis/energy_modelaveraged/e_{t_stop}_{steps}.pdf",
                RESTFRAME_STATES)
    + [f"data/{SCAN_POINT}/results/spectrum_restframe_{T_STOP}_{STEPS}.json",
       f"plots/{SCAN_POINT}/analysis/spectrum_restframe_{T_STOP}_{STEPS}.pdf"]
)


# NOTE: `rule all` lives in each workflow's own Snakefile, not here. Snakemake 9 takes the default
# target from the file it was invoked on, and ignores both the first rule of an included file and
# a `default_target: True` inside one -- so a `rule all` defined here would silently never run.
rule deliverables:
    input:
        DELIVERABLE_TARGETS,


rule diagnostics:
    input:
        DIAGNOSTIC_TARGETS,


rule restframe:
    input:
        RESTFRAME_TARGETS,



# ==============================================================================================
# Stage 1 -- warm-up ITE
# ==============================================================================================
# Samples p_H = |H psi|^2 without reweighting and ramps the DYNAMICAL couplings from a trivial
# theory to the target one (bare_mass from ramp_start_bare_mass, lbd and the interaction from 0)
# so the target is approached gently rather than cold-started.
#
# The two SYMMETRY SELECTORS are the exception, and neither of them is ramped up. Site parity runs
# DOWNWARD, from 8x its target value to the target: it is bounded, so it needs no gentle approach,
# and this is the only stage whose sampler can still escape the one-sided trap, so the even->odd
# crossing has to be driven to completion here. The momentum projector is held at FULL strength from
# step 0, adopted from the reference momentum workflows for the same reason (a selector that is
# still weak early on does not select). See the comments on alphai and malphai in
# scripts/01_initial/01_initial_ITE.py for the measurements and for the momentum-specific argument.
#
# The warm-up runs in its own sampler box (WARMUP_BOUNDARY), decoupled from the main run's
# {boundary}: it samples |H psi|^2, whose tails reach further than the Born tails the main run
# sees, and a box sized for the latter truncates it.
rule initial_ITE:
    wildcard_constraints:
        bare_mass = NONTACHYONIC,
    resources:
        runtime = 460,
    params:
        module_path = MODULE_PATH,
        **ansatz_params(),
        **WARMUP_SAMPLER,
    output:
        f"data/{WARMUP}/models/model_{STAMP}.pt",
        f"data/{WARMUP}/energy/energy_{STAMP}.npy",
        f"data/{WARMUP}/manifold_error/mfe_{STAMP}.npy",
        f"data/{WARMUP}/extra/acceptance_rate_{STAMP}.npy",
        f"data/{WARMUP}/extra/sample_spaces_{STAMP}.npy",
    script:
        "scripts/01_initial/01_initial_ITE.py"


# Same script, same stage, retuned sampler -- the tachyonic (strongly interacting) branch only.
rule initial_ITE_tachyonic:
    wildcard_constraints:
        bare_mass = TACHYONIC,
    resources:
        runtime = 460,
    params:
        module_path = MODULE_PATH,
        **ansatz_params(),
        **WARMUP_SAMPLER_TACHYONIC,
    output:
        f"data/{WARMUP}/models/model_{STAMP}.pt",
        f"data/{WARMUP}/energy/energy_{STAMP}.npy",
        f"data/{WARMUP}/manifold_error/mfe_{STAMP}.npy",
        f"data/{WARMUP}/extra/acceptance_rate_{STAMP}.npy",
        f"data/{WARMUP}/extra/sample_spaces_{STAMP}.npy",
    script:
        "scripts/01_initial/01_initial_ITE.py"


# ==============================================================================================
# Stage 2 -- excited suppression
# ==============================================================================================
# Short Born-sampled leg that takes the warm-up state onto the target Hamiltonian. This is the
# handover that the envelope ansatz exists to make seed-independent.
rule imaginary_time_evolution_APNL_initial:
    resources:
        runtime = 460,
    params:
        module_path = MODULE_PATH,
        **ansatz_params(),
        **ES_SAMPLER,
    input:
        f"data/{WARMUP.replace('{n_samples}_{boundary}', str(N_SAMPLES) + '_' + str(WARMUP_BOUNDARY))}"
        f"/models/model_{WARMUP_T_STOP}_{WARMUP_STEPS}_{{seed}}.pt",
    output:
        f"data/{POINT}/excited_suppress/models/model_{STAMP}.pt",
        f"data/{POINT}/excited_suppress/energy/energy_{STAMP}.npy",
        f"data/{POINT}/excited_suppress/manifold_error/mfe_{STAMP}.npy",
        f"data/{POINT}/excited_suppress/extra/esubtract_{STAMP}.npy",
    script:
        "scripts/02_ITE/01_ite_APNL.py"


# ==============================================================================================
# Stage 3 -- main ITE
# ==============================================================================================
# Samples the Born distribution p = |psi|^2 and steps with the reweighted RHS.
rule imaginary_time_evolution_APNL:
    resources:
        runtime = 460,
    params:
        module_path = MODULE_PATH,
        **ansatz_params(),
        **ITE_SAMPLER,
    input:
        f"data/{POINT}/excited_suppress/models/model_{ES_T_STOP}_{ES_STEPS}_{{seed}}.pt",
    output:
        f"data/{POINT}/models/model_{STAMP}.pt",
        f"data/{POINT}/energy/energy_{STAMP}.npy",
        f"data/{POINT}/manifold_error/mfe_{STAMP}.npy",
        f"data/{POINT}/extra/esubtract_{STAMP}.npy",
    script:
        "scripts/02_ITE/01_ite_APNL.py"


# ==============================================================================================
# Per-seed analysis
# ==============================================================================================
rule analysis_generate_samples:
    threads: 1
    params:
        module_path = MODULE_PATH,
        mplstyle = MPLSTYLE,
        n_sample = analysis_n_sample,
        **ansatz_params(),
        **ANALYSIS_SAMPLER,
    input:
        f"data/{POINT}/models/model_{STAMP}.pt",
    output:
        f"data/{POINT}/analysis/sample_spaces_{STAMP}.pt",
        f"plots/{POINT}/analysis/sample_spaces_{STAMP}.pdf",
    notebook:
        "scripts/analysis/01_generate_samples.ipynb"


rule analysis_energy:
    params:
        module_path = MODULE_PATH,
        mplstyle = MPLSTYLE,
        **ansatz_params(),
    input:
        f"data/{POINT}/models/model_{STAMP}.pt",
        f"data/{POINT}/analysis/sample_spaces_{STAMP}.pt",
        f"data/{POINT}/energy/energy_{STAMP}.npy",
    output:
        f"plots/{POINT}/analysis/energy/e_{STAMP}.pdf",
        f"data/{POINT}/analysis/energy_estimates/e_{STAMP}.npy",
        f"data/{POINT}/analysis/energy_bootstraps/e_{STAMP}.npy",
        # [tau_start, tau_stop] of the plateau fit window, in ITE time. The notebook reads its
        # outputs positionally, so this stays last.
        f"data/{POINT}/analysis/fit_range/e_{STAMP}.npy",
    notebook:
        "scripts/analysis/02_energy_extraction.ipynb"


# Trajectory error from the manifold error: combines the relative MFE with a local polynomial fit
# of dE/dtau and stores it next to the residual expectation value, from which the per-seed
# systematic error is estimated.
rule estimate_MFE_traj_error:
    params:
        mplstyle = MPLSTYLE,
    input:
        f"data/{POINT}/energy/energy_{STAMP}.npy",
        f"data/{POINT}/manifold_error/mfe_{STAMP}.npy",
    output:
        f"data/{POINT}/manifold_error_traj/mfe_{STAMP}.npy",
        f"plots/{POINT}/manifold_error_traj/mfe_{STAMP}.png",
    notebook:
        "scripts/02_ITE/03_MFE.py.ipynb"


rule analysis_energy_systematicerror:
    params:
        alpha = lambda wc: wc.alpha,
        malpha = lambda wc: wc.malpha,
        kmom = lambda wc: wc.kmom,
        module_path = MODULE_PATH,
        mplstyle = MPLSTYLE,
        **ansatz_params(),
    input:
        f"data/{POINT}/analysis/energy_estimates/e_{STAMP}.npy",
        f"data/{POINT}/manifold_error_traj/mfe_{STAMP}.npy",
        # [tau_start, tau_stop] of the plateau fit window, from analysis_energy. Appended last so
        # the notebook's existing positional reads of input[0] and input[1] are unaffected.
        f"data/{POINT}/analysis/fit_range/e_{STAMP}.npy",
        # The state and the sample spaces the energy was extracted on: the systematic is
        # <H^2> - <H>^2 with the *physical* H, evaluated on these.
        f"data/{POINT}/models/model_{STAMP}.pt",
        f"data/{POINT}/analysis/sample_spaces_{STAMP}.pt",
    output:
        f"plots/{POINT}/analysis/energy_systematic/e_{STAMP}.png",
        f"data/{POINT}/analysis/energy_estimates/esystematic_{STAMP}.npy",
    notebook:
        "scripts/analysis/03_energy_systematic.py.ipynb"


# ==============================================================================================
# Scans -- how the two selectors are tuned
# ==============================================================================================
def _scan_points(wc, template, alphas, malphas, kmom):
    return [template.format(ndof=wc.ndof, bare_mass=wc.bare_mass, ainvsquared=wc.ainvsquared,
                            lbd=wc.lbd, model_layout=wc.model_layout, alpha=a, malpha=ma,
                            kmom=kmom, n_samples=wc.n_samples, boundary=wc.boundary,
                            t_stop=wc.t_stop, steps=wc.steps, seed=wc.seed)
            for a in alphas for ma in malphas]


_MODEL_AT_POINT = "data/" + POINT + "/models/model_" + STAMP + ".pt"
_SAMPLES_AT_POINT = "data/" + POINT + "/analysis/sample_spaces_" + STAMP + ".pt"


# Scan A: <H_0> against the site-parity coefficient. The vacuum rises with alpha while the
# one-particle state at rest does not, so the curve steps up and then plateaus; ALPHA_REST is
# picked on that plateau.
rule alpha_dependency:
    params:
        module_path = MODULE_PATH,
        mplstyle = MPLSTYLE,
        **ansatz_params(),
    input:
        models = lambda wc: _scan_points(wc, _MODEL_AT_POINT, ALPHA_GRID, [0.0], 0),
        samples = lambda wc: _scan_points(wc, _SAMPLES_AT_POINT, ALPHA_GRID, [0.0], 0),
    output:
        f"plots/{SCAN}/energy_result/energy_alpha_dependency_{STAMP}.pdf",
        f"data/{SCAN}/energy_alpha_dependency/energy_{STAMP}.npy",
    notebook:
        "scripts/analysis/02_energy_alpha_dependency.ipynb"


# Scan B: <H_0> against the momentum coefficient, one grid per mode k. Read the level crossing off
# this curve; MALPHA_REST_BY_K is set to 3x it. See the tuning loop in each workflow's Snakefile.
rule malpha_dependency:
    params:
        module_path = MODULE_PATH,
        mplstyle = MPLSTYLE,
        **ansatz_params(),
    input:
        models = lambda wc: _scan_points(wc, _MODEL_AT_POINT, [0.0],
                                         MALPHA_GRID_BY_K[int(wc.kmom)], wc.kmom),
        samples = lambda wc: _scan_points(wc, _SAMPLES_AT_POINT, [0.0],
                                          MALPHA_GRID_BY_K[int(wc.kmom)], wc.kmom),
    output:
        f"plots/{SCAN}/energy_result/energy_malpha_dependency_{{kmom}}_{STAMP}.pdf",
        f"data/{SCAN}/energy_malpha_dependency/energy_{{kmom}}_{STAMP}.npy",
    notebook:
        "scripts/analysis/02_energy_malpha_dependency.ipynb"


# ==============================================================================================
# Aggregation
# ==============================================================================================
# Weighted average over seeds; statistical error bootstrapped through the averaging, systematic
# error from a correlated pseudo-bootstrap of the per-seed manifold-error systematics.
rule model_average_energy:
    params:
        alpha = lambda wc: wc.alpha,
        malpha = lambda wc: wc.malpha,
        kmom = lambda wc: wc.kmom,
        module_path = MODULE_PATH,
        mplstyle = MPLSTYLE,
    input:
        # The seed list is per state (see state_seeds), so it has to be resolved from the wildcards
        # rather than expanded once. 03_energy_modelaveraging reads n_seeds = len(input) // 2, so a
        # shortened list needs no change there -- but the two halves must stay the same length and
        # in the same seed order.
        lambda wc: _average_inputs(wc, "energy_estimates", "esystematic"),
        lambda wc: _average_inputs(wc, "energy_bootstraps", "e"),
    output:
        f"plots/{POINT}/analysis/energy_modelaveraged/e_{{t_stop}}_{{steps}}.pdf",
        f"data/{POINT}/analysis/energy_estimates_modelaveraged/e_{{t_stop}}_{{steps}}.npy",
        f"data/{POINT}/analysis/energy_estimates_modelaveraged_bootstraps/e_{{t_stop}}_{{steps}}.npy",
    notebook:
        "scripts/analysis/03_energy_modelaveraging.py.ipynb"


# As model_average_energy, but with every seed's MODEL and analysis SAMPLE SPACE on the input list
# as well, so the aggregation can ask what state each seed actually converged to before averaging
# anything. A plain average over seeds is only meaningful once they are known to be the same state:
# seeds that converged to a different eigenstate, or to a parity-contaminated one-sided state,
# must not be averaged in with the rest.
#
# The two extra input groups are what that costs. Overlaps need the wavefunctions themselves --
# |<i|j>|^2/(<i|i><j|j>) is estimated two-sidedly as E_{x~|psi_i|^2}[psi_j/psi_i] *
# E_{x~|psi_j|^2}[psi_i/psi_j], so each pair needs both models and both sample spaces. Reading:
# 1 = same eigenstate, 0 = orthogonal (a genuinely different level), strictly between = one-sided.
# The cheap parity pre-check needs no extra input at all: alpha*<1+Pi> is already
# energies[:,0,1] - energies[:,0,0] in the per-seed ITE energy file.
#
# Inputs are NAMED here, unlike model_average_energy's positional ones: four parallel per-seed
# lists indexed the same way is exactly the case where positional access stops being readable.
# The flattened `snakemake.input[i]` ordering is unchanged by naming, so anything written against
# the positional form still works.
#
# All four lists run over the SAME seeds, in the same order -- CLUSTERING_SEEDS. They are index-
# aligned, so element k of every list belongs to seed CLUSTERING_SEEDS[k]:
#
#     zip(snakemake.params.seeds, snakemake.input.estimates, snakemake.input.bootstraps,
#                                 snakemake.input.models,    snakemake.input.samples)
#
# A workflow sets CLUSTERING_SKIP_SEEDS before its `include:` to drop seeds whose energy
# extraction refused (there is no estimate file to depend on, so the rule cannot build otherwise);
# it defaults to dropping nothing. Dropping is all-or-nothing per seed by design: a seed excluded
# here is invisible to the clustering as well, which does mean the wrong-state seeds that motivate
# the check are also the ones most likely to be excluded. Fixing that needs the energy inputs to
# become optional, not the seed lists to diverge.
#
# `**ansatz_params()` supplies `activation` and `envelope` -- the same pair every other rule that
# constructs a model splats in. Checkpoints are state_dicts, so a model built with the wrong
# activation loads without error and evaluates a different function.
CLUSTERING_SKIP_SEEDS = globals().get("CLUSTERING_SKIP_SEEDS", [])
CLUSTERING_SEEDS = [s for s in SEEDS if s not in CLUSTERING_SKIP_SEEDS]
rule model_clustering:
    params:
        alpha = lambda wc: wc.alpha,
        malpha = lambda wc: wc.malpha,
        kmom = lambda wc: wc.kmom,
        module_path = MODULE_PATH,
        mplstyle = MPLSTYLE,
        seeds = CLUSTERING_SEEDS,
        **ansatz_params(),
    input:
        estimates = expand("data/" + POINT.replace("{", "{{").replace("}", "}}")
               + "/analysis/energy_estimates/esystematic_{{t_stop}}_{{steps}}_{seed}.npy",
               seed=CLUSTERING_SEEDS),
        bootstraps = expand("data/" + POINT.replace("{", "{{").replace("}", "}}")
               + "/analysis/energy_bootstraps/e_{{t_stop}}_{{steps}}_{seed}.npy",
               seed=CLUSTERING_SEEDS),
        models = expand("data/" + POINT.replace("{", "{{").replace("}", "}}")
               + "/models/model_{{t_stop}}_{{steps}}_{seed}.pt",
               seed=CLUSTERING_SEEDS),
        samples = expand("data/" + POINT.replace("{", "{{").replace("}", "}}")
               + "/analysis/sample_spaces_{{t_stop}}_{{steps}}_{seed}.pt",
               seed=CLUSTERING_SEEDS),
    output:
        f"plots/{POINT}/analysis/energy_clustered/e_{{t_stop}}_{{steps}}.pdf",
        f"data/{POINT}/analysis/energy_estimates_clustered/e_{{t_stop}}_{{steps}}.npy",
        f"data/{POINT}/analysis/energy_estimates_clustered_bootstraps/e_{{t_stop}}_{{steps}}.npy",
    notebook:
        "scripts/analysis/03_energy_clustering.py.ipynb"


CLUSTERING_EXHAUSTION_THRESHOLD = globals().get("CLUSTERING_EXHAUSTION_THRESHOLD", 0.95)
rule model_clustering_gramschmidt:
    params:
        module_path = MODULE_PATH,
        mplstyle = MPLSTYLE,
        seeds = CLUSTERING_SEEDS,
        exhaustion_threshold = CLUSTERING_EXHAUSTION_THRESHOLD,
        **ansatz_params(),
    input:
        models = expand("data/" + POINT.replace("{", "{{").replace("}", "}}")
               + "/models/model_{{t_stop}}_{{steps}}_{seed}.pt",
               seed=CLUSTERING_SEEDS),
        samples = expand("data/" + POINT.replace("{", "{{").replace("}", "}}")
               + "/analysis/sample_spaces_{{t_stop}}_{{steps}}_{seed}.pt",
               seed=CLUSTERING_SEEDS),
    output:
        f"plots/{POINT}/analysis/energy_levels_gs/e_{{t_stop}}_{{steps}}.pdf",
        # (n_levels, 4): energy, statistical error, systematic, degeneracy
        f"data/{POINT}/analysis/energy_levels_gs/e_{{t_stop}}_{{steps}}.npy",
        # (n_levels, 2, n_bootstrap): statistical bootstrap, systematic pseudo-bootstrap
        f"data/{POINT}/analysis/energy_levels_gs_bootstraps/e_{{t_stop}}_{{steps}}.npy",
        # (n_seeds, n_levels): overlap of each seed with each level
        f"data/{POINT}/analysis/energy_levels_gs_overlaps/e_{{t_stop}}_{{steps}}.npy",
    notebook:
        "scripts/analysis/03_energy_clustering_gramschmidt.py.ipynb"


def _state(alpha, malpha, kmom, kind):
    """Model-averaged energy (or its bootstraps) for one selected state, as a rule-input pattern."""
    sub = {"e": "energy_estimates_modelaveraged",
           "bs": "energy_estimates_modelaveraged_bootstraps"}[kind]
    point = (PARAMS + f"/{alpha}_{malpha}_{kmom}_" + "{n_samples}_{boundary}")
    return "data/" + point + f"/analysis/{sub}/e_" + "{t_stop}_{steps}.npy"


rule spectrum:
    params:
        module_path = MODULE_PATH,
        mplstyle = MPLSTYLE,
        kmodes = KMODES,
    input:
        e_vacuum = _state(0.0, 0.0, 0, "e"),
        e_rest = _state(ALPHA_REST, 0.0, 0, "e"),
        e_momentum = [_state(0.0, MALPHA_REST_BY_K[k], k, "e") for k in KMODES],
        bs_vacuum = _state(0.0, 0.0, 0, "bs"),
        bs_rest = _state(ALPHA_REST, 0.0, 0, "bs"),
        bs_momentum = [_state(0.0, MALPHA_REST_BY_K[k], k, "bs") for k in KMODES],
    output:
        plot = f"plots/{SCAN}/analysis/spectrum_{{t_stop}}_{{steps}}.pdf",
        results = f"data/{SCAN}/results/spectrum_{{t_stop}}_{{steps}}.json",
        gap = f"data/{SCAN}/analysis/spectrum_{{t_stop}}_{{steps}}.npy",
        gap_bootstraps = f"data/{SCAN}/analysis/spectrum_bootstraps_{{t_stop}}_{{steps}}.npy",
    notebook:
        "scripts/analysis/04_spectrum.py.ipynb"


rule spectrum_restframe:
    params:
        module_path = MODULE_PATH,
        mplstyle = MPLSTYLE,
        kmodes = [],
    input:
        e_vacuum = _state(0.0, 0.0, 0, "e"),
        e_rest = _state(ALPHA_REST, 0.0, 0, "e"),
        e_momentum = [],
        bs_vacuum = _state(0.0, 0.0, 0, "bs"),
        bs_rest = _state(ALPHA_REST, 0.0, 0, "bs"),
        bs_momentum = [],
    output:
        plot = f"plots/{SCAN}/analysis/spectrum_restframe_{{t_stop}}_{{steps}}.pdf",
        results = f"data/{SCAN}/results/spectrum_restframe_{{t_stop}}_{{steps}}.json",
        gap = f"data/{SCAN}/analysis/spectrum_restframe_{{t_stop}}_{{steps}}.npy",
        gap_bootstraps = f"data/{SCAN}/analysis/spectrum_restframe_bootstraps_{{t_stop}}_{{steps}}.npy",
    notebook:
        "scripts/analysis/04_spectrum.py.ipynb"


def _state_gs(alpha, malpha, kmom, kind):
    sub = {"e": "energy_levels_gs",
           "bs": "energy_levels_gs_bootstraps"}[kind]
    point = (PARAMS + f"/{alpha}_{malpha}_{kmom}_" + "{n_samples}_{boundary}")
    return "data/" + point + f"/analysis/{sub}/e_" + "{t_stop}_{steps}.npy"


rule spectrum_gs:
    params:
        module_path = MODULE_PATH,
        mplstyle = MPLSTYLE,
        kmodes = KMODES,
    input:
        e_vacuum = _state_gs(0.0, 0.0, 0, "e"),
        e_rest = _state_gs(ALPHA_REST, 0.0, 0, "e"),
        e_momentum = [_state_gs(0.0, MALPHA_REST_BY_K[k], k, "e") for k in KMODES],
        bs_vacuum = _state_gs(0.0, 0.0, 0, "bs"),
        bs_rest = _state_gs(ALPHA_REST, 0.0, 0, "bs"),
        bs_momentum = [_state_gs(0.0, MALPHA_REST_BY_K[k], k, "bs") for k in KMODES],
    output:
        plot = f"plots/{SCAN}/analysis/spectrum_gs_{{t_stop}}_{{steps}}.pdf",
        results = f"data/{SCAN}/results/spectrum_gs_{{t_stop}}_{{steps}}.json",
        gap = f"data/{SCAN}/analysis/spectrum_gs_{{t_stop}}_{{steps}}.npy",
        gap_bootstraps = f"data/{SCAN}/analysis/spectrum_gs_bootstraps_{{t_stop}}_{{steps}}.npy",
    notebook:
        "scripts/analysis/04_spectrum_gs.py.ipynb"


rule alpha_scan_publication:
    params:
        module_path = MODULE_PATH,
        mplstyle = MPLSTYLE,
    input:
        f"data/{SCAN_POINT}/energy_alpha_dependency/energy_{SCAN_T_STOP}_{SCAN_STEPS}_{SCAN_SEED}.npy",
    output:
        "plots_publication/alpha_siteparity_scan.pdf",
    notebook:
        "scripts/publication/01_alpha_siteparity_scan.py.ipynb"


rule momentum_scan_publication:
    params:
        module_path = MODULE_PATH,
        mplstyle = MPLSTYLE,
    input:
        [f"data/{SCAN_POINT}/energy_malpha_dependency/energy_{k}_{SCAN_T_STOP}_{SCAN_STEPS}_{SCAN_SEED}.npy"
         for k in KMODES],
    output:
        "plots_publication/momentum_scan.pdf",
    notebook:
        "scripts/publication/03_momentum_scan.py.ipynb"


rule plot_initial_energy:
    params:
        mplstyle = MPLSTYLE,
    input:
        f"data/{WARMUP}/energy/energy_{STAMP}.npy",
    output:
        f"plots/{WARMUP}/energy/energy_{STAMP}.pdf",
    notebook:
        "scripts/01_initial/02_plot_energy.py.ipynb"


rule plot_ite_energy:
    params:
        mplstyle = MPLSTYLE,
    input:
        f"data/{POINT}/energy/energy_{STAMP}.npy",
    output:
        f"plots/{POINT}/energy/energy_{STAMP}.pdf",
    notebook:
        "scripts/01_initial/02_plot_energy.py.ipynb"
