WILDCARD_CONSTRAINT_BARE_MASS = r"\d+\.?\d*"
WILDCARD_CONSTRAINT_BAREMASS_STRONG = r"-\d+\.?\d*"

# This works as such:
# The parameters (mostly physics parameters) are set in the individual Snakefile of the workflow,
# then this is included and the point can be formatted automatically.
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


def _average_inputs(wc, subdir, prefix):
    """One per-seed analysis file per seed, in seed order."""
    point = POINT.format(**dict(wc.items()))
    return [f"data/{point}/analysis/{subdir}/{prefix}_{wc.t_stop}_{wc.steps}_{seed}.npy"
            for seed in SEEDS]


def _per_seed(template, states=None):
    """`_selected`, but once per (state, seed)."""
    return [p
            for (a, ma, k) in (SELECTED_STATES if states is None else states)
            for seed in SEEDS
            for p in _selected(template, [(a, ma, k)], seed=seed)]


MAIN_TARGETS = [
    f"data/{SCAN_POINT}/results/spectrum_{T_STOP}_{STEPS}.json",
    f"plots/{SCAN_POINT}/analysis/spectrum_{T_STOP}_{STEPS}.pdf",
    "plots_publication/alpha_siteparity_scan.pdf",
    "plots_publication/momentum_scan.pdf",
]

GRAMSCHMIDT_TARGETS = [
    f"data/{SCAN_POINT}/results/spectrum_gs_{T_STOP}_{STEPS}.json",
    f"plots/{SCAN_POINT}/analysis/spectrum_gs_{T_STOP}_{STEPS}.pdf",
]

# internal checks
DIAGNOSTIC_TARGETS = (
    [f"plots/{SCAN_POINT}/energy_result/energy_alpha_dependency_{SCAN_T_STOP}_{SCAN_STEPS}_{SCAN_SEED}.pdf"]
    + [f"plots/{SCAN_POINT}/energy_result/energy_malpha_dependency_{k}_{SCAN_T_STOP}_{SCAN_STEPS}_{SCAN_SEED}.pdf"
       for k in KMODES]
    + _per_seed("plots/" + POINT + "/analysis/energy/e_{t_stop}_{steps}_{seed}.pdf")
    + _per_seed("plots/" + POINT + "/manifold_error_traj/mfe_{t_stop}_{steps}_{seed}.png")
    + _per_seed("plots/" + POINT + "/analysis/energy_systematic/e_{t_stop}_{steps}_{seed}.png")
    + _selected("plots/" + POINT + "/analysis/energy_modelaveraged/e_{t_stop}_{steps}.pdf")
)

rule initial_ITE:
    wildcard_constraints:
        bare_mass = WILDCARD_CONSTRAINT_BARE_MASS,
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


# Same script, same stage, retuned sampler -- the strong (strongly interacting) branch only.
rule initial_ITE_strong:
    wildcard_constraints:
        bare_mass = WILDCARD_CONSTRAINT_BAREMASS_STRONG,
    resources:
        runtime = 460,
    params:
        module_path = MODULE_PATH,
        **ansatz_params(),
        **WARMUP_SAMPLER_STRONG,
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
        lambda wc: _average_inputs(wc, "energy_estimates", "esystematic"),
        lambda wc: _average_inputs(wc, "energy_bootstraps", "e"),
    output:
        f"plots/{POINT}/analysis/energy_modelaveraged/e_{{t_stop}}_{{steps}}.pdf",
        f"data/{POINT}/analysis/energy_estimates_modelaveraged/e_{{t_stop}}_{{steps}}.npy",
        f"data/{POINT}/analysis/energy_estimates_modelaveraged_bootstraps/e_{{t_stop}}_{{steps}}.npy",
    notebook:
        "scripts/analysis/03_energy_modelaveraging.py.ipynb"


rule model_clustering:
    params:
        alpha = lambda wc: wc.alpha,
        malpha = lambda wc: wc.malpha,
        kmom = lambda wc: wc.kmom,
        module_path = MODULE_PATH,
        mplstyle = MPLSTYLE,
        seeds = SEEDS,
        **ansatz_params(),
    input:
        estimates = expand("data/" + POINT.replace("{", "{{").replace("}", "}}")
               + "/analysis/energy_estimates/esystematic_{{t_stop}}_{{steps}}_{seed}.npy",
               seed=SEEDS),
        bootstraps = expand("data/" + POINT.replace("{", "{{").replace("}", "}}")
               + "/analysis/energy_bootstraps/e_{{t_stop}}_{{steps}}_{seed}.npy",
               seed=SEEDS),
        models = expand("data/" + POINT.replace("{", "{{").replace("}", "}}")
               + "/models/model_{{t_stop}}_{{steps}}_{seed}.pt",
               seed=SEEDS),
        samples = expand("data/" + POINT.replace("{", "{{").replace("}", "}}")
               + "/analysis/sample_spaces_{{t_stop}}_{{steps}}_{seed}.pt",
               seed=SEEDS),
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
        seeds = SEEDS,
        exhaustion_threshold = CLUSTERING_EXHAUSTION_THRESHOLD,
        **ansatz_params(),
    input:
        models = expand("data/" + POINT.replace("{", "{{").replace("}", "}}")
               + "/models/model_{{t_stop}}_{{steps}}_{seed}.pt",
               seed=SEEDS),
        samples = expand("data/" + POINT.replace("{", "{{").replace("}", "}}")
               + "/analysis/sample_spaces_{{t_stop}}_{{steps}}_{seed}.pt",
               seed=SEEDS),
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
