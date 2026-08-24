# Gap-fit route to the one-particle mass. Three routes to the same quantity are collected here:
#
#   plateau        the source workflow's vacuum and at-rest plateau energies, subtracted
#   gap_fit        two-state fit of the vacuum leg's ITE relaxation
#   superposition  the same fit on a prepared |vac> + |0> state, whose relaxation carries the gap
#
# The vacuum and at-rest legs are read from SOURCE_WORKFLOW; only the superposition leg is run here.

SRC = os.path.join("..", SOURCE_WORKFLOW, "data")

_BRANCH = f"{NDOF}_{BARE_MASS_HERE}_{AINVSQUARED}_{LBD_HERE}/{MODEL_LAYOUT}"
VACUUM = POINT
REST = f"{_BRANCH}/{ALPHA_REST}_0.0_0_{N_SAMPLES}_{BOUNDARY}"
_VACUUM_CONCRETE = f"{_BRANCH}/0.0_0.0_0_{N_SAMPLES}_{BOUNDARY}"
_VACUUM_WC = VACUUM.replace("{", "{{").replace("}", "}}")

SUP = SUPERPOSITION
_SUP_CONCRETE = f"{_BRANCH}/superposition/{N_SAMPLES}_{BOUNDARY}"
_SUP_WC = SUP.replace("{", "{{").replace("}", "}}")

VACUUM_SELECTORS = dict(alpha = 0.0, malpha = 0.0, kmom = 0)


# The superposition leg: start from |vac> + |0> and evolve it. The only ITE this workflow runs.
rule imaginary_time_evolution_APNL_superposition:
    resources:
        runtime = 460,
    params:
        module_path = MODULE_PATH,
        **ansatz_params(),
        **dict(MAIN_ITE_HYPER_PARAMETERS,
               regulator = 1e-5,
               save_every_t = 0.5,
               sampling_hmc_delta = 1.2e-1,
               sampling_trajs_equilibrate = 30,
               sampling_trajs_decorr = 2),
    input:
        f"{SRC}/{_VACUUM_CONCRETE}/models/model_{T_STOP}_{STEPS}_{{seed}}.pt",
        f"{SRC}/{REST}/models/model_{T_STOP}_{STEPS}_{{seed}}.pt",
    output:
        f"data/{SUP}/models/model_{{t_stop}}_{{steps}}_{{seed}}.pt",
        f"data/{SUP}/energy/energy_{{t_stop}}_{{steps}}_{{seed}}.npy",
        f"data/{SUP}/manifold_error/mfe_{{t_stop}}_{{steps}}_{{seed}}.npy",
        f"data/{SUP}/extra/esubtract_{{t_stop}}_{{steps}}_{{seed}}.npy",
    script:
        "scripts/03_ITE_superposition.py"


rule analysis_generate_samples_superposition:
    threads: 1
    params:
        module_path = MODULE_PATH,
        mplstyle = MPLSTYLE,
        n_sample = analysis_n_sample,
        **ansatz_params(),
        **ANALYSIS_ITE_HYPER_PARAMETERS,
    input:
        f"data/{SUP}/models/model_{{t_stop}}_{{steps}}_{{seed}}.pt",
    output:
        f"data/{SUP}/analysis/sample_spaces_{{t_stop}}_{{steps}}_{{seed}}.pt",
        f"plots/{SUP}/analysis/sample_spaces_{{t_stop}}_{{steps}}_{{seed}}.pdf",
    notebook:
        "scripts/analysis/04_generate_samples_superposition.ipynb"


rule estimate_MFE_traj_error_superposition:
    params:
        mplstyle = MPLSTYLE,
    input:
        f"data/{SUP}/energy/energy_{{t_stop}}_{{steps}}_{{seed}}.npy",
        f"data/{SUP}/manifold_error/mfe_{{t_stop}}_{{steps}}_{{seed}}.npy",
    output:
        f"data/{SUP}/manifold_error_traj/mfe_{{t_stop}}_{{steps}}_{{seed}}.npy",
        f"plots/{SUP}/manifold_error_traj/mfe_{{t_stop}}_{{steps}}_{{seed}}.png",
    notebook:
        "scripts/02_ITE/03_MFE.py.ipynb"


# Gap extraction -- two-state fits. The main-ITE trajectory alone cannot fit the gap: excited
# suppression has already damped the contamination the two-state fit needs. concat_excited_suppress
# glues the excited-suppress leg onto the front of the main one to bring it back.
rule analysis_generate_samples_excited_suppress:
    threads: 1
    params:
        module_path = MODULE_PATH,
        mplstyle = MPLSTYLE,
        n_sample = analysis_n_sample,
        **ansatz_params(),
        **ANALYSIS_ITE_HYPER_PARAMETERS,
    input:
        f"{SRC}/{VACUUM}/excited_suppress/models/model_{ES_T_STOP}_{ES_STEPS}_{{seed}}.pt",
    output:
        f"data/{VACUUM}/excited_suppress/analysis/sample_spaces_{ES_T_STOP}_{ES_STEPS}_{{seed}}.pt",
        f"plots/{VACUUM}/excited_suppress/analysis/sample_spaces_{ES_T_STOP}_{ES_STEPS}_{{seed}}.pdf",
    notebook:
        "scripts/analysis/01_generate_samples.ipynb"


rule concat_excited_suppress:
    params:
        es_t_stop = ES_T_STOP,
    input:
        es_models = f"{SRC}/{VACUUM}/excited_suppress/models/model_{ES_T_STOP}_{ES_STEPS}_{{seed}}.pt",
        es_energy = f"{SRC}/{VACUUM}/excited_suppress/energy/energy_{ES_T_STOP}_{ES_STEPS}_{{seed}}.npy",
        es_samples = f"data/{VACUUM}/excited_suppress/analysis/sample_spaces_{ES_T_STOP}_{ES_STEPS}_{{seed}}.pt",
        main_models = f"{SRC}/{VACUUM}/models/model_{{t_stop}}_{{steps}}_{{seed}}.pt",
        main_energy = f"{SRC}/{VACUUM}/energy/energy_{{t_stop}}_{{steps}}_{{seed}}.npy",
        main_samples = f"{SRC}/{VACUUM}/analysis/sample_spaces_{{t_stop}}_{{steps}}_{{seed}}.pt",
    output:
        models = f"data/{VACUUM}/excited_suppress_concat/models/model_{{t_stop}}_{{steps}}_{{seed}}.pt",
        energy = f"data/{VACUUM}/excited_suppress_concat/energy/energy_{{t_stop}}_{{steps}}_{{seed}}.npy",
        samples = f"data/{VACUUM}/excited_suppress_concat/analysis/sample_spaces_{{t_stop}}_{{steps}}_{{seed}}.pt",
    script:
        "scripts/analysis/06_concat_excited_suppress.py"


rule analysis_energy_gap:
    params:
        module_path = MODULE_PATH,
        mplstyle = MPLSTYLE,
        **ansatz_params(),
    input:
        f"data/{VACUUM}/excited_suppress_concat/models/model_{{t_stop}}_{{steps}}_{{seed}}.pt",
        f"data/{VACUUM}/excited_suppress_concat/analysis/sample_spaces_{{t_stop}}_{{steps}}_{{seed}}.pt",
        f"data/{VACUUM}/excited_suppress_concat/energy/energy_{{t_stop}}_{{steps}}_{{seed}}.npy",
    output:
        f"plots/{VACUUM}/analysis/energy/egap_{{t_stop}}_{{steps}}_{{seed}}.pdf",
        f"data/{VACUUM}/analysis/energy_estimates/egap_{{t_stop}}_{{steps}}_{{seed}}.npy",
        f"data/{VACUUM}/analysis/energy_bootstraps/egap_{{t_stop}}_{{steps}}_{{seed}}.npy",
        # [tau_start, tau_stop] of the fit window, in ITE time.
        f"data/{VACUUM}/analysis/fit_range/egap_{{t_stop}}_{{steps}}_{{seed}}.npy",
    notebook:
        "scripts/analysis/02_energy_extraction_gap.ipynb"


rule analysis_energy_gap_superposition:
    params:
        module_path = MODULE_PATH,
        mplstyle = MPLSTYLE,
        **ansatz_params(),
    input:
        f"data/{SUP}/models/model_{{t_stop}}_{{steps}}_{{seed}}.pt",
        f"data/{SUP}/analysis/sample_spaces_{{t_stop}}_{{steps}}_{{seed}}.pt",
        f"data/{SUP}/energy/energy_{{t_stop}}_{{steps}}_{{seed}}.npy",
    output:
        f"plots/{SUP}/analysis/energy/egap_{{t_stop}}_{{steps}}_{{seed}}.pdf",
        f"data/{SUP}/analysis/energy_estimates/egap_{{t_stop}}_{{steps}}_{{seed}}.npy",
        f"data/{SUP}/analysis/energy_bootstraps/egap_{{t_stop}}_{{steps}}_{{seed}}.npy",
        # [tau_start, tau_stop] of the fit window, in ITE time.
        f"data/{SUP}/analysis/fit_range/egap_{{t_stop}}_{{steps}}_{{seed}}.npy",
    notebook:
        "scripts/analysis/05_energy_extraction_gap_superposition.ipynb"


rule analysis_energy_gap_systematicerror:
    params:
        module_path = MODULE_PATH,
        mplstyle = MPLSTYLE,
        **VACUUM_SELECTORS,
        **ansatz_params(),
    input:
        f"data/{VACUUM}/analysis/energy_estimates/egap_{{t_stop}}_{{steps}}_{{seed}}.npy",
        f"{SRC}/{VACUUM}/manifold_error_traj/mfe_{{t_stop}}_{{steps}}_{{seed}}.npy",
        f"data/{VACUUM}/analysis/fit_range/egap_{{t_stop}}_{{steps}}_{{seed}}.npy",
        f"data/{VACUUM}/excited_suppress_concat/models/model_{{t_stop}}_{{steps}}_{{seed}}.pt",
        f"data/{VACUUM}/excited_suppress_concat/analysis/sample_spaces_{{t_stop}}_{{steps}}_{{seed}}.pt",
    output:
        f"plots/{VACUUM}/analysis/energy_systematic/egap_{{t_stop}}_{{steps}}_{{seed}}.png",
        f"data/{VACUUM}/analysis/energy_estimates/egapsystematic_{{t_stop}}_{{steps}}_{{seed}}.npy",
    notebook:
        "scripts/analysis/03_energy_systematic.py.ipynb"


rule analysis_energy_gap_superposition_systematicerror:
    params:
        module_path = MODULE_PATH,
        mplstyle = MPLSTYLE,
        **VACUUM_SELECTORS,
        **ansatz_params(),
    input:
        f"data/{SUP}/analysis/energy_estimates/egap_{{t_stop}}_{{steps}}_{{seed}}.npy",
        f"data/{SUP}/manifold_error_traj/mfe_{{t_stop}}_{{steps}}_{{seed}}.npy",
        f"data/{SUP}/analysis/fit_range/egap_{{t_stop}}_{{steps}}_{{seed}}.npy",
        f"data/{SUP}/models/model_{{t_stop}}_{{steps}}_{{seed}}.pt",
        f"data/{SUP}/analysis/sample_spaces_{{t_stop}}_{{steps}}_{{seed}}.pt",
    output:
        f"plots/{SUP}/analysis/energy_systematic/egap_{{t_stop}}_{{steps}}_{{seed}}.png",
        f"data/{SUP}/analysis/energy_estimates/egapsystematic_{{t_stop}}_{{steps}}_{{seed}}.npy",
    notebook:
        "scripts/analysis/03_energy_systematic.py.ipynb"


# Model averaging over seeds
rule model_average_energy_gap:
    params:
        module_path = MODULE_PATH,
        mplstyle = MPLSTYLE,
        **VACUUM_SELECTORS,
    input:
        expand(f"data/{_VACUUM_WC}/analysis/energy_estimates/egapsystematic_{{{{t_stop}}}}_{{{{steps}}}}_{{seed}}.npy",
               seed=SEEDS),
        expand(f"data/{_VACUUM_WC}/analysis/energy_bootstraps/egap_{{{{t_stop}}}}_{{{{steps}}}}_{{seed}}.npy",
               seed=SEEDS),
    output:
        f"plots/{VACUUM}/analysis/energy_modelaveraged/egap_{{t_stop}}_{{steps}}.pdf",
        f"data/{VACUUM}/analysis/energy_estimates_modelaveraged/egap_{{t_stop}}_{{steps}}.npy",
        f"data/{VACUUM}/analysis/energy_estimates_modelaveraged_bootstraps/egap_{{t_stop}}_{{steps}}.npy",
    notebook:
        "scripts/analysis/03_energy_modelaveraging.py.ipynb"


rule model_average_energy_gap_superposition:
    params:
        module_path = MODULE_PATH,
        mplstyle = MPLSTYLE,
        **VACUUM_SELECTORS,
    input:
        expand(f"data/{_SUP_WC}/analysis/energy_estimates/egapsystematic_{{{{t_stop}}}}_{{{{steps}}}}_{{seed}}.npy",
               seed=SEEDS),
        expand(f"data/{_SUP_WC}/analysis/energy_bootstraps/egap_{{{{t_stop}}}}_{{{{steps}}}}_{{seed}}.npy",
               seed=SEEDS),
    output:
        f"plots/{SUP}/analysis/energy_modelaveraged/egap_{{t_stop}}_{{steps}}.pdf",
        f"data/{SUP}/analysis/energy_estimates_modelaveraged/egap_{{t_stop}}_{{steps}}.npy",
        f"data/{SUP}/analysis/energy_estimates_modelaveraged_bootstraps/egap_{{t_stop}}_{{steps}}.npy",
    notebook:
        "scripts/analysis/03_energy_modelaveraging.py.ipynb"


# Results and figure -- two rules reading the same inputs: the JSON is the deliverable, the PDF a
# figure that will be reworked, and a figure rework must not be able to break the numbers.
_GAP_INPUTS = [
    # plateau route, from the source workflow
    f"{SRC}/{_VACUUM_CONCRETE}/analysis/energy_estimates_modelaveraged/e_{T_STOP}_{STEPS}.npy",
    f"{SRC}/{REST}/analysis/energy_estimates_modelaveraged/e_{T_STOP}_{STEPS}.npy",
    # gap-fit route
    f"data/{_VACUUM_CONCRETE}/analysis/energy_estimates_modelaveraged/egap_{T_STOP}_{STEPS}.npy",
    # superposition route, on its own longer window
    f"data/{_SUP_CONCRETE}/analysis/energy_estimates_modelaveraged/egap_{SUP_T_STOP}_{SUP_STEPS}.npy",
]

_GAP_PARAMS = dict(ndof = NDOF, bare_mass = BARE_MASS_HERE, ainvsquared = AINVSQUARED,
                   lbd = LBD_HERE, model_layout = MODEL_LAYOUT, t_stop = T_STOP, steps = STEPS)


rule gap_results:
    params:
        **_GAP_PARAMS,
    input:
        _GAP_INPUTS,
    output:
        results = f"data/{_BRANCH}/{N_SAMPLES}_{BOUNDARY}/results/gap_{T_STOP}_{STEPS}.json",
    script:
        "scripts/analysis/05_gap_results.py"


rule gap_fit_publication:
    params:
        module_path = MODULE_PATH,
        mplstyle = MPLSTYLE,
        **_GAP_PARAMS,
    input:
        _GAP_INPUTS,
    output:
        "plots_publication/energy_fit.pdf",
    notebook:
        "scripts/publication/04_energy_overview.py.ipynb"


# Targets: the numbers, and the publication figure.
MAIN_TARGETS = [
    rules.gap_results.output.results,
    rules.gap_fit_publication.output[0],
]

# Internal checks that a run went cleanly. Not deliverables.
DIAGNOSTIC_TARGETS = (
    # per-seed gap fits and their systematics, both fit routes
    expand(f"plots/{_VACUUM_CONCRETE}/analysis/energy/egap_{T_STOP}_{STEPS}_{{seed}}.pdf", seed=SEEDS)
    + expand(f"plots/{_VACUUM_CONCRETE}/analysis/energy_systematic/egap_{T_STOP}_{STEPS}_{{seed}}.png",
             seed=SEEDS)
    + expand(f"plots/{_SUP_CONCRETE}/analysis/energy/egap_{SUP_T_STOP}_{SUP_STEPS}_{{seed}}.pdf",
             seed=SEEDS)
    + expand(f"plots/{_SUP_CONCRETE}/analysis/energy_systematic/egap_{SUP_T_STOP}_{SUP_STEPS}_{{seed}}.png",
             seed=SEEDS)
    # the superposition leg is the only ITE this workflow runs -- watch its manifold error
    + expand(f"plots/{_SUP_CONCRETE}/manifold_error_traj/mfe_{SUP_T_STOP}_{SUP_STEPS}_{{seed}}.png",
             seed=SEEDS)
    # model-averaged results of both fit routes
    + [f"plots/{_VACUUM_CONCRETE}/analysis/energy_modelaveraged/egap_{T_STOP}_{STEPS}.pdf",
       f"plots/{_SUP_CONCRETE}/analysis/energy_modelaveraged/egap_{SUP_T_STOP}_{SUP_STEPS}.pdf"]
)


# NOTE: `rule all` lives in the workflow's own Snakefile -- Snakemake 9 resolves the default
# target only from the file it is invoked on, never from an included one.
rule deliverables:
    input:
        MAIN_TARGETS,


rule diagnostics:
    input:
        DIAGNOSTIC_TARGETS,
