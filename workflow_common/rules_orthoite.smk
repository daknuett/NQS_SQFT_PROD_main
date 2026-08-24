# Ortho-ITE rule set (02_0X_orthoITE_*).
#
# The tower's lower states are frozen and the highest is evolved orthogonally to them. The vacuum
# and the unselected warm-up are reused from the sibling 01_0X spectrum workflow (UPSTREAM); nothing
# upstream is recomputed here. Physics point, SEEDS and UPSTREAM come from the workflow's Snakefile.

wildcard_constraints:
    prepared = r"[A-Z]",
    n_spaces = r"\d+",
    n_walkers = r"\d+",
    retrain_every = r"\d+",
    retrain_lr = r"[0-9.e-]+",
    retrain_steps = r"\d+",


# Fixed values for the ortho ITE.
ORTHO_T_STOP = 30.0
ORTHO_STEPS = 1500
ORTHO_RUN = f"{ORTHO_T_STOP}_{ORTHO_STEPS}"
RETRAIN = "10_1e-04_10"                  # {retrain_every}_{retrain_lr}_{retrain_steps}: the alpha->0 re-fit
N_VAC_SPACES = 80
N_VAC_WALKERS = 8000
N_ORTHO_SAMPLES = 64000
LEGS = ["A", "B", "C"]                    # 2-, 3-, 4-state towers

# Path fragments (PARAMS and STAMP come from config.smk).
ORTHO_DIR = PARAMS + "/orthoseq_{prepared}/{n_samples}_{boundary}/{retrain_every}_{retrain_lr}_{retrain_steps}"
VAC = PARAMS + f"/vacuum_sample_spaces/{{n_samples}}_{{boundary}}/spaces_{N_VAC_SPACES}x{N_VAC_WALKERS}_{{seed}}.pt"

# Reused from the 01 sibling: the vacuum (unselected main ITE) and the unselected warm-up.
VACUUM_UP = f"{UPSTREAM}/data/{PARAMS}/0.0_0.0_0_{{n_samples}}_{{boundary}}/models/model_{MAIN_T_STOP}_{MAIN_STEPS}_{{seed}}.pt"
WARMUP_UP = f"{UPSTREAM}/data/{PARAMS}/initial/0.0_0.0_0_{{n_samples}}_{{boundary}}/models/model_{WARMUP_T_STOP}_{WARMUP_STEPS}_{{seed}}.pt"

ORTHO_PREP_SAMPLER = dict(
    sampling_rwr_sigma = .54,
    sampling_rwr_sweeps = 32,
    sampling_sigma_radial = 1.6,
    sampling_trajs_equilibrate = 40,
)

VAC_SAMPLER = dict(
    sampling_hmc_delta = 1.2e-1,
    sampling_hmc_steps = 6,
    sampling_rwr_sigma = .54,
    sampling_rwr_sweeps = 18,
    sampling_sigma_radial = 1.6,
    sampling_trajs_equilibrate = 40,
    sampling_trajs_decorr = 8,
)

OITE_HYPER_PARAMETERS = dict(
    svd_cut = 1e-5,
    regulator = 1e-4,
    save_every_t = 0.5,
    esubtract_dampening = 0.1,
    n_ortho_samples = N_ORTHO_SAMPLES,
)


def _ortho(template, leg):
    """`template` with this workflow's fixed values filled in, once per seed, for one leg."""
    re_every, re_lr, re_steps = RETRAIN.split("_")
    return [template.format(ndof=NDOF, bare_mass=BARE_MASS_HERE, ainvsquared=AINVSQUARED,
                            lbd=LBD_HERE, model_layout=MODEL_LAYOUT, prepared=leg,
                            n_samples=N_SAMPLES, boundary=BOUNDARY,
                            retrain_every=re_every, retrain_lr=re_lr, retrain_steps=re_steps,
                            t_stop=ORTHO_T_STOP, steps=ORTHO_STEPS, seed=seed)
            for seed in SEEDS]


ORTHO_TARGETS = (
    [p for leg in LEGS
       for p in _ortho("plots/" + ORTHO_DIR + "/e_and_alpha_{t_stop}_{steps}_{seed}.png", leg)]
    + [p for leg in LEGS
         for p in _ortho("plots/" + ORTHO_DIR + "/analysis/energy_finalE/e_{t_stop}_{steps}_{seed}.pdf", leg)]
)


# ------------------------------------------------------------------------------------------------
# Prepared states -- read out of the 01 sibling's finished runs
# ------------------------------------------------------------------------------------------------

rule get_model_prepared_vacuum:
    input:
        VACUUM_UP,
    output:
        f"data/{PARAMS}/prepared_models/vacuum/{{n_samples}}_{{boundary}}/model_{{seed}}.pt",
    script:
        "scripts/02_prepare/01_get_prepared_model.py"


rule get_model_prepared_vacuum_initial:
    input:
        WARMUP_UP,
    output:
        f"data/{PARAMS}/prepared_models/vacuum_initial/{{n_samples}}_{{boundary}}/model_{{seed}}.pt",
    script:
        "scripts/02_prepare/01_get_prepared_model.py"


# ------------------------------------------------------------------------------------------------
# Ortho model preparation -- one rule per leg (its {prepared} label)
# ------------------------------------------------------------------------------------------------

rule generate_ortho_model_A:
    # Leg A: (vacuum, unselected warm-up) -> a 2-state OrthoModel, Gram-Schmidt'ed.
    params:
        module_path = MODULE_PATH,
        **ansatz_params(),
        **ORTHO_PREP_SAMPLER,
    input:
        f"data/{PARAMS}/prepared_models/vacuum/{{n_samples}}_{{boundary}}/model_{{seed}}.pt",
        f"data/{PARAMS}/prepared_models/vacuum_initial/{{n_samples}}_{{boundary}}/model_{{seed}}.pt",
    output:
        f"data/{PARAMS}/prepared_ortho_models/A/{{n_samples}}_{{boundary}}/model_{{seed}}.pt",
    script:
        "scripts/03_orthoIte/00_generate_ortho_model.py"


rule generate_ortho_model_B:
    # Leg B: 3-state tower on leg A's finished ortho run + the unselected warm-up on top.
    params:
        module_path = MODULE_PATH,
        **ansatz_params(),
        **ORTHO_PREP_SAMPLER,
        n_states = 3,
    input:
        f"data/{PARAMS}/orthoseq_A/{{n_samples}}_{{boundary}}/{RETRAIN}/models/model_{ORTHO_RUN}_{{seed}}.pt",
        f"data/{PARAMS}/prepared_models/vacuum_initial/{{n_samples}}_{{boundary}}/model_{{seed}}.pt",
    output:
        f"data/{PARAMS}/prepared_ortho_models/B/{{n_samples}}_{{boundary}}/model_{{seed}}.pt",
    script:
        "scripts/03_orthoIte/00_D_generate_orthoN_model.py"


rule generate_ortho_model_C:
    # Leg C: 4-state tower on leg B.
    params:
        module_path = MODULE_PATH,
        **ansatz_params(),
        **ORTHO_PREP_SAMPLER,
        n_states = 4,
    input:
        f"data/{PARAMS}/orthoseq_B/{{n_samples}}_{{boundary}}/{RETRAIN}/models/model_{ORTHO_RUN}_{{seed}}.pt",
        f"data/{PARAMS}/prepared_models/vacuum_initial/{{n_samples}}_{{boundary}}/model_{{seed}}.pt",
    output:
        f"data/{PARAMS}/prepared_ortho_models/C/{{n_samples}}_{{boundary}}/model_{{seed}}.pt",
    script:
        "scripts/03_orthoIte/00_D_generate_orthoN_model.py"


# ------------------------------------------------------------------------------------------------
# Ortho ITE
# ------------------------------------------------------------------------------------------------

rule generate_samples_vac:
    # One pool of |phi_0|^2 spaces from the frozen vacuum, drawn once per seed and reused by every
    # leg's ITE and extraction.
    threads: 1
    params:
        module_path = MODULE_PATH,
        **ansatz_params(),
        **VAC_SAMPLER,
    input:
        f"data/{PARAMS}/prepared_models/vacuum/{{n_samples}}_{{boundary}}/model_{{seed}}.pt",
    output:
        f"data/{PARAMS}/vacuum_sample_spaces/{{n_samples}}_{{boundary}}/spaces_{{n_spaces}}x{{n_walkers}}_{{seed}}.pt",
    script:
        "scripts/04_orthoIte_analysis/00_generate_samples_vac.py"


rule orthoITESeq:
    # Lower states frozen, the highest evolved at the physical Hamiltonian and re-orthogonalized
    # every step. Draws its walkers from the vacuum pool; no MCMC runs here.
    resources:
        runtime = 1200,
    params:
        module_path = MODULE_PATH,
        **ansatz_params(),
        **OITE_HYPER_PARAMETERS,
    input:
        f"data/{PARAMS}/prepared_ortho_models/{{prepared}}/{{n_samples}}_{{boundary}}/model_{{seed}}.pt",
        f"data/{VAC}",
    output:
        f"data/{ORTHO_DIR}/models/model_{{t_stop}}_{{steps}}_{{seed}}.pt",
        f"data/{ORTHO_DIR}/energy/energy_{{t_stop}}_{{steps}}_{{seed}}.npy",
        f"data/{ORTHO_DIR}/manifold_error/mfe_{{t_stop}}_{{steps}}_{{seed}}.npy",
        f"data/{ORTHO_DIR}/extra/acceptance_rate_{{t_stop}}_{{steps}}_{{seed}}.npy",
        f"data/{ORTHO_DIR}/extra/sample_spaces_{{t_stop}}_{{steps}}_{{seed}}.npy",
        f"data/{ORTHO_DIR}/extra/alpha_{{t_stop}}_{{steps}}_{{seed}}.npy",
    script:
        "scripts/03_orthoIte/01_OITE_seq.py"


rule plot_e_and_alphaseq:
    params:
        mplstyle = MPLSTYLE,
    input:
        f"data/{ORTHO_DIR}/energy/energy_{{t_stop}}_{{steps}}_{{seed}}.npy",
        f"data/{ORTHO_DIR}/extra/alpha_{{t_stop}}_{{steps}}_{{seed}}.npy",
    output:
        f"plots/{ORTHO_DIR}/e_and_alpha_{{t_stop}}_{{steps}}_{{seed}}.png",
    notebook:
        "scripts/03_orthoIte/02_plot_E_alpha.py.ipynb"


# ------------------------------------------------------------------------------------------------
# Analysis -- finalE extraction
# ------------------------------------------------------------------------------------------------

rule analysis_generate_samples:
    threads: 1
    params:
        module_path = MODULE_PATH,
        mplstyle = MPLSTYLE,
        n_sample = analysis_n_sample,
        **ansatz_params(),
        **ANALYSIS_ITE_HYPER_PARAMETERS,
    input:
        f"data/{ORTHO_DIR}/models/model_{{t_stop}}_{{steps}}_{{seed}}.pt",
    output:
        f"data/{ORTHO_DIR}/analysis/sample_spaces_{{t_stop}}_{{steps}}_{{seed}}.pt",
        f"plots/{ORTHO_DIR}/analysis/sample_spaces_{{t_stop}}_{{steps}}_{{seed}}.pdf",
    notebook:
        "scripts/04_orthoIte_analysis/01_generate_samples.ipynb"


rule analysis_energy_extract_finalE:
    params:
        module_path = MODULE_PATH,
        mplstyle = MPLSTYLE,
        **ansatz_params(),
    input:
        f"data/{ORTHO_DIR}/models/model_{{t_stop}}_{{steps}}_{{seed}}.pt",
        f"data/{ORTHO_DIR}/analysis/sample_spaces_{{t_stop}}_{{steps}}_{{seed}}.pt",
        f"data/{ORTHO_DIR}/energy/energy_{{t_stop}}_{{steps}}_{{seed}}.npy",
        f"data/{VAC}",
    output:
        f"plots/{ORTHO_DIR}/analysis/energy_finalE/e_{{t_stop}}_{{steps}}_{{seed}}.pdf",
        f"data/{ORTHO_DIR}/analysis/energy_estimates_finalE/e_{{t_stop}}_{{steps}}_{{seed}}.npy",
        f"data/{ORTHO_DIR}/analysis/energy_bootstraps_finalE/e_{{t_stop}}_{{steps}}_{{seed}}.npy",
    notebook:
        "scripts/04_orthoIte_analysis/02_C_energy_extraction_finalE.ipynb"
