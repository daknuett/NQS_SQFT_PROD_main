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
    retrain_start = r"[0-9.]+",


# Fixed values for the ortho ITE.
ORTHO_T_STOP = 20.0
ORTHO_STEPS = 1000
ORTHO_RUN = f"{ORTHO_T_STOP}_{ORTHO_STEPS}"
# {retrain_every}_{retrain_lr}_{retrain_steps}_{retrain_start}: the alpha->0 re-fit, held off until
# tau = retrain_start (phase 1 evolves with no re-fit, phase 2 re-fits from there on).
RETRAIN = "10_1e-06_2_0.0"   # re-fit every 10 steps, lr 1e-6, 2 steps, from tau = 0
N_VAC_SPACES = 80
N_VAC_WALKERS = 8000
N_ORTHO_SAMPLES = 8000
LEGS = ["A", "B", "C"]                    # 2-, 3-, 4-state towers

# Path fragments (PARAMS and STAMP come from config.smk).
ORTHO_DIR = PARAMS + "/orthoseq_{prepared}/{n_samples}_{boundary}/{retrain_every}_{retrain_lr}_{retrain_steps}_{retrain_start}"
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
    esubtract_dampening = 0.1,               # part of the ITE (e_subtract norm-keeping) -- NOT a retraining term
    n_ortho_samples = N_ORTHO_SAMPLES,
    retrain_norm_penalty = 1.0,              # re-fit norm cost -- ENABLED; ratio to shape cost at start of each re-fit
    retrain_norm_mode = "target",            # re-fit norm variant: "target" preserves norm (no reference); "reference" is the fixed anchor
)


def _ortho(template, leg, retrain=RETRAIN):
    """`template` with this workflow's fixed values filled in, once per seed, for one leg."""
    re_every, re_lr, re_steps, re_start = retrain.split("_")
    return [template.format(ndof=NDOF, bare_mass=BARE_MASS_HERE, ainvsquared=AINVSQUARED,
                            lbd=LBD_HERE, model_layout=MODEL_LAYOUT, prepared=leg,
                            n_samples=N_SAMPLES, boundary=BOUNDARY,
                            retrain_every=re_every, retrain_lr=re_lr, retrain_steps=re_steps,
                            retrain_start=re_start,
                            t_stop=ORTHO_T_STOP, steps=ORTHO_STEPS, seed=seed)
            for seed in SEEDS]


ORTHO_TARGETS = (
    [p for leg in LEGS
       for p in _ortho("plots/" + ORTHO_DIR + "/e_and_alpha_{t_stop}_{steps}_{seed}.png", leg)]
    + [p for leg in LEGS
         for p in _ortho("plots/" + ORTHO_DIR + "/analysis/energy_finalE/e_{t_stop}_{steps}_{seed}.pdf", leg)]
)


# Tower spectrum: the three legs' finalE energies (levels 1, 2, 3), the seeds model-averaged, on one
# figure. Fixed to the RETRAIN config, so no retrain wildcards here.
TOWER_DIR = PARAMS + f"/orthoseq_tower/{{n_samples}}_{{boundary}}/{RETRAIN}"


def _finalE(leg, kind):
    """The per-seed finalE files of one leg (list, seed order)."""
    sub = {"e": "energy_estimates_finalE", "bs": "energy_bootstraps_finalE"}[kind]
    d = PARAMS + f"/orthoseq_{leg}/{{n_samples}}_{{boundary}}/{RETRAIN}"
    return [f"data/{d}/analysis/{sub}/e_{{t_stop}}_{{steps}}_{seed}.npy" for seed in SEEDS]


TOWER_TARGETS = [
    ("plots/" + TOWER_DIR + "/spectrum_{t_stop}_{steps}.pdf").format(
        ndof=NDOF, bare_mass=BARE_MASS_HERE, ainvsquared=AINVSQUARED, lbd=LBD_HERE,
        model_layout=MODEL_LAYOUT, n_samples=N_SAMPLES, boundary=BOUNDARY,
        t_stop=ORTHO_T_STOP, steps=ORTHO_STEPS)
]

ORTHO_TARGETS = ORTHO_TARGETS + TOWER_TARGETS

# Gram-Schmidt clustering, per leg: each seed's orthogonalized top state is purified (re-fit to a
# plain single-state model) so the seeds can be clustered into levels + degeneracy exactly like the
# 01_0X spectrum runs. The clustering reuses the shared analysis notebook unchanged.
PURIFY = dict(
    n_purify_samples = 8000,    # many samples: the fit must not chase a small-sample artefact
    purify_lr = 1e-5,           # low: a higher Adam rate destabilizes the fit on this landscape
    purify_steps = 1000,
)
CLUSTERING_EXHAUSTION_THRESHOLD = 0.80


def _gs_targets():
    re_every, re_lr, re_steps, re_start = RETRAIN.split("_")
    return [("plots/" + ORTHO_DIR + "/analysis/energy_levels_gs/e_{t_stop}_{steps}.pdf").format(
                ndof=NDOF, bare_mass=BARE_MASS_HERE, ainvsquared=AINVSQUARED, lbd=LBD_HERE,
                model_layout=MODEL_LAYOUT, prepared=leg, n_samples=N_SAMPLES, boundary=BOUNDARY,
                retrain_every=re_every, retrain_lr=re_lr, retrain_steps=re_steps,
                retrain_start=re_start, t_stop=ORTHO_T_STOP, steps=ORTHO_STEPS)
            for leg in LEGS]


ORTHO_TARGETS = ORTHO_TARGETS + _gs_targets()

# Tower spectrum from the Gram-Schmidt clustered levels (leg A/B/C -> level 1/2/3), the GS analogue
# of orthoseq_tower. Its JSON feeds the root spectrum_overview_gs.
TOWER_GS_DIR = PARAMS + f"/orthoseq_tower_gs/{{n_samples}}_{{boundary}}/{RETRAIN}"


def _gs_levels(leg, kind):
    sub = {"e": "energy_levels_gs", "bs": "energy_levels_gs_bootstraps"}[kind]
    d = PARAMS + f"/orthoseq_{leg}/{{n_samples}}_{{boundary}}/{RETRAIN}"
    return f"data/{d}/analysis/{sub}/e_{{t_stop}}_{{steps}}.npy"


def _gs_vacuum_up(kind):
    """The upstream vacuum's clustered energy: the state the legs' towers are built on."""
    sub = {"e": "energy_levels_gs", "bs": "energy_levels_gs_bootstraps"}[kind]
    return (f"{UPSTREAM}/data/{PARAMS}/0.0_0.0_0_{{n_samples}}_{{boundary}}"
            f"/analysis/{sub}/e_{MAIN_T_STOP}_{MAIN_STEPS}.npy")


TOWER_GS_TARGET = [
    ("data/" + TOWER_GS_DIR + "/results/spectrum_{t_stop}_{steps}.json").format(
        ndof=NDOF, bare_mass=BARE_MASS_HERE, ainvsquared=AINVSQUARED, lbd=LBD_HERE,
        model_layout=MODEL_LAYOUT, n_samples=N_SAMPLES, boundary=BOUNDARY,
        t_stop=ORTHO_T_STOP, steps=ORTHO_STEPS)
]

ORTHO_TARGETS = ORTHO_TARGETS + TOWER_GS_TARGET

# Tower spectrum from the momentum-split clustered levels (leg A/B/C -> level 1/2/3), the symmetry
# analogue of orthoseq_tower_gs; the levels come from 07_symmetrize instead of the plain clustering.
TOWER_SYM_DIR = PARAMS + f"/orthoseq_tower_sym/{{n_samples}}_{{boundary}}/{RETRAIN}"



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


rule tower_spectrum:
    # The three legs' finalE energies, seeds model-averaged, plotted as one tower.
    params:
        module_path = MODULE_PATH,
        mplstyle = MPLSTYLE,
    input:
        est_A = _finalE("A", "e"),
        est_B = _finalE("B", "e"),
        est_C = _finalE("C", "e"),
        bs_A = _finalE("A", "bs"),
        bs_B = _finalE("B", "bs"),
        bs_C = _finalE("C", "bs"),
    output:
        plot = f"plots/{TOWER_DIR}/spectrum_{{t_stop}}_{{steps}}.pdf",
        results = f"data/{TOWER_DIR}/results/spectrum_{{t_stop}}_{{steps}}.json",
        gap = f"data/{TOWER_DIR}/analysis/spectrum_{{t_stop}}_{{steps}}.npy",
        gap_bootstraps = f"data/{TOWER_DIR}/analysis/spectrum_bootstraps_{{t_stop}}_{{steps}}.npy",
    script:
        "scripts/04_orthoIte_analysis/03_tower_spectrum.py"


rule purify_state:
    # Re-fit one seed's orthogonalized top state to a plain single-state model (alpha absorbed), over
    # many frozen-vacuum samples. The ITE re-fit's shape cost, run to convergence.
    params:
        module_path = MODULE_PATH,
        **ansatz_params(),
        n_purify_samples = PURIFY["n_purify_samples"],
        purify_lr = PURIFY["purify_lr"],
        purify_steps = PURIFY["purify_steps"],
    input:
        f"data/{ORTHO_DIR}/models/model_{{t_stop}}_{{steps}}_{{seed}}.pt",
        f"data/{VAC}",
    output:
        f"data/{ORTHO_DIR}/analysis/purified_models/model_{{t_stop}}_{{steps}}_{{seed}}.pt",
    script:
        "scripts/04_orthoIte_analysis/04_purify.py"


rule model_clustering_gramschmidt:
    # The purified seeds of one leg, orthonormalized and clustered into levels + degeneracy. Reuses
    # the 01_0X spectrum notebook unchanged: after purification a seed is an ordinary single state.
    params:
        module_path = MODULE_PATH,
        mplstyle = MPLSTYLE,
        seeds = SEEDS,
        exhaustion_threshold = CLUSTERING_EXHAUSTION_THRESHOLD,
        **ansatz_params(),
    input:
        models = expand("data/" + ORTHO_DIR.replace("{", "{{").replace("}", "}}")
               + "/analysis/purified_models/model_{{t_stop}}_{{steps}}_{seed}.pt", seed=SEEDS),
        samples = expand("data/" + ORTHO_DIR.replace("{", "{{").replace("}", "}}")
               + "/analysis/sample_spaces_{{t_stop}}_{{steps}}_{seed}.pt", seed=SEEDS),
    output:
        f"plots/{ORTHO_DIR}/analysis/energy_levels_gs/e_{{t_stop}}_{{steps}}.pdf",
        # (n_levels, 4): energy, statistical error, systematic, degeneracy
        f"data/{ORTHO_DIR}/analysis/energy_levels_gs/e_{{t_stop}}_{{steps}}.npy",
        # (n_levels, 2, n_bootstrap): statistical bootstrap, systematic pseudo-bootstrap
        f"data/{ORTHO_DIR}/analysis/energy_levels_gs_bootstraps/e_{{t_stop}}_{{steps}}.npy",
        # (n_seeds, n_levels): overlap of each seed with each level
        f"data/{ORTHO_DIR}/analysis/energy_levels_gs_overlaps/e_{{t_stop}}_{{steps}}.npy",
    notebook:
        "scripts/analysis/03_energy_clustering_gramschmidt.py.ipynb"


rule tower_spectrum_gs:
    # The three legs' Gram-Schmidt clustered levels (leg A/B/C -> level 1/2/3) against the upstream
    # vacuum, same schema as spectrum_gs. Feeds the root spectrum_overview_gs.
    params:
        mplstyle = MPLSTYLE,
        module_path = MODULE_PATH,
    input:
        e_vacuum = _gs_vacuum_up("e"),
        bs_vacuum = _gs_vacuum_up("bs"),
        e_legs = [_gs_levels(leg, "e") for leg in LEGS],
        bs_legs = [_gs_levels(leg, "bs") for leg in LEGS],
    output:
        plot = f"plots/{TOWER_GS_DIR}/spectrum_{{t_stop}}_{{steps}}.pdf",
        results = f"data/{TOWER_GS_DIR}/results/spectrum_{{t_stop}}_{{steps}}.json",
        gap = f"data/{TOWER_GS_DIR}/analysis/spectrum_{{t_stop}}_{{steps}}.npy",
        gap_bootstraps = f"data/{TOWER_GS_DIR}/analysis/spectrum_bootstraps_{{t_stop}}_{{steps}}.npy",
    notebook:
        "scripts/04_orthoIte_analysis/05_tower_spectrum_gs.py.ipynb"


