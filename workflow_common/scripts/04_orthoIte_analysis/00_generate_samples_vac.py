"""Sample spaces drawn from the frozen vacuum |phi_0|^2.

Two consumers: the extraction (for the overlap coefficients) and the ortho ITE itself (one space per
step, replacing the MCMC it used to run inline). phi_0 never evolves, so nothing here depends on the
leg, on tau or on the number of steps -- the spaces are generated once per seed and reused.
"""

import torch

import sys
sys.path.append(snakemake.params.module_path)

from model import build_model
from importance_sampling import continue_bounded_importance_sample_with_radial, HMC_step, radial_step
from symplectic import LeapFrog

torch.set_num_threads(1)

ndof = int(snakemake.wildcards.ndof)
boundary = float(snakemake.wildcards.boundary)
mdl_str = snakemake.wildcards.model_layout
n_spaces = int(snakemake.wildcards.n_spaces)
n_walkers = int(snakemake.wildcards.n_walkers)

sampling_hmc_delta = snakemake.params.sampling_hmc_delta
sampling_hmc_steps = snakemake.params.sampling_hmc_steps
sampling_rwr_sigma = snakemake.params.sampling_rwr_sigma
sampling_rwr_sweeps = snakemake.params.sampling_rwr_sweeps
sampling_sigma_radial = snakemake.params.sampling_sigma_radial
sampling_trajs_equilibrate = snakemake.params.sampling_trajs_equilibrate
sampling_trajs_decorr = snakemake.params.sampling_trajs_decorr

torch.manual_seed(int(snakemake.wildcards.seed))

model = build_model(mdl_str, ndof, activation=snakemake.params.activation,
                    envelope=snakemake.params.envelope)
model.load_state_dict(torch.load(snakemake.input[0], weights_only=True))

p = lambda x: torch.abs(model(x))**2
S = lambda x: -torch.log(p(x))

sample_space = torch.zeros(n_walkers, ndof, dtype=torch.double)
sample_space, probability, ar = continue_bounded_importance_sample_with_radial(
        p, sample_space, boundary,
        sampling_rwr_sigma / 8, sampling_sigma_radial / 8, sampling_rwr_sweeps * 8)

for _ in range(sampling_trajs_equilibrate):
    sample_space, ar = HMC_step(S, sample_space, sampling_hmc_delta, sampling_hmc_steps, LeapFrog(), boundary=boundary)
    sample_space, arr = radial_step(p, sample_space, boundary, sampling_sigma_radial)

sample_spaces = torch.zeros(n_spaces, n_walkers, ndof, dtype=torch.double)
probabilities = torch.zeros(n_spaces, n_walkers, dtype=torch.double)
acceptance_rates = torch.zeros(n_spaces, 2, dtype=torch.double)
for j in range(n_spaces):
    for _ in range(sampling_trajs_decorr):
        sample_space, ar = HMC_step(S, sample_space, sampling_hmc_delta, sampling_hmc_steps, LeapFrog(), boundary=boundary)
        sample_space, arr = radial_step(p, sample_space, boundary, sampling_sigma_radial)
    sample_spaces[j] = sample_space.clone()
    with torch.no_grad():
        probabilities[j] = p(sample_space).squeeze()
    acceptance_rates[j, 0], acceptance_rates[j, 1] = ar, arr
    if j % 50 == 0 or j == n_spaces - 1:
        print(f"{j + 1}/{n_spaces}  AR: {ar:.1%}, ARR: {arr:.1%}", flush=True)

torch.save({"samples": sample_spaces, "probability": probabilities,
            "acceptance_rates": acceptance_rates}, snakemake.output[0])
