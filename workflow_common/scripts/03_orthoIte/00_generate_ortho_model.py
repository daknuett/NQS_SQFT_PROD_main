"""Build the 2-state OrthoModel from two prepared states and orthogonalize it.

State 0 is the vacuum, state 1 the raw state to be evolved (the unselected warm-up). `gram_schmidt`
fixes the coefficient alpha_10 of Psi_1 = phi_1 + alpha_10 Psi_0 under the Born measure of the
current Psi_1, so the initial state is already orthogonal to the vacuum. Output is a model log with
a single entry, the same format the ortho ITE reads and writes.
"""

import torch
import numpy as np
import copy

import sys
sys.path.insert(0, snakemake.params.module_path)

from model import build_model, OrthoModel
from physics import H
from importance_sampling import (continue_bounded_importance_sample_with_radial,
                                 continue_bounded_importance_sample)
from util import tauint

torch.set_num_threads(1)

ainvsquared = float(snakemake.wildcards.ainvsquared)
seed = int(snakemake.wildcards.seed)
ndof = int(snakemake.wildcards.ndof)
lbd = float(snakemake.wildcards.lbd)
bare_mass = float(snakemake.wildcards.bare_mass)
n_samples = int(snakemake.wildcards.n_samples)
boundary = float(snakemake.wildcards.boundary)

sampling_rwr_sigma = snakemake.params.sampling_rwr_sigma
sampling_rwr_sweeps = snakemake.params.sampling_rwr_sweeps
sampling_sigma_radial = snakemake.params.sampling_sigma_radial
sampling_trajs_equilibrate = snakemake.params.sampling_trajs_equilibrate

mdl_str = snakemake.wildcards.model_layout
sampling_shape = (n_samples, ndof)

torch.manual_seed(seed)

om = OrthoModel.new(2, build_model, mdl_str, ndof,
                    activation=snakemake.params.activation, envelope=snakemake.params.envelope)

vacuum = torch.load(snakemake.input[0], weights_only=True)
raw = torch.load(snakemake.input[1], weights_only=True)

om.models[0].load_state_dict(copy.deepcopy(vacuum))
om.models[1].load_state_dict(copy.deepcopy(raw))


def restart_MCMC():
    p = lambda x: torch.abs(om(x))**2
    # Coldstart: fine proposals and many sweeps, so that no probability-zero configuration
    # survives into the measurement.
    sample_space = torch.zeros(*sampling_shape, dtype=torch.double)
    sample_space, probability, ar = continue_bounded_importance_sample(
            p, sample_space, boundary,
            sampling_rwr_sigma / 8, sampling_rwr_sweeps * 8)

    e_locals = np.zeros(sampling_trajs_equilibrate)
    phi0s = np.zeros(sampling_trajs_equilibrate)
    ars = np.zeros(sampling_trajs_equilibrate)

    for l in range(sampling_trajs_equilibrate):
        sample_space, probability, ar = continue_bounded_importance_sample_with_radial(
                p, sample_space, boundary,
                sampling_rwr_sigma, sampling_sigma_radial, sampling_rwr_sweeps)
        phi0s[l] = sample_space[0, 0].item()
        with torch.no_grad():
            e_locals[l] = H(sample_space[0:1], om, bare_mass, ainvsquared, lbd).item()
        ars[l] = ar.mean()

    return sample_space, probability, phi0s, e_locals, ars


sample_space, probability, phi0s, e_locals, ars = restart_MCMC()
print("sampling from |Psi|^2")
print(f"RWR: restarted AR:{ars.mean(): .2%}, tau_phi0={tauint(phi0s): .2e}, tau_EL={tauint(e_locals): .2e}")

prob_ref = lambda _: 1 / probability / sampling_shape[0]
om.gram_schmidt(sample_space, prob_ref, sm_is_ortho=False)
print("got new coefficients")
print(om.alpha)

model_log = [(0.0, copy.deepcopy(om.state_dict()))]
torch.save(model_log, snakemake.output[0])
