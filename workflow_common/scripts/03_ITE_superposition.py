import os

# Shared machine: cap the thread pools before numpy/torch are imported (see CLAUDE.md).
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import torch
import numpy as np
import copy

from types import SimpleNamespace

import sys
sys.path.insert(0, snakemake.params.module_path)

from model import get_params, reshape_params, build_model
from integrator import Euler1
from physics import H, operator_expect, state_norm
from importance_sampling import continue_bounded_importance_sample_with_radial, HMC_step, radial_step, continue_bounded_importance_sample
from diffeq import F_imagt_reweighted
from util import TimingLogger, tauint
from symplectic import LeapFrog

torch.set_num_threads(1)

ainvsquared = float(snakemake.wildcards.ainvsquared)
svd_cut = snakemake.params.svd_cut
regulator = snakemake.params.regulator
seed = int(snakemake.wildcards.seed)
ndof = int(snakemake.wildcards.ndof)
alpha = 0.0
lbd = float(snakemake.wildcards.lbd)
bare_mass = float(snakemake.wildcards.bare_mass)

mdl_str = snakemake.wildcards.model_layout

integrator = Euler1()
save_every_t = snakemake.params.save_every_t

torch.manual_seed(seed)


t_stop = float(snakemake.wildcards.t_stop)
steps = int(snakemake.wildcards.steps)
delta = t_stop / steps
save_every_n = int(save_every_t / delta)
restart_importance_sampling_every_n = int(snakemake.params.restart_importance_sampling_every_t / delta)

n_samples = int(snakemake.wildcards.n_samples)
boundary = float(snakemake.wildcards.boundary)
sampling_shape = (n_samples, ndof)
sampling_hmc_delta = snakemake.params.sampling_hmc_delta
sampling_hmc_steps = snakemake.params.sampling_hmc_steps
sampling_rwr_sigma = snakemake.params.sampling_rwr_sigma
sampling_rwr_sweeps = snakemake.params.sampling_rwr_sweeps
sampling_sigma_radial = snakemake.params.sampling_sigma_radial
sampling_trajs_equilibrate = snakemake.params.sampling_trajs_equilibrate
sampling_trajs_decorr = snakemake.params.sampling_trajs_decorr


def make_submodel():
    return build_model(mdl_str, ndof, activation=snakemake.params.activation,
                       envelope=snakemake.params.envelope)


class SuperpositionModel(torch.nn.Module):
    def __init__(self, factory):
        super().__init__()
        self.alpha1 = torch.nn.Buffer(torch.tensor([1.0], dtype=torch.double))
        self.alpha2 = torch.nn.Buffer(torch.tensor([1.0], dtype=torch.double))
        self.model1 = factory()
        self.model2 = factory()

    def forward(self, features):
        return (self.alpha1 * self.model1(features) + self.alpha2 * self.model2(features)) / np.sqrt(2)

torch.random.manual_seed(seed)
model = SuperpositionModel(make_submodel)

model_log_before1 = torch.load(snakemake.input[0], weights_only=True)
model_log_before2 = torch.load(snakemake.input[1], weights_only=True)
model.model1.load_state_dict(model_log_before1[-1][1])
model.model2.load_state_dict(model_log_before2[-1][1])


updates = []
M_R_log = []
E_L_R_log = []
model_log = []
sample_spaces = []

energies = np.zeros((steps, 1, 3))
energy_subtract = np.zeros(steps)
state_norm_log = np.zeros(steps)
ie_sample = np.zeros((steps, 4))

def sampling_probability():
    # pbornrw: sample the Born distribution p_born = |psi|^2 (with reweighting).
    return lambda x: torch.abs(model(x))**2


def restart_MCMC(ainvsquared, mcmc_method, prob_fn=None):
    p = prob_fn if prob_fn is not None else (lambda x: torch.abs(H(x, model, bare_mass, ainvsquared, lbd, siteparity_alpha=alpha))**2)
    S = lambda x: -torch.log(p(x))
    # Coldstart
    # Need to ensure that no probability-zero configurations are included for HMC
    sample_space = torch.zeros(*sampling_shape, dtype=torch.double)
    sample_space, probability, ar = continue_bounded_importance_sample_with_radial(p, sample_space, boundary, sampling_rwr_sigma / 8, sampling_sigma_radial / 8, sampling_rwr_sweeps * 8)


    e_locals = np.zeros(sampling_trajs_equilibrate)
    phi0s = np.zeros(sampling_trajs_equilibrate)
    ars = np.zeros(sampling_trajs_equilibrate)


    match mcmc_method:
        case "RRW":
            for l in range(sampling_trajs_equilibrate):
                sample_space, probability, ar = continue_bounded_importance_sample_with_radial(p
                                                                                           , sample_space
                                                                                           , boundary
                                                                                           , sampling_rwr_sigma
                                                                                           , sampling_sigma_radial
                                                                                           , sampling_rwr_sweeps)
                phi0s[l] = sample_space[0,0].item()
                with torch.no_grad():
                    e_locals[l] = H(sample_space[0:1], model, bare_mass, ainvsquared, lbd, siteparity_alpha=alpha).item()
                ars[l] = ar.mean()
        case "RWR":
            for l in range(sampling_trajs_equilibrate):
                sample_space, probability, ar = continue_bounded_importance_sample(p
                                                                                           , sample_space
                                                                                           , boundary
                                                                                           , sampling_rwr_sigma
                                                                                           , sampling_rwr_sweeps)
                sample_space, arr = radial_step(p
                                               , sample_space, boundary, sampling_sigma_radial
                                               )
                phi0s[l] = sample_space[0,0].item()
                with torch.no_grad():
                    e_locals[l] = H(sample_space[0:1], model, bare_mass, ainvsquared, lbd, siteparity_alpha=alpha).item()
                ars[l] = ar.mean()

        case "HMCR":
            for l in range(sampling_trajs_equilibrate):
                sample_space, ar = HMC_step(S, sample_space, sampling_hmc_delta, sampling_hmc_steps, LeapFrog(), boundary=boundary)
                sample_space, arr = radial_step(lambda x: torch.abs(H(x, model, bare_mass, ainvsquared, lbd, siteparity_alpha=alpha))**2
                                               , sample_space, boundary, sampling_sigma_radial
                                               )
                phi0s[l] = sample_space[0,0].item()
                with torch.no_grad():
                    e_locals[l] = H(sample_space[0:1], model, bare_mass, ainvsquared, lbd, siteparity_alpha=alpha).item()
                ars[l] = ar

    return sample_space, phi0s, e_locals, ars


def mcmc_traj(sample_space, ainvsquared, mcmc_method, prob_fn=None):
    p = prob_fn if prob_fn is not None else (lambda x: torch.abs(H(x, model, bare_mass, ainvsquared, lbd, siteparity_alpha=alpha))**2)
    S = lambda x: -torch.log(p(x))
    match mcmc_method:
        case "RRW":
            sample_space, probability, ar = continue_bounded_importance_sample_with_radial(p
                                                                                       , sample_space
                                                                                       , boundary
                                                                                       , sampling_rwr_sigma
                                                                                       , sampling_sigma_radial
                                                                                       , sampling_rwr_sweeps)
            return sample_space, probability, ar[1::2].mean(), ar[::2].mean()
        case "RWR":
            sample_space, probability, ar = continue_bounded_importance_sample(p
                                                                                       , sample_space
                                                                                       , boundary
                                                                                       , sampling_rwr_sigma
                                                                                       , sampling_rwr_sweeps)
            sample_space, arr = radial_step(p
                                           , sample_space, boundary, sampling_sigma_radial
                                           )
            return sample_space, probability, ar.mean(), arr
        case "HMCR":
            sample_space, ar = HMC_step(S, sample_space, sampling_hmc_delta, sampling_hmc_steps, LeapFrog(), boundary=boundary)
            sample_space, arr = radial_step(p
                                           , sample_space, boundary, sampling_sigma_radial
                                           )
            with torch.no_grad():
                probability = p(sample_space)
            return sample_space, probability, ar, arr

elmr_store = SimpleNamespace()


tl = TimingLogger(f"ITE {mdl_str}")
# Main ITE: sample the Born distribution p_born = |psi|^2 and reweight M / E_L (pbornrw).
born_prob = sampling_probability()
# Coldstart
sample_space, phi02, e_locals, ars = restart_MCMC(ainvsquared, "HMCR", prob_fn=born_prob)
print(f"HMCR: restarted AR:{ars.mean(): .2%}, tau_phi0={tauint(phi02): .2e}, tau_EL={tauint(e_locals): .2e}")
sample_space, probability, ar, arr = mcmc_traj(sample_space, ainvsquared, "HMCR", prob_fn=born_prob)

sample_space_ref = torch.clone(sample_space)
probability_ref = torch.clone(probability)
prob_ref = lambda _: 1 / probability_ref / sampling_shape[0]

with torch.no_grad():
    norm_ref = state_norm(sample_space_ref, model, prob_ref).item()
    e_subtract = (operator_expect(sample_space_ref, model, lambda sps, psi: H(sps, psi, bare_mass, ainvsquared, lbd), prob_ref)
                               / state_norm(sample_space_ref, model, prob_ref)).item()

with torch.no_grad():
    norm_ref_1 = state_norm(sample_space_ref, model.model1, prob_ref).numpy().real
    norm_ref_2 = state_norm(sample_space_ref, model.model2, prob_ref).numpy().real

model.alpha1.data[:] = np.sqrt((norm_ref_1 + norm_ref_2) / norm_ref_1)
model.alpha2.data[:] = np.sqrt((norm_ref_1 + norm_ref_2) / norm_ref_2)

tl.start()
for i in range(steps):
    with tl.time_section("importance sampling"):
        if i % restart_importance_sampling_every_n == 0 and i != 0:
            sample_space, phi02, e_locals, ars = restart_MCMC(ainvsquared, "HMCR", prob_fn=born_prob)
            print(f"HMCR: restarted AR:{ars.mean(): .2%}, tau_phi0={tauint(phi02): .2e}, tau_EL={tauint(e_locals): .2e}")
        for _ in range(sampling_trajs_decorr):
                sample_space, probability, ar, arr = mcmc_traj(sample_space, ainvsquared, "HMCR", prob_fn=born_prob)
    prob = lambda _: 1 / probability / sampling_shape[0]

    with torch.no_grad():
        norm_here = state_norm(sample_space_ref, model, prob_ref).item()

    e_subtract += snakemake.params.esubtract_dampening * np.log(norm_ref / norm_here)
    state_norm_log[i] = norm_here
    energy_subtract[i] = e_subtract


    params_before = get_params(model)

    with tl.time_section("integration step"):
        e_subtract = float(e_subtract)
        params_after = integrator(params_before, i * delta, delta, F_imagt_reweighted, (model, sample_space, bare_mass, ainvsquared, lbd, alpha, e_subtract, regulator, svd_cut, prob, elmr_store))

    M_R_log = [elmr_store.M_R]
    E_L_R_log = [elmr_store.E_L_R]

    
    for p, pdn in zip(model.parameters(), reshape_params(params_after, model)):
        p.data = pdn
        p.grad = None

    updates.append((params_after - params_before) / delta)

    with torch.no_grad():
        energies[i, 0, 0] = (operator_expect(sample_space, model, lambda sps, psi: H(sps, psi, bare_mass, ainvsquared, lbd), prob)
                               / state_norm(sample_space, model, prob)).detach().to("cpu").numpy()
        energies[i, 0, 1] = (operator_expect(sample_space, model, lambda sps, psi: H(sps, psi, bare_mass, ainvsquared, lbd, siteparity_alpha=alpha), prob)
                               / state_norm(sample_space, model, prob)).detach().to("cpu").numpy()
        energies[i, 0, 2] = (operator_expect(sample_space, model, lambda sps, psi: H(sps, psi, bare_mass, ainvsquared, lbd, siteparity_alpha=alpha, E_subtract=e_subtract), prob)
                               / state_norm(sample_space, model, prob)).detach().to("cpu").numpy()
        e_subtract = energies[i, 0, 1]

    sol = updates[-1]
    ie_sample[i,0] = torch.sum(torch.abs(M_R_log[-1] @ sol + E_L_R_log[-1]))**2 / torch.sum(torch.abs(E_L_R_log[-1]))**2
    ie_sample[i,1] = torch.sum(torch.abs(M_R_log[-1] @ sol + E_L_R_log[-1]))**2
    ie_sample[i,2] = torch.sum(torch.abs(E_L_R_log[-1]))**2
    # <(sum_k theta_dot_k d_k + H)Psi|(sum_k theta_dot_k d_k + H)Psi> / <Psi|Psi>, i.e. Sum_i |r_i|^2 / <Psi|Psi>, r_i already reweighted by sqrt(p(x_i))
    with torch.no_grad():
        ie_sample[i,3] = torch.sum(torch.abs(M_R_log[-1] @ sol + E_L_R_log[-1])**2) / state_norm(sample_space, model, prob)

    print(f"{mdl_str}[{i*delta:2.1f}] {(i+1) / steps * 100:5.1f} % <E>_r = {energies[i, 0, 0]:5.2f} (s); MFE = {ie_sample[i,0]: .3e}      T: {tl.get_formatted_eta(i+1, steps)}    ", end="\n")
    if i % save_every_n == 0:
        model_log.append((i * delta, copy.deepcopy(model.state_dict())))

    if i in (2, steps // 4, steps // 2):
        tl.make_report()

model_log.append((i * delta, copy.deepcopy(model.state_dict())))
tl.make_report()

torch.save(model_log, snakemake.output[0])
np.save(snakemake.output[1], energies)
np.save(snakemake.output[2], ie_sample)
np.save(snakemake.output[3], energy_subtract)
