import torch
import numpy as np
import copy

from types import SimpleNamespace

import sys
sys.path.insert(0, snakemake.params.module_path)

from model import get_params, reshape_params, build_model, OrthoModel
from integrator import Euler1
from physics import H, operator_expect, state_norm
from diffeq import F_imagt_reweighted
from util import TimingLogger

torch.set_num_threads(1)

ainvsquared = float(snakemake.wildcards.ainvsquared)
svd_cut = snakemake.params.svd_cut
regulator = snakemake.params.regulator
seed = int(snakemake.wildcards.seed)
ndof = int(snakemake.wildcards.ndof)
# The ortho ITE runs at the physical Hamiltonian: the orthogonality constraint replaces the
# site-parity selector, so there is no alpha here.
alpha = 0.0
lbd = float(snakemake.wildcards.lbd)
bare_mass = float(snakemake.wildcards.bare_mass)

mdl_str = snakemake.wildcards.model_layout

integrator = Euler1()
save_every_t = snakemake.params.save_every_t

t_stop = float(snakemake.wildcards.t_stop)
steps = int(snakemake.wildcards.steps)
delta = t_stop / steps
save_every_n = int(save_every_t / delta)

n_samples = int(snakemake.wildcards.n_samples)
n_ortho_samples = snakemake.params.n_ortho_samples
boundary = float(snakemake.wildcards.boundary)

retrain_every = int(snakemake.wildcards.retrain_every)
retrain_lr = float(snakemake.wildcards.retrain_lr)
retrain_steps = int(snakemake.wildcards.retrain_steps)
retrain_start = float(snakemake.wildcards.retrain_start)

sampling_shape = (n_samples, ndof)

torch.manual_seed(seed)
prepared = torch.load(snakemake.input[0], weights_only=True)
# However many states the prepared ortho model has: alpha is (N, N). Only the highest is evolved.
N = prepared[-1][1]["alpha"].shape[0]
om = OrthoModel.new(N, build_model, mdl_str, ndof,
                    activation=snakemake.params.activation, envelope=snakemake.params.envelope)
om.load_state_dict(copy.deepcopy(prepared[-1][1]))


tl = TimingLogger(f"OITE {mdl_str}")


retrain_norm_penalty = snakemake.params.retrain_norm_penalty
retrain_norm_mode = snakemake.params.retrain_norm_mode


def loss_terms(sample_space, sample_prob, psi_new, psi_target, norm_ref_fixed):
    # The two re-fit costs, returned separately so the caller can balance them. Both live on the same
    # samples. shape: unweighted Born L2 towards the orthogonalized target. norm_raw: the flat-norm-fixing
    # term, two variants (retrain_norm_mode):
    #   "target"    -- pin psi_new's flat norm to the target's own CURRENT flat norm on sample_space.
    #                  Self-referential, no anchor: follows any drift instead of opposing it.
    #   "reference" -- pin psi_new's flat norm to a FIXED reference norm (the initial |Psi|^2 on the same
    #                  |phi_0|^2 measure). A restoring force towards the starting amplitude.
    shape = (torch.abs(psi_new(sample_space) - psi_target(sample_space))**2).sum()
    n_new = state_norm(sample_space, psi_new, sample_prob).real
    if retrain_norm_mode == "reference":
        n_target = norm_ref_fixed
    else:
        with torch.no_grad():
            n_target = state_norm(sample_space, psi_target, sample_prob).real
    return shape, (n_new / n_target - 1.0)**2


pool = torch.load(snakemake.input[1], weights_only=True)
vac_samples = pool["samples"].reshape(-1, ndof)
vac_probability = pool["probability"].reshape(-1)
acceptance_rates = pool["acceptance_rates"].numpy()

sample_space_ref, probability_ref = pool["samples"][-1], pool["probability"][-1]
prob_ref = lambda _: 1 / probability_ref / probability_ref.shape[0]

ortho_space = vac_samples[:n_ortho_samples]
ortho_probability = vac_probability[:n_ortho_samples]
if n_ortho_samples > 0:
    if ortho_space.shape[0] < n_ortho_samples:
        raise ValueError(f"pool holds {vac_samples.shape[0]} samples, need {n_ortho_samples}")
    print(f"orthogonalization sample space: {n_ortho_samples} frozen + {n_samples} per step")


def ortho_sample(sample_space, probability):
    if n_ortho_samples == 0:
        return sample_space, lambda _: 1 / probability / sample_space.shape[0]
    space = torch.cat([ortho_space, sample_space])
    p_all = torch.cat([ortho_probability, probability])
    return space, lambda _: 1 / p_all / space.shape[0]


gs_space_ref, gs_prob_ref = ortho_sample(sample_space_ref, probability_ref)
om.gram_schmidt(gs_space_ref, gs_prob_ref, sm_is_ortho=False)

norm_ref = np.zeros(om.N)
norm_ref_fixed = np.zeros(om.N)
e_subtracts = np.zeros(om.N)
with torch.no_grad():
    for k, model in enumerate([*om.submodels(), om]):
        norm_ref[k] = state_norm(sample_space_ref, model, prob_ref).item()
        norm_ref_fixed[k] = state_norm(gs_space_ref, model, gs_prob_ref).item()
        e_subtracts[k] = (operator_expect(sample_space_ref, model, lambda sps, psi: H(sps, psi, bare_mass, ainvsquared, lbd), prob_ref)
                               / state_norm(sample_space_ref, model, prob_ref)).to("cpu").numpy()


updates = []
M_R_log = []
E_L_R_log = []
model_log = []
sample_spaces = []
elmr_store = SimpleNamespace()
energies = np.zeros((steps, om.N, 3))
ie_sample = np.zeros((steps, om.N))
alpha_log = np.zeros((steps, om.N, om.N))

tl.start()
for i in range(steps):
    idx = torch.randint(0, vac_samples.shape[0], (n_samples,))
    sample_space, probability = vac_samples[idx], vac_probability[idx]
    sample_spaces.append(np.copy(sample_space.to("cpu").numpy()))
    prob = lambda _: 1 / probability / sampling_shape[0]
    gs_space, gs_prob = ortho_sample(sample_space, probability)
    for k, model in enumerate([*om.submodels(), om]):
        model.gram_schmidt(gs_space, gs_prob, sm_is_ortho=True)
        if k < om.N - 1:
            continue
        params_before = get_params(model)

        with torch.no_grad():
            norm_here = state_norm(sample_space_ref, model, prob_ref).item()
        e_subtracts[k] += snakemake.params.esubtract_dampening * np.log(norm_ref[k] / norm_here)

        with tl.time_section("integration step"):
            params_after = integrator(params_before, i * delta, delta, F_imagt_reweighted, (model, sample_space, bare_mass, ainvsquared, lbd, alpha, float(e_subtracts[k]), regulator, svd_cut, prob, elmr_store))

        M_R_log = [elmr_store.M_R]
        E_L_R_log = [elmr_store.E_L_R]

        for p, pdn in zip(model.parameters(), reshape_params(params_after, model)):
            p.data = pdn
            p.grad = None

        updates.append((params_after - params_before) / delta)
        sol = updates[-1]
        ie_sample[i,k] = torch.sum(torch.abs(M_R_log[-1] @ sol + E_L_R_log[-1])) / torch.sum(torch.abs(E_L_R_log[-1]))

        with torch.no_grad():
            energies[i, k, 0] = (operator_expect(sample_space, model, lambda sps, psi: H(sps, psi, bare_mass, ainvsquared, lbd), prob)
                                   / state_norm(sample_space, model, prob)).to("cpu").numpy()
            e_subtracts[k] = energies[i, k, 0]

        if k > 0 and i % retrain_every == 0 and i != 0 and i * delta >= retrain_start:
            # Re-fit the evolving network towards its orthogonalized target.
            model_train = copy.deepcopy(model.models[-1])
            opt = torch.optim.Adam(model_train.parameters(), retrain_lr)

            def psi2(mdl, sps):
                with torch.no_grad():
                    return mdl(sps)

            # Balance the two costs to be equal size at the start of this re-fit. The norm penalty is then
            # self-scaling: when alpha is large the shape cost is large and the norm term is matched to it
            # (real purification); when alpha is already ~0 the shape cost is ~0 so the norm term is scaled
            # down with it and cannot reshape phi to hit the norm target -- which is what re-introduced
            # vacuum overlap under a fixed absolute weight.
            with torch.no_grad():
                shape0, norm0 = loss_terms(gs_space, gs_prob, model_train, lambda sps: psi2(model, sps), norm_ref_fixed[k])
                norm_weight = retrain_norm_penalty * shape0 / (norm0 + 1e-12)

            for j in range(retrain_steps):
                shape, norm_raw = loss_terms(gs_space, gs_prob, model_train, lambda sps: psi2(model, sps), norm_ref_fixed[k])
                c = shape + norm_weight * norm_raw
                opt.zero_grad()
                c.backward()
                opt.step()

            for p_old, p_new in zip(model.models[-1].parameters(), model_train.parameters()):
                p_old.data = p_new.data
                p_old.grad = None
            print(f"[{i*delta:2.1f}] {(i+1) / steps * 100:5.1f} % C = {c.item():.3e}")

        model.gram_schmidt(gs_space, gs_prob, sm_is_ortho=True)

    alpha_log[i] = om.alpha.to("cpu").numpy()
    print_energies = ", ".join(f"{ek:5.2f}" for ek in energies[i, :, 0])
    print_alpha = ", ".join(f"{alpha_log[i, -1, j]:.3f}" for j in range(om.N - 1))
    print(f"[{i*delta:2.1f}] {(i+1) / steps * 100:5.1f} % <E>_r = {print_energies} (s); MFE = {ie_sample[i,-1]: .3e}; alpha = {print_alpha}; |Psi|^2 = {norm_here:.3e}   T: {tl.get_formatted_eta(i+1, steps)}   ", end="\n")
    if i % save_every_n == 0:
        model_log.append((i * delta, copy.deepcopy(om.state_dict())))

    if i in (2, steps // 4, steps // 2):
        tl.make_report()

model_log.append((i * delta, copy.deepcopy(om.state_dict())))
tl.make_report()

torch.save(model_log, snakemake.output[0])
np.save(snakemake.output[1], energies)
np.save(snakemake.output[2], ie_sample)
np.save(snakemake.output[3], acceptance_rates)
np.save(snakemake.output[4], np.array(sample_spaces))
np.save(snakemake.output[5], alpha_log)
