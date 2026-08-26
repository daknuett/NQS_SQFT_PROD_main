import torch
import copy

import sys
sys.path.insert(0, snakemake.params.module_path)

from model import build_model, OrthoModel

torch.set_num_threads(1)

ndof = int(snakemake.wildcards.ndof)
mdl_str = snakemake.wildcards.model_layout
seed = int(snakemake.wildcards.seed)

n_purify_samples = snakemake.params.n_purify_samples
purify_lr = snakemake.params.purify_lr
purify_steps = snakemake.params.purify_steps

torch.manual_seed(seed)

# The finished leg: a tower whose highest state Psi_{N-1} is the one we want as a plain single state.
ckpt = torch.load(snakemake.input[0], weights_only=True)
N = ckpt[-1][1]["alpha"].shape[0]
om = OrthoModel.new(N, build_model, mdl_str, ndof,
                    activation=snakemake.params.activation, envelope=snakemake.params.envelope)
om.load_state_dict(ckpt[-1][1])

# Many frozen-vacuum samples, so the fit does not see a small-sample artefact.
pool = torch.load(snakemake.input[1], weights_only=True)
space = pool["samples"].reshape(-1, ndof)[:n_purify_samples]
if space.shape[0] < n_purify_samples:
    raise ValueError(f"pool holds {space.shape[0]} samples, need {n_purify_samples}")

# Fit a plain single-state phi to the frozen orthogonalized top state Psi_{N-1}: the ITE re-fit's
# shape cost, run to convergence. No norm term -- for a fixed target the L2 fit already lands on the
# right norm, whereas the ITE's norm-balancing weight blows up on an already-purified (alpha ~ 0) leg.
with torch.no_grad():
    target = om(space).detach()

phi = copy.deepcopy(om.models[-1])
opt = torch.optim.Adam(phi.parameters(), purify_lr)
for j in range(purify_steps):
    c = (torch.abs(phi(space) - target) ** 2).sum()
    opt.zero_grad()
    c.backward()
    opt.step()
    if j % 100 == 0 or j == purify_steps - 1:
        print(f"[{j:5d}] shape = {c.item():.3e}")

torch.save([(0.0, phi.state_dict())], snakemake.output[0])
