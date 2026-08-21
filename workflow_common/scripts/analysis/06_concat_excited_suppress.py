"""Glues the excited_suppress leg onto the front of the main ITE leg (both read from
../02_01_spectrum_free), so the gap fit sees the excited-state decay before excited_suppress
damps it below what the two-state fit can resolve. No re-run, just concatenation.
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import torch
import numpy as np

es_models = torch.load(snakemake.input.es_models, weights_only=True)
main_models = torch.load(snakemake.input.main_models, weights_only=True)

# Each stage's checkpoint times start back at 0; shift the main leg's times by where
# excited_suppress left off so the concatenated trajectory is one continuous clock.
es_t_stop = float(snakemake.params.es_t_stop)
main_models = [(t + es_t_stop, state_dict) for t, state_dict in main_models]

torch.save(es_models + main_models, snakemake.output.models)

es_energy = np.load(snakemake.input.es_energy)
main_energy = np.load(snakemake.input.main_energy)
np.save(snakemake.output.energy, np.concatenate([es_energy, main_energy], axis=0))

# Sample spaces are indexed the same way as the model checkpoints they were generated from, so
# they concatenate along the same (checkpoint) axis. The main leg's are read as-is from
# ../02_01_spectrum_free -- only the excited_suppress leg needed fresh sample generation.
es_samples = torch.load(snakemake.input.es_samples, weights_only=True)
main_samples = torch.load(snakemake.input.main_samples, weights_only=True)
torch.save(torch.cat([es_samples, main_samples], dim=0), snakemake.output.samples)
