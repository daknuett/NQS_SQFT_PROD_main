import torch

torch.set_num_threads(1)

# The ITE writes a model log -- a list of (tau, state_dict) checkpoints. The ortho prep wants one
# state, so take the last checkpoint. Nothing is recomputed here.
model_log = torch.load(snakemake.input[0], weights_only=True)

torch.save(model_log[-1][1], snakemake.output[0])
