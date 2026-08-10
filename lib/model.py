import math

import torch
import numpy as np


import torch.nn.functional as F


class ConvModelRe(torch.nn.Module):
    def __init__(self, ndof, nlayer_broad, broad_width,
                 nl=torch.tanh, residual=True, kernel_size=3):
        super().__init__()
        self.residual = residual
        self.nl = nl
        self.kernel_size = kernel_size

        n_deep = nlayer_broad - 2
        if n_deep < 0:
            raise ValueError("need at least 2 broad layers")

        # Note: set padding=0 because we’ll handle circular padding manually
        first_conv = torch.nn.Conv1d(1, broad_width, kernel_size=kernel_size, padding=0, dtype=torch.double)
        last_conv  = torch.nn.Conv1d(broad_width, 1, kernel_size=kernel_size, padding=0, dtype=torch.double)

        self.deep_layers = torch.nn.ModuleList(
            [first_conv]
            + [torch.nn.Conv1d(broad_width, broad_width, kernel_size=kernel_size, padding=0, dtype=torch.double)
               for _ in range(n_deep)]
            + [last_conv]
        )
        self.final_linear = torch.nn.Linear(ndof, 1, dtype=torch.double)

    def periodic_pad(self, x):
        pad = self.kernel_size // 2
        return F.pad(x, (pad, pad), mode="circular")

    def forward(self, features):
        x = features.unsqueeze(1)

        x = self.nl(self.deep_layers[0](self.periodic_pad(x)))
        for dl in self.deep_layers[1:-1]:
            if self.residual:
                x = self.nl(dl(self.periodic_pad(x))) + x
            else:
                x = self.nl(dl(self.periodic_pad(x)))
        x = self.nl(self.deep_layers[-1](self.periodic_pad(x)))
        x = self.final_linear(x.squeeze())
        return x

class ModelConvP(torch.nn.Module):
    def __init__(self, ndof, nlayer_broad, broad_width, nl=torch.tanh, residual=True, kernel_size=3):
        super().__init__()
        self.mr = ConvModelRe(ndof, nlayer_broad, broad_width, nl=nl, residual=residual, kernel_size=kernel_size)
    
    def forward(self, features):
        x = self.mr(features)
        return torch.exp(x).squeeze()

class ModelConvR(torch.nn.Module):
    def __init__(self, ndof, nlayer_broad, broad_width, nl=torch.tanh, residual=True, kernel_size=3):
        super().__init__()
        self.magn = ConvModelRe(ndof, nlayer_broad, broad_width, nl=nl, residual=residual, kernel_size=kernel_size)
        self.phase = ConvModelRe(ndof, nlayer_broad, broad_width, nl=nl, residual=residual, kernel_size=kernel_size)
    
    def forward(self, features):
        x = self.magn(features)
        y = self.phase(features)
        return (torch.exp(x) * torch.cos(y)).squeeze()


class ModelConvREnv(torch.nn.Module):
    """psi = exp(magn(phi) - alpha * sum_i phi_i^2) * cos(phase(phi)) -- the envelope ansatz.

    The two subnets are `ConvModelRe`, unchanged, so this differs from `ModelConvR` by exactly one
    scalar parameter and one term in the forward pass. The radial decay is structural instead of
    something `magn` is the only thing able to supply. `envelope=None` drops the term entirely and
    makes the module bit-identical to `ModelConvR`.

    Ported from the surrogate study (02_I/exploration/arch_variants.py, RESEARCH_LOG Sec. 138),
    where it scored 18/18 on the handover grid with the production `tanh` activation -- i.e. the
    envelope is a substitute for the tanhshrink activation change, not a companion to it.

    The envelope is on the MAGNITUDE only: an "envelope" on the phase net would be a phase term and
    would not touch |psi|.

    PARAMETERIZATION: the stored parameter is `a_env` and alpha = softplus(a_env) > 0. With a raw
    alpha, TDVP is free to drive it negative, which turns the envelope into a GROWING Gaussian
    e^{+|alpha| phi^2} -- an unrecoverable blow-up rather than a merely bad step. Positivity is
    exactly the normalizability requirement that every physical state satisfies and says nothing
    about HOW the state decays; there is no upper bound, and no bound on what the network adds on
    top. d alpha / d a_env = sigmoid(a_env) is nonzero everywhere, so the parameter always receives
    a gradient -- `get_grad` below concatenates p.grad over every parameter and a parameter that
    never gets one would crash the TDVP Jacobian.

    Measured caveat: alpha is NOT identified by the flow. Initialized at 0.1 it settles at
    0.18-0.32; initialized at 0.65 (the matched isotropic value mean(omega_n)/2 = 0.653) it settles
    at 0.39-0.66. Both give clean handovers, so the envelope helps over a wide range of strengths
    rather than converging on a particular one.
    """

    def __init__(self, ndof, nlayer_broad, broad_width, nl=torch.tanh, residual=True,
                 kernel_size=3, envelope=0.1):
        super().__init__()
        self.magn = ConvModelRe(ndof, nlayer_broad, broad_width, nl=nl, residual=residual,
                                kernel_size=kernel_size)
        self.phase = ConvModelRe(ndof, nlayer_broad, broad_width, nl=nl, residual=residual,
                                 kernel_size=kernel_size)
        self.has_envelope = envelope is not None
        if self.has_envelope:
            self.a_env = torch.nn.Parameter(
                torch.tensor([math.log(math.expm1(float(envelope)))], dtype=torch.double))

    def alpha_env(self):
        """The effective envelope rate alpha = softplus(a_env), always > 0."""
        return F.softplus(self.a_env) if self.has_envelope else None

    def log_magn(self, features):
        """log|psi| up to the cos() factor."""
        m = self.magn(features)
        if not self.has_envelope:
            return m
        # ConvModelRe returns (N, 1) while the sum is (N,); without the reshape they broadcast
        # into an (N, N) matrix instead of subtracting elementwise.
        return m - self.alpha_env() * (features ** 2).sum(dim=-1).reshape(m.shape)

    def forward(self, features):
        return (torch.exp(self.log_magn(features))
                * torch.cos(self.phase(features))).squeeze()


def get_M(sample_space, model, proj=lambda x: x):
    M = torch.zeros(sample_space.shape[0], get_n_params(model, proj), dtype=sample_space.dtype)
    for i, ni in enumerate(sample_space):
        for p in model.parameters():
            p.grad = None
        npsi = proj(model(torch.stack([ni])))
        npsi.backward()
        M[i,:] = get_grad(model, proj)

    return M

def get_n_params(model, proj=lambda x:x):
    return sum(np.prod(pi.shape) for pi in proj(model).parameters())
    
def get_param_shapes(model, proj=lambda x:x):
    return [p.shape for p in proj(model).parameters()]

def get_param_offsets(model, proj=lambda x:x):
    return np.concatenate([np.array([0]), np.cumsum(np.array([np.prod(pi.shape) for pi in proj(model).parameters()]))])

def get_grad(model, proj=lambda x:x):
    return torch.concat([p.grad.flatten().detach().clone() for p in proj(model).parameters()])

def get_params(model, proj=lambda x:x):
    return torch.concat([p.data.flatten().detach().clone() for p in proj(model).parameters()])

def reshape_params(params_flat, model, proj=lambda x: x):
    param_shapes = get_param_shapes(model, proj=proj)
    param_offsets = get_param_offsets(model, proj=proj)
    res = []
    for i, si in enumerate(param_shapes):
        pslice = params_flat[param_offsets[i]: param_offsets[i+1]]
        res.append(pslice.reshape(si))
    return res


def update_params(model, thetadot, h, proj=lambda x:x):
    params_reshaped = reshape_params(thetadot, model, proj=proj)
    for pi, dpi in zip(proj(model).parameters(), params_reshaped):
        pi.data += h * dpi


#: Ansatz modifiers that may be appended to a model string. "E" is the learnable Gaussian envelope
#: (`ModelConvREnv`); "" is the plain ansatz. The modifier is NOT a codomain -- C8R4E still has a
#: real codomain -- so it is carried in its own slot rather than folded into the codomain letter.
MODEL_MODIFIERS = ("E",)


def decode_model_string(model_descr: str):
    """"C8R4" -> (("convolution", "R", ""), (8, 4));  "C8R4E" -> (("convolution", "R", "E"), (8, 4)).

    The grammar is C<deep><codomain><broad>[<modifier>]:
      C           convolutional architecture (the only supported type)
      <deep>      nlayer_broad, the number of broad conv layers
      <codomain>  P = positive (exp), R = real (exp * cos)
      <broad>     broad_width, the channel count
      <modifier>  optional ansatz modifier, see MODEL_MODIFIERS
    """
    if model_descr.startswith("C"):
        model_type = "convolution"
    else:
        raise ValueError("model type must be 'C'")

    model_modifier = ""
    for m in MODEL_MODIFIERS:
        if model_descr.endswith(m):
            model_modifier = m
            model_descr = model_descr[:-len(m)]
            break

    if model_type == "convolution":
        if "P" in model_descr:
            model_codomain = "P"
        elif "R" in model_descr:
            model_codomain = "R"
        else:
            raise ValueError("expected model description to contain 'P' or 'R'")
        deep, broad = model_descr[1:].split(model_codomain)

    deep = int(deep)
    broad = int(broad)
    return (model_type, model_codomain, model_modifier), (deep, broad)


model_class_dict = {
        ("convolution", "P", ""): ModelConvP
        , ("convolution", "R", ""): ModelConvR
        , ("convolution", "R", "E"): ModelConvREnv
}


def build_model(model_layout, ndof, activation="tanh", envelope=0.1):
    """Instantiate the ansatz named by `model_layout` (a model string, e.g. "C8R4" or "C8R4E").

    Single construction site for every stage of every workflow. It matters that all of them agree:
    checkpoints are state_dicts, so loading one built with a different activation or a different
    ansatz can succeed silently and evaluate a different function.

    `envelope` is passed only to the modifiers that accept it, so the plain ansaetze keep their
    original signatures.
    """
    model_description, layout = decode_model_string(model_layout)
    model_class = model_class_dict[model_description]

    kwargs = {"nl": getattr(torch.nn.functional, activation)}
    if model_description[2] == "E":
        kwargs["envelope"] = envelope
    return model_class(ndof, *layout, **kwargs)
