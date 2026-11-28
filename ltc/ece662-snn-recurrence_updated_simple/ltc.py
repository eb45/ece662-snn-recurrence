"""
Simplified-gate Liquid Time-Constant spiking neuron, adapted from Yin, Corradi & Bohte,
"Accurate online training of dynamical spiking neural networks through
Forward Propagation Through Time" (sFPTT).

Source: https://github.com/byin-cwi/sFPTT  (MIT License, (c) 2022 byin-cwi)
        fptt/fptt_img/snn_sota_LIF4_dvs_gesture_v4.py

What is copied verbatim from the repo
-------------------------------------
  * constants b_j0, gamma, lens
  * gaussian(), ActFun_adp  (the multi-Gaussian surrogate gradient)
  * mem_update_adp()        (membrane + adaptive-threshold update)
  * Membrane and adaptation rates are still computed from input and state
    at every step. Their gating connectivity is simplified below; this is
    a custom variant, not an exact reproduction of the source architecture.

What is adapted
---------------
The two convolutional gates are depthwise (one spatial filter per channel),
with their existing BatchNorm layers retained. Dense gates are elementwise:
    rate = sigmoid(w_input * input + w_state * state + bias)
Each dense gate has three learned coefficients per output neuron. The main
input convolution/linear layers and neuron dynamics are unchanged.

The repo passes an explicit hidden-state tuple `h` into a per-time-step
forward and loops over time outside the model. Here each cell owns its state
(mem, spk, b) and loops over T internally, so it accepts [T, B, ...] input
like the rest of this project. State is cleared by functional.reset_net().
Pooling follows the LTC update to preserve the original LIF control layout.

Per time step, for a conv cell (pool moved after LTC versus the repo):
    conv_x = BN(conv(x_t))
    tau_m   = sigmoid(BN1(conv_tauM(conv_x + mem)))
    tau_adp = sigmoid(BN2(conv_tauAdp(conv_x + b)))
    b   = tau_adp * b + (1 - tau_adp) * spk
    B   = b_j0 + beta * b                    # adaptive threshold
    mem = mem + tau_m * (-mem + conv_x)
    spk = surrogate_step(mem - B);  mem = (1 - spk) * mem
    output = maxpool(spk)  # state remains at the pre-pool resolution
"""

import math

import torch
import torch.nn as nn
from spikingjelly.activation_based import base

###############################################################################
# Verbatim from the repo
###############################################################################

b_j0 = .5  # neural threshold baseline
R_m = 3  # membrane resistance (unused in the repo's update, kept for fidelity)
dt = 1
gamma = .5  # gradient scale
lens = 0.3


def gaussian(x, mu=0., sigma=.5):
    return torch.exp(-((x - mu) ** 2) / (2 * sigma ** 2)) / torch.sqrt(2 * torch.tensor(math.pi)) / sigma


class ActFun_adp(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input):  # input = membrane potential - threshold
        ctx.save_for_backward(input)
        return input.gt(0).float()  # is firing ???

    @staticmethod
    def backward(ctx, grad_output):  # approximate the gradients
        input, = ctx.saved_tensors
        grad_input = grad_output.clone()
        scale = 6.0
        hight = .15
        temp = gaussian(input, mu=0., sigma=lens) * (1. + hight) \
               - gaussian(input, mu=lens, sigma=scale * lens) * hight \
               - gaussian(input, mu=-lens, sigma=scale * lens) * hight
        return grad_input * temp.float() * gamma


act_fun_adp = ActFun_adp.apply


def mem_update_adp(inputs, mem, spike, b, tau_m, tau_adp, dt=1):
    alpha = tau_m

    ro = tau_adp

    beta = 1.8

    b = ro * b + (1 - ro) * spike
    B = b_j0 + beta * b

    d_mem = -mem + inputs
    mem = mem + d_mem * alpha
    inputs_ = mem - B

    spike = act_fun_adp(inputs_)  # act_fun : approximation firing function
    mem = (1 - spike) * mem

    return mem, spike, b


###############################################################################
# Cells (repo's SNN_Conv_cell / SNN_rec_cell, wrapped for [T, B, ...] input)
###############################################################################

class LTCConvCell(base.MemoryModule):
    """Conv -> BN -> LTC neuron -> (MaxPool). Input/output are time-first.

    Neuron state and gating convs live at the pre-pool resolution, matching
    neuron placement in the original LIF control. Only output spikes are pooled.
    """

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3,
                 stride: int = 1, padding: int = 1, pool_size: int = 2):
        super().__init__()
        self.out_channels = out_channels

        self.pooling = nn.MaxPool2d(kernel_size=pool_size, stride=pool_size, padding=0) \
            if pool_size else None

        self.conv1_x = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding)
        self.conv_tauM = nn.Conv2d(out_channels, out_channels, kernel_size=kernel_size, stride=1, padding=padding, groups=out_channels)
        self.conv_tauAdp = nn.Conv2d(out_channels, out_channels, kernel_size=kernel_size, stride=1, padding=padding, groups=out_channels)

        self.sig2 = nn.Sigmoid()
        self.sig3 = nn.Sigmoid()

        self.BN = nn.BatchNorm2d(out_channels)
        self.BN1 = nn.BatchNorm2d(out_channels)
        self.BN2 = nn.BatchNorm2d(out_channels)

        nn.init.xavier_uniform_(self.conv1_x.weight)
        nn.init.xavier_uniform_(self.conv_tauM.weight)
        nn.init.xavier_uniform_(self.conv_tauAdp.weight)
        nn.init.constant_(self.conv1_x.bias, 0)
        nn.init.constant_(self.conv_tauM.bias, 0)
        nn.init.constant_(self.conv_tauAdp.bias, 0)

        # neuron state, created lazily on the first step (shape depends on input)
        self.register_memory("mem", None)
        self.register_memory("spk", None)
        self.register_memory("b", None)

    def _init_state(self, like):
        # Same initial state as SeqModel.init_hidden in the repo:
        # mem ~ U(0,1), spike = 0, adaptation variable b = b_j0.
        # Kept in float32 even under autocast.
        shape = like.shape
        self.mem = torch.empty(shape, device=like.device, dtype=torch.float32).uniform_()
        self.spk = torch.zeros(shape, device=like.device, dtype=torch.float32)
        self.b = torch.full(shape, b_j0, device=like.device, dtype=torch.float32)

    def forward(self, x_seq):
        # x_seq: [T, B, C, H, W]
        out = []
        for t in range(x_seq.shape[0]):
            conv_x = self.BN(self.conv1_x(x_seq[t].float()))
            if self.mem is None:
                self._init_state(conv_x)

            tauM1 = self.sig2(self.BN1(self.conv_tauM(conv_x + self.mem)))
            tauAdp1 = self.sig3(self.BN2(self.conv_tauAdp(conv_x + self.b)))

            self.mem, self.spk, self.b = mem_update_adp(
                conv_x, mem=self.mem, spike=self.spk, b=self.b,
                tau_m=tauM1, tau_adp=tauAdp1)
            output = self.pooling(self.spk) if self.pooling is not None else self.spk
            out.append(output)
        return torch.stack(out, dim=0)


class ElementwiseGate(nn.Module):
    """Independent input/state gate per dense neuron; broadcasts over batch.

    Unit input/state weights and zero bias are starting values, not tuned
    settings. Rates remain in (0, 1) and differentiable through time.
    """

    def __init__(self, size: int):
        super().__init__()
        self.input_weight = nn.Parameter(torch.ones(size))
        self.state_weight = nn.Parameter(torch.ones(size))
        self.bias = nn.Parameter(torch.zeros(size))

    def forward(self, inputs, state):
        return torch.sigmoid(
            self.input_weight * inputs
            + self.state_weight * state
            + self.bias
        )


class LTCDenseCell(base.MemoryModule):
    """Linear -> LTC neuron. Input/output are time-first: [T, B, F] -> [T, B, hidden].

    recurrent=False gives the feed-forward version (what the control arm
    uses). recurrent=True concatenates the cell's previous spikes to its input.
    Both versions use simplified elementwise time-constant gates.
    """

    def __init__(self, in_features: int, hidden_size: int, recurrent: bool = False):
        super().__init__()
        self.hidden_size = hidden_size
        self.recurrent = recurrent

        if recurrent:
            self.layer1_x = nn.Linear(in_features + hidden_size, hidden_size)
        else:
            self.layer1_x = nn.Linear(in_features, hidden_size)
        self.layer1_tauM = ElementwiseGate(hidden_size)
        self.layer1_tauAdp = ElementwiseGate(hidden_size)

        nn.init.xavier_uniform_(self.layer1_x.weight)

        self.register_memory("mem", None)
        self.register_memory("spk", None)
        self.register_memory("b", None)

    def _init_state(self, like):
        shape = (like.shape[0], self.hidden_size)
        self.mem = torch.empty(shape, device=like.device, dtype=torch.float32).uniform_()
        self.spk = torch.zeros(shape, device=like.device, dtype=torch.float32)
        self.b = torch.full(shape, b_j0, device=like.device, dtype=torch.float32)

    def forward(self, x_seq):
        # x_seq: [T, B, F]
        out = []
        for t in range(x_seq.shape[0]):
            x_t = x_seq[t]
            if self.mem is None:
                self._init_state(x_t)

            if self.recurrent:
                dense_x = self.layer1_x(torch.cat((x_t, self.spk.to(x_t.dtype)), dim=-1))
            else:
                dense_x = self.layer1_x(x_t)

            tauM1 = self.layer1_tauM(dense_x, self.mem)
            tauAdp1 = self.layer1_tauAdp(dense_x, self.b)

            self.mem, self.spk, self.b = mem_update_adp(
                dense_x, mem=self.mem, spike=self.spk, b=self.b,
                tau_m=tauM1, tau_adp=tauAdp1)
            out.append(self.spk)
        return torch.stack(out, dim=0)
