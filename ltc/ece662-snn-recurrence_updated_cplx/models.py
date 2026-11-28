"""
Feed-forward spiking CNN control for DVS128 Gesture, using Liquid Time-Constant
(LTC) spiking neurons from the sFPTT paper (see ltc.py).

5 LTC conv blocks (conv -> BN -> LTC neuron -> maxpool), then a feed-forward
LTC MLP head with a voting layer. There are no explicit recurrent spike connections between layers. LTC cells
retain membrane and adaptive-threshold state with state-dependent gates.

Input:  [T, B, 2, 128, 128]  (time first)
Output: [T, B, num_classes]  (spikes per time step; average over T for the
        firing rate used by the loss and for the prediction)

Differences from the previous LIF version:
  * neuron: LIFNode(tau=2, ATan surrogate) -> LTC neuron with its own
    surrogate gradient (ltc.py). There is no `tau` argument any more.
  * max-pool stays AFTER the neuron, matching the original LIF control.
    Neuron resolutions are (128, 64, 32, 16, 8).
  * BatchNorm is a per-time-step nn.BatchNorm2d (as in the repo).
"""

import torch.nn as nn
from spikingjelly.activation_based import functional, layer

from ltc import LTCConvCell, LTCDenseCell


class CSNN(nn.Module):
    def __init__(self, channels: int = 128, num_blocks: int = 5, num_classes: int = 11,
                 voting: int = 10, in_channels: int = 2, input_size: int = 128,
                 hidden: int = 512, dropout: float = 0.5):
        super().__init__()
        self.channels = channels
        self.num_blocks = num_blocks
        self.num_classes = num_classes
        self.voting = voting
        self.input_size = input_size
        self.hidden = hidden

        conv = []
        c_in = in_channels
        for _ in range(num_blocks):
            conv.append(LTCConvCell(c_in, channels, kernel_size=3, padding=1, pool_size=2))
            c_in = channels
        self.conv_stack = nn.Sequential(*conv)

        final_size = input_size // (2 ** num_blocks)  # 128 / 32 = 4
        self.head = nn.Sequential(
            layer.Flatten(),
            layer.Dropout(dropout),
            LTCDenseCell(channels * final_size * final_size, hidden),
            layer.Dropout(dropout),
            LTCDenseCell(hidden, num_classes * voting),
            layer.VotingLayer(voting),
        )

        functional.set_step_mode(self, "m")

    def forward(self, x):
        # x: [T, B, C, H, W]
        return self.head(self.conv_stack(x))

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def num_neurons(self) -> int:
        """Spiking neurons per time step. Use this to match neuron counts across arms.

        The pool comes after the neuron; count each block at its input
        spatial resolution, then halve the size for the next block. The LTC gating convs/linears are not neurons and are not counted
        (they are in num_params()).
        """
        total, size = 0, self.input_size
        for _ in range(self.num_blocks):
            total += self.channels * size * size
            size //= 2
        total += self.hidden                      # hidden spiking layer
        total += self.num_classes * self.voting   # output spiking layer
        return total
