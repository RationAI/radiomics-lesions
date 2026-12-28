"""PyTorch port of the Brain-Mets-Seg 3D U-Net (QTIM-Lab, Apache-2.0).

https://github.com/QTIM-Lab/Brain-Mets-Seg: five models trained on 1,546 contrast T1 scans to
segment brain metastases. Input: 1 mm, N4-corrected, skull-stripped, z-scored inside the brain,
128 mm patches. Weights are the released TensorFlow checkpoints saved as model_<i>.npz.
"""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


FILTERS = [32, 64, 128, 256, 320, 320]


class Conv(nn.Module):
    """TensorFlow 'same' convolution, instance norm, leaky ReLU."""

    def __init__(self, inputs, outputs, stride):
        super().__init__()
        self.stride = stride
        self.conv = nn.Conv3d(inputs, outputs, 3, stride, padding=1 if stride == 1 else 0)
        self.norm = nn.InstanceNorm3d(outputs, eps=1e-3, affine=True)

    def forward(self, x):
        if self.stride == 2:  # TensorFlow pads even sizes at the end only
            x = F.pad(x, (0, 1) * 3)
        return F.leaky_relu(self.norm(self.conv(x)), 0.01)


class Block(nn.Module):
    def __init__(self, inputs, outputs, stride=1):
        super().__init__()
        self.conv1, self.conv2 = Conv(inputs, outputs, stride), Conv(outputs, outputs, 1)

    def forward(self, x):
        return self.conv2(self.conv1(x))


class Up(nn.Module):
    def __init__(self, inputs, outputs):
        super().__init__()
        self.transp_conv = nn.ConvTranspose3d(inputs, outputs, 2, 2)
        self.conv_block = Block(2 * outputs, outputs)

    def forward(self, x, skip):
        return self.conv_block(torch.cat([self.transp_conv(x), skip], 1))


class BrainMetsSeg(nn.Module):
    def __init__(self, weights):
        super().__init__()
        f = FILTERS
        self.input_block = Block(1, f[0])
        self.downsamples = nn.ModuleList(Block(f[i], f[i + 1], 2) for i in range(4))
        self.bottleneck = Block(f[4], f[5], 2)
        self.upsamples = nn.ModuleList(Up(f[5 - i], f[4 - i]) for i in range(5))
        self.output_block = nn.ModuleDict({"conv": nn.Conv3d(f[0], 1, 1)})
        names, state = {"kernel": "weight", "gamma": "weight", "beta": "bias", "bias": "bias"}, {}
        with np.load(weights) as file:
            for key in file:
                if "deep_supervision" in key:
                    continue
                *path, leaf = key.removeprefix("model/model/").split("/")
                value = torch.from_numpy(file[key])
                if leaf == "kernel":  # (d, h, w, in, out); transposed: (d, h, w, out, in)
                    value = value.permute(4, 3, 0, 1, 2)
                state[".".join([*path, names[leaf]])] = value.contiguous()
        self.load_state_dict(state)  # strict

    def encode(self, x):
        """Feature maps at stride 1, 2, 4, 8, 16, 32."""
        maps = [self.input_block(x)]
        for block in self.downsamples:
            maps.append(block(maps[-1]))
        return [*maps, self.bottleneck(maps[-1])]

    def forward(self, x):
        maps = self.encode(x)
        out = maps.pop()
        for up in self.upsamples:
            out = up(out, maps.pop())
        return self.output_block["conv"](out)  # logits
