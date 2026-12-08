"""Módulos auxiliares para a poda. Precisa estar importável para carregar os .pt podados
(os scripts em scripts/ já colocam esta pasta no sys.path ao rodar `python scripts/xxx.py`).
"""
from copy import deepcopy

import torch
from torch import nn


def _slice_conv(conv_mod, sl):
    """Mantém só os canais de saída `sl` de um bloco Conv do Ultralytics (conv + BN)."""
    conv, bn = conv_mod.conv, conv_mod.bn
    conv.weight = nn.Parameter(conv.weight.data[sl].clone())
    conv.out_channels = conv.weight.shape[0]
    bn.weight = nn.Parameter(bn.weight.data[sl].clone())
    bn.bias = nn.Parameter(bn.bias.data[sl].clone())
    bn.running_mean = bn.running_mean[sl].clone()
    bn.running_var = bn.running_var[sl].clone()
    bn.num_features = conv.out_channels


class C2fV2(nn.Module):
    """C2f/C3k2 com a conv de entrada dividida em DUAS convs (cv0 e cv1) em vez de uma conv seguida de
    .split(). Matematicamente idêntico ao original, mas o Torch-Pruning consegue rastrear (o split com
    a metade reutilizada pela soma residual do Bottleneck causa IndexError no DepGraph).
    Mesma ideia do exemplo oficial de YOLOv8 do Torch-Pruning."""

    def __init__(self, old):
        super().__init__()
        c = old.c
        self.cv0 = deepcopy(old.cv1)
        self.cv1 = deepcopy(old.cv1)
        _slice_conv(self.cv0, slice(0, c))
        _slice_conv(self.cv1, slice(c, 2 * c))
        self.cv2 = old.cv2
        self.m = old.m
        for k in ("f", "i", "type", "np"):
            if hasattr(old, k):
                setattr(self, k, getattr(old, k))

    def forward(self, x):
        y = [self.cv0(x), self.cv1(x)]
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))
