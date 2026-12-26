"""Networks. Input: (N,1,32,32,32) cubes at 1 mm. Output: two logits (non-nodule, nodule)."""

import copy, torch, torch.nn as nn
from torch.nn.utils.fusion import fuse_conv_bn_eval
from train_kernels.kernel import (
    bn_relu,
    dw_conv,
    first_block,
    first_usable,
)  # torch.relu(bn(x)), a depthwise convolution, and the first layers in one go: faster kernels with the same formulas while training, PyTorch itself otherwise

CHANNELS = (8, 16, 32, 32, 64, 64)  # stem + five blocks, as in the LiteNoduleNet3D conference paper
STRIDES = (2, 2, 1, 2, 1)  # three strided steps, placed where the channel count grows


class SeparableBlock(nn.Module):
    def __init__(s, i, o, st):
        super().__init__()
        s.dw = nn.Conv3d(i, i, 3, st, 1, groups=i, bias=False)
        s.b1 = nn.BatchNorm3d(i)
        s.pw = nn.Conv3d(i, o, 1, bias=False)
        s.b2 = nn.BatchNorm3d(o)

    def forward(s, x):
        return bn_relu(s.b2, s.pw(bn_relu(s.b1, dw_conv(s.dw, x))))


class StandardBlock(nn.Module):
    def __init__(s, i, o, st):
        super().__init__()
        s.c = nn.Conv3d(i, o, 3, st, 1, bias=False)
        s.b = nn.BatchNorm3d(o)

    def forward(s, x):
        return bn_relu(s.b, s.c(x))


class SmallNet(nn.Module):
    """width=1, block=SeparableBlock is LiteNoduleNet3D (12,994 parameters)."""

    def __init__(s, width, block):
        super().__init__()
        c = [v * width for v in CHANNELS]
        s.stem = nn.Sequential(nn.Conv3d(1, c[0], 3, 1, 1, bias=False), nn.BatchNorm3d(c[0]), nn.ReLU())
        s.blocks = nn.Sequential(*[block(c[i], c[i + 1], STRIDES[i]) for i in range(5)])
        s.fc = nn.Linear(c[-1], 2)

    def forward(s, x):
        if not s.training:
            h = s.blocks(s.stem(x))
        elif isinstance(s.blocks[0], SeparableBlock) and first_usable(s.stem[0], s.stem[1], s.blocks[0].dw, x):
            b = s.blocks[0]
            h = s.blocks[1:](bn_relu(b.b2, b.pw(bn_relu(b.b1, first_block(s.stem[0], s.stem[1], b.dw, x)))))
        else:
            h = s.blocks(bn_relu(s.stem[1], s.stem[0](x)))
        return s.fc(h.mean((2, 3, 4)))


class Basic(nn.Module):
    def __init__(s, i, o, st):
        super().__init__()
        s.c1 = nn.Conv3d(i, o, 3, st, 1, bias=False)
        s.b1 = nn.BatchNorm3d(o)
        s.c2 = nn.Conv3d(o, o, 3, 1, 1, bias=False)
        s.b2 = nn.BatchNorm3d(o)
        s.sc = (
            nn.Sequential(nn.Conv3d(i, o, 1, st, bias=False), nn.BatchNorm3d(o)) if st != 1 or i != o else nn.Identity()
        )

    def forward(s, x):
        return torch.relu(s.b2(s.c2(torch.relu(s.b1(s.c1(x))))) + s.sc(x))


class ResNet18_3D(nn.Module):
    """Direct 3D version of ResNet-18 (7^3 stride-2 stem, max-pool, four stages of two basic blocks)."""

    def __init__(s):
        super().__init__()
        s.stem = nn.Sequential(
            nn.Conv3d(1, 64, 7, 2, 3, bias=False), nn.BatchNorm3d(64), nn.ReLU(), nn.MaxPool3d(3, 2, 1)
        )
        L, i = [], 64
        for o, st in ((64, 1), (128, 2), (256, 2), (512, 2)):
            L += [Basic(i, o, st), Basic(o, o, 1)]
            i = o
        s.blocks = nn.Sequential(*L)
        s.fc = nn.Linear(512, 2)

    def forward(s, x):
        return s.fc(s.blocks(s.stem(x)).mean((2, 3, 4)))


ARCH = {
    "lite_x1": lambda: SmallNet(1, SeparableBlock),
    "lite_x2": lambda: SmallNet(2, SeparableBlock),
    "lite_x4": lambda: SmallNet(4, SeparableBlock),
    "standard_x1": lambda: SmallNet(1, StandardBlock),
    "resnet18_3d": ResNet18_3D,
}


def build(name, seed):
    torch.manual_seed(seed)
    return ARCH[name]().to(memory_format=torch.channels_last_3d)


class _FusedSeparable(nn.Module):
    def __init__(s, b):
        super().__init__()
        s.a, s.b = fuse_conv_bn_eval(b.dw, b.b1), fuse_conv_bn_eval(b.pw, b.b2)

    def forward(s, x):
        return torch.relu(s.b(torch.relu(s.a(x))))


class _FusedStandard(nn.Module):
    def __init__(s, b):
        super().__init__()
        s.a = fuse_conv_bn_eval(b.c, b.b)

    def forward(s, x):
        return torch.relu(s.a(x))


def fused(m):
    """Evaluation copy with batch-norm folded into the convolutions: same outputs, faster on CPU. Other architectures are returned unchanged."""
    m = copy.deepcopy(m).eval()
    if not isinstance(m, SmallNet):
        return m
    m.stem = nn.Sequential(fuse_conv_bn_eval(m.stem[0], m.stem[1]), nn.ReLU())
    m.blocks = nn.Sequential(
        *[_FusedSeparable(b) if isinstance(b, SeparableBlock) else _FusedStandard(b) for b in m.blocks]
    )
    return m.to(memory_format=torch.channels_last_3d)


n_params = lambda m: sum(p.numel() for p in m.parameters())
assert n_params(ARCH["lite_x1"]()) == 12994
if __name__ == "__main__":
    print({k: n_params(f()) for k, f in ARCH.items()})
