"""Three C++ kernels that replace slow PyTorch 2.15 CPU code while training on channels-last float32 cubes. Same formulas, checked against double precision by test_kernel.py.
bn_relu(bn, x)  = torch.relu(bn(x))   (batch norm and ReLU took half of each training step of the small network)
dw_conv(conv, x) = conv(x) for a depthwise 3x3x3 convolution; only its gradient is computed by the kernel (it took most of the other half)
first_block(conv, bn, dw, x) = dw(torch.relu(bn(conv(x)))) for the first layers of LiteNoduleNet3D, computed cube by cube in the processor cache
Any other case (evaluation mode, other data types or layouts, other channel counts) goes to PyTorch."""

import ctypes, os, torch, torch.nn.functional as F

_lib = ctypes.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)), "libbnrelu.so"))
_P, _I, _D = ctypes.c_void_p, ctypes.c_int64, ctypes.c_double
_lib.bnrelu_forward.argtypes = [_P, _P, _I, _I, _P, _P, _D, _P, _P]
_lib.bnrelu_backward.argtypes = [_P, _P, _P, _I, _I, _P, _P, _D, _P, _P, _P, _P, _P, _P]
CL = torch.channels_last_3d


class _BNReLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, eps):
        C = x.shape[1]
        rows = x.numel() // C
        out = torch.empty_like(x, memory_format=CL)
        mean, var = torch.empty(C), torch.empty(C)
        if _lib.bnrelu_forward(
            x.data_ptr(),
            out.data_ptr(),
            rows,
            C,
            weight.data_ptr(),
            bias.data_ptr(),
            eps,
            mean.data_ptr(),
            var.data_ptr(),
        ):
            raise ValueError(f"unsupported shape {tuple(x.shape)}")
        k = weight.double() / (var.double() + eps).sqrt()
        scale, shift = (
            k.float(),
            (bias.double() - mean.double() * k).float(),
        )  # the ReLU mask of the backward pass: x * scale + shift > 0
        ctx.save_for_backward(x, weight, bias, mean, var, scale, shift)
        ctx.eps = eps
        ctx.mark_non_differentiable(mean, var)
        return out, mean, var

    @staticmethod
    def backward(ctx, go, _m, _v):
        x, weight, bias, mean, var, scale, shift = ctx.saved_tensors
        C = x.shape[1]
        go = go.contiguous(memory_format=CL)
        assert go.dtype == torch.float32 and go.shape == x.shape
        gx = torch.empty_like(x, memory_format=CL)
        gw, gb = torch.empty(C), torch.empty(C)
        if _lib.bnrelu_backward(
            go.data_ptr(),
            x.data_ptr(),
            gx.data_ptr(),
            x.numel() // C,
            C,
            weight.data_ptr(),
            bias.data_ptr(),
            ctx.eps,
            mean.data_ptr(),
            var.data_ptr(),
            scale.data_ptr(),
            shift.data_ptr(),
            gw.data_ptr(),
            gb.data_ptr(),
        ):
            raise ValueError(f"unsupported shape {tuple(x.shape)}")
        return gx, gw, gb, None


@torch.no_grad()
def _track(bn, mean, var, n):
    """Running statistics as in PyTorch: exponential average, unbiased variance. n: values per channel."""
    bn.num_batches_tracked.add_(1)
    bn.running_mean.mul_(1 - bn.momentum).add_(mean, alpha=bn.momentum)
    bn.running_var.mul_(1 - bn.momentum).add_(var, alpha=bn.momentum * n / (n - 1))


def usable(bn, x):
    C = x.shape[1]
    return (
        bn.training
        and x.dtype == torch.float32
        and x.is_contiguous(memory_format=CL)
        and (C == 8 or (C % 16 == 0 and C <= 256))
        and x.numel() % 16 == 0
    )


def bn_relu(bn, x):
    if not usable(bn, x):
        return torch.relu(bn(x))
    out, mean, var = _BNReLU.apply(x, bn.weight, bn.bias, bn.eps)
    _track(bn, mean, var, x.numel() // x.shape[1])
    return out


_dw = ctypes.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)), "libdwconv.so"))
_dw.dw3_backward.argtypes = [_P, _P, _P, _P, _P, _I, _I, _P, _P, _I]


class _DWConv(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, stride):
        ctx.save_for_backward(x, weight)
        ctx.stride = stride
        return F.conv3d(x, weight, None, stride, 1, 1, weight.shape[0])

    @staticmethod
    def backward(ctx, gy):
        x, weight = ctx.saved_tensors
        gy = gy.contiguous(memory_format=CL)
        assert gy.dtype == torch.float32
        gx = torch.empty_like(x, memory_format=CL)
        gw = torch.empty(weight.shape)
        w = weight.detach().contiguous()
        I, O = (_I * 3)(*x.shape[2:]), (_I * 3)(*gy.shape[2:])
        if _dw.dw3_backward(
            x.data_ptr(),
            gy.data_ptr(),
            w.data_ptr(),
            gx.data_ptr(),
            gw.data_ptr(),
            x.shape[0],
            x.shape[1],
            I,
            O,
            ctx.stride,
        ):
            raise ValueError(f"unsupported shapes {tuple(x.shape)} -> {tuple(gy.shape)}")
        return gx, gw, None


def dw_usable(c, x):
    C = x.shape[1]
    return (
        c.training
        and x.dtype == torch.float32
        and x.is_contiguous(memory_format=CL)
        and c.groups == C == c.out_channels
        and c.bias is None
        and c.kernel_size == (3, 3, 3)
        and c.padding == (1, 1, 1)
        and c.dilation == (1, 1, 1)
        and c.stride in ((1, 1, 1), (2, 2, 2))
        and (C == 8 or (C % 16 == 0 and C <= 256))
        and x.shape[4] <= 32
    )


def dw_conv(c, x):
    return _DWConv.apply(x, c.weight, c.stride[0]) if dw_usable(c, x) else c(x)


_fb = ctypes.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)), "libfirst_block.so"))
_fb.first_forward.argtypes = [_P] * 5 + [_D, _I] + [_P] * 5
_fb.first_backward.argtypes = [_P] * 5 + [_D, _I] + [_P] * 7
_w = lambda t: t.detach().contiguous()


class _FirstBlock(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, ws, gamma, beta, wd, eps):
        N = x.shape[0]
        y = torch.empty(N, 8 * 32**3)
        out = torch.empty((N, 8, 16, 16, 16), memory_format=CL)
        mean, var, ab = torch.empty(8), torch.empty(8), torch.empty(16)
        a, d = _w(ws), _w(wd)
        if _fb.first_forward(
            x.data_ptr(),
            a.data_ptr(),
            gamma.data_ptr(),
            beta.data_ptr(),
            d.data_ptr(),
            eps,
            N,
            y.data_ptr(),
            out.data_ptr(),
            mean.data_ptr(),
            var.data_ptr(),
            ab.data_ptr(),
        ):
            raise ValueError("unaligned memory or empty batch")
        ctx.save_for_backward(x, y, gamma, wd, mean, var, ab)
        ctx.eps = eps
        ctx.mark_non_differentiable(mean, var)
        return out, mean, var

    @staticmethod
    def backward(ctx, go, _m, _v):
        x, y, gamma, wd, mean, var, ab = ctx.saved_tensors
        go = go.contiguous(memory_format=CL)
        assert go.dtype == torch.float32
        d = _w(wd)
        gs, gd, gg, gb = torch.empty(8, 1, 3, 3, 3), torch.empty(8, 1, 3, 3, 3), torch.empty(8), torch.empty(8)
        _fb.first_backward(
            x.data_ptr(),
            y.data_ptr(),
            go.data_ptr(),
            gamma.data_ptr(),
            d.data_ptr(),
            ctx.eps,
            x.shape[0],
            mean.data_ptr(),
            var.data_ptr(),
            ab.data_ptr(),
            gs.data_ptr(),
            gg.data_ptr(),
            gb.data_ptr(),
            gd.data_ptr(),
        )
        return None, gs, gg, gb, gd, None


def first_usable(conv, bn, dw, x):
    same = (
        lambda c, i, s, g: c.in_channels == i
        and c.out_channels == 8
        and c.groups == g
        and c.stride == (s,) * 3
        and c.kernel_size == (3, 3, 3)
        and c.padding == (1, 1, 1)
        and c.dilation == (1, 1, 1)
        and c.bias is None
    )
    return (
        bn.training
        and x.dtype == torch.float32
        and x.shape[1:] == (1, 32, 32, 32)
        and x.is_contiguous()
        and not x.requires_grad
        and same(conv, 1, 1, 1)
        and same(dw, 8, 2, 8)
    )


def first_block(conv, bn, dw, x):
    out, mean, var = _FirstBlock.apply(x, conv.weight, bn.weight, bn.bias, dw.weight, bn.eps)
    _track(bn, mean, var, x.shape[0] * 32**3)
    return out
