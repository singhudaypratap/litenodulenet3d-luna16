"""test_kernel.py : the fused kernel and PyTorch's own layers, both against PyTorch in double precision. Fails if the kernel is less accurate than a small multiple of float32 rounding."""

import sys, os, time, torch, torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kernel import bn_relu, usable, dw_conv, dw_usable, first_block, first_usable, CL

torch.set_num_threads(1)
worst = 0


def run(f, bn, x, w):
    x = x.clone(memory_format=torch.preserve_format).requires_grad_(True)
    y = f(bn, x)
    (y * w).sum().backward()
    return dict(
        out=y.detach(),
        grad_x=x.grad,
        grad_weight=bn.weight.grad,
        grad_bias=bn.bias.grad,
        running_mean=bn.running_mean,
        running_var=bn.running_var,
    )


def make(C, dtype, g):
    bn = nn.BatchNorm3d(C)
    bn.weight.data = torch.rand(C, generator=g) + 0.5
    bn.bias.data = torch.randn(C, generator=g) * 0.3
    bn.running_mean.data = torch.randn(C, generator=g)
    bn.running_var.data = torch.rand(C, generator=g) + 0.5
    return bn.to(dtype).train()


native = lambda bn, x: torch.relu(bn(x))
for C, n in ((8, 32), (8, 16), (16, 16), (16, 8), (32, 8), (64, 4), (128, 4)):
    for scale, shift in (
        (1, 0),
        (1e-3, 5.0),
        (30, -4),
    ):  # ordinary values; tiny spread on a large offset (cancellation); large values
        G = lambda: torch.Generator().manual_seed(C * n)
        g = G()
        x = (torch.randn(64, C, n, n, n, generator=torch.Generator().manual_seed(1)) * scale + shift).to(
            memory_format=CL
        )
        w = torch.randn(x.shape, generator=torch.Generator().manual_seed(2)).to(memory_format=CL)
        assert usable(make(C, torch.float32, G()), x)
        ref = run(native, make(C, torch.float64, G()), x.double(), w.double())
        a = run(native, make(C, torch.float32, G()), x, w)
        b = run(bn_relu, make(C, torch.float32, G()), x, w)
        e = {}
        for k in ref:
            s = ref[k].abs().max().clamp_min(1e-30)
            e[k] = (float((a[k].double() - ref[k]).abs().max() / s), float((b[k].double() - ref[k]).abs().max() / s))
        print(
            f"C={C:3d} n={n:2d} scale={scale:g} shift={shift:g}  "
            + "  ".join(f"{k} {u:.0e}/{v:.0e}" for k, (u, v) in e.items())
        )
        worst = max(worst, max(v / max(u, 2e-6) for u, v in e.values()))
plain = lambda c, x: c(x)


def conv(C, s, dtype):
    c = nn.Conv3d(C, C, 3, s, 1, groups=C, bias=False)
    c.weight.data = torch.randn(c.weight.shape, generator=torch.Generator().manual_seed(C))
    return c.to(dtype).train()


def runc(f, c, x, w):
    x = x.clone(memory_format=torch.preserve_format).requires_grad_(True)
    y = f(c, x)
    (y * w).sum().backward()
    return dict(out=y.detach(), grad_x=x.grad, grad_weight=c.weight.grad)


for C, n, s in (
    (8, 32, 2),
    (16, 16, 2),
    (32, 8, 1),
    (32, 8, 2),
    (64, 4, 1),
    (16, 32, 2),
    (8, (9, 12, 32), 2),
    (16, (7, 6, 5), 1),
    (32, (5, 8, 11), 2),
):
    d = (n,) * 3 if isinstance(n, int) else n
    g = torch.Generator().manual_seed(7)
    x = (torch.randn(6 if C > 8 else 64, C, *d, generator=g) + 1).to(memory_format=CL)
    w = torch.randn(conv(C, s, torch.float32)(x).shape, generator=g).to(memory_format=CL)
    assert dw_usable(conv(C, s, torch.float32), x)
    ref = runc(plain, conv(C, s, torch.float64), x.double(), w.double())
    a = runc(plain, conv(C, s, torch.float32), x, w)
    b = runc(dw_conv, conv(C, s, torch.float32), x, w)
    e = {k: tuple(float((q[k].double() - ref[k]).abs().max() / ref[k].abs().max()) for q in (a, b)) for k in ref}
    print(f"depthwise C={C:3d} n={n} stride={s}  " + "  ".join(f"{k} {u:.0e}/{v:.0e}" for k, (u, v) in e.items()))
    worst = max(worst, max(v / max(u, 2e-6) for u, v in e.values()))


def firsts(dtype):
    g = torch.Generator().manual_seed(11)
    c = nn.Conv3d(1, 8, 3, 1, 1, bias=False)
    b = nn.BatchNorm3d(8)
    d = nn.Conv3d(8, 8, 3, 2, 1, groups=8, bias=False)
    c.weight.data = torch.randn(c.weight.shape, generator=g) * 0.3
    d.weight.data = torch.randn(d.weight.shape, generator=g) * 0.3
    b.weight.data = torch.rand(8, generator=g) + 0.5
    b.bias.data = torch.randn(8, generator=g) * 0.3
    return [m.to(dtype).train() for m in (c, b, d)]


def runf(f, L, x, w):
    y = f(*L, x)
    (y * w).sum().backward()
    c, b, d = L
    return dict(
        out=y.detach(),
        grad_conv=c.weight.grad,
        grad_scale=b.weight.grad,
        grad_shift=b.bias.grad,
        grad_depthwise=d.weight.grad,
        running_mean=b.running_mean,
        running_var=b.running_var,
    )


plain3 = lambda c, b, d, x: d(torch.relu(b(c(x))))
for N, scale, shift in ((64, 1, 0), (32, 0.4, -0.6), (5, 3, 2)):
    g = torch.Generator().manual_seed(N)
    x = (torch.randn(N, 1, 32, 32, 32, generator=g) * scale + shift).to(memory_format=CL)
    w = torch.randn(N, 8, 16, 16, 16, generator=g).to(memory_format=CL)
    assert first_usable(*firsts(torch.float32), x)
    ref = runf(plain3, firsts(torch.float64), x.double(), w.double())
    a = runf(plain3, firsts(torch.float32), x, w)
    b = runf(first_block, firsts(torch.float32), x, w)
    e = {k: tuple(float((q[k].double() - ref[k]).abs().max() / ref[k].abs().max()) for q in (a, b)) for k in ref}
    print(
        f"first layers, {N} cubes, input {shift} +- {scale}:  "
        + "  ".join(f"{k} {u:.0e}/{v:.0e}" for k, (u, v) in e.items())
    )
    worst = max(worst, max(v / max(u, 2e-6) for u, v in e.values()))
print(
    "PASS" if worst < 5 else "FAIL", f"largest kernel error relative to max(PyTorch float32 error, 2e-6): {worst:.2f}"
)
for C, n in ((8, 32), (16, 16), (64, 4)):
    g = torch.Generator().manual_seed(0)
    x = torch.randn(64, C, n, n, n, generator=g).to(memory_format=CL)
    w = torch.randn_like(x)
    for name, f in (("PyTorch", native), ("kernel", bn_relu)):
        bn = make(C, torch.float32, torch.Generator().manual_seed(0))
        [run(f, bn, x, w) for _ in range(2)]
        c = time.process_time()
        [run(f, bn, x, w) for _ in range(5)]
        print(f"C={C} n={n} {name}: {(time.process_time() - c) / 5 * 1000:.1f} ms")
for C, n, s in ((8, 32, 2), (16, 16, 2), (32, 8, 1), (64, 4, 1)):
    x = torch.randn(64, C, n, n, n).to(memory_format=CL)
    w = torch.randn_like(conv(C, s, torch.float32)(x))
    for name, f in (("PyTorch", plain), ("kernel", dw_conv)):
        c = conv(C, s, torch.float32)
        [runc(f, c, x, w) for _ in range(2)]
        t = time.process_time()
        [runc(f, c, x, w) for _ in range(5)]
        print(f"depthwise C={C} n={n} stride={s} {name}: {(time.process_time() - t) / 5 * 1000:.1f} ms")
x = torch.randn(64, 1, 32, 32, 32).to(memory_format=CL)
w = torch.randn(64, 8, 16, 16, 16).to(memory_format=CL)
for name, f in (
    ("PyTorch", plain3),
    ("separate kernels", lambda c, b, d, x: dw_conv(d, bn_relu(b, c(x)))),
    ("merged kernel", first_block),
):
    L = firsts(torch.float32)
    [runf(f, L, x, w) for _ in range(2)]
    t = time.process_time()
    [runf(f, L, x, w) for _ in range(5)]
    print(f"first layers, {name}: {(time.process_time() - t) / 5 * 1000:.0f} ms")
sys.exit(worst >= 5)
