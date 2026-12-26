"""scorer(fm, mean, sd): a trained LiteNoduleNet3D as a fast scoring function, stored 8-bit cubes (n,32,32,32) -> nodule probability.
fm is the evaluation copy made by nets.fused (batch norm folded into the convolutions). score.cpp computes the same float32 network one cube at a time, so that all intermediate values stay in the processor cache.
"""

import ctypes, os, numpy as np, torch

_lib = ctypes.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)), "libscore.so"))
_lib.score_cubes.argtypes = [
    ctypes.c_void_p,
    ctypes.c_int64,
    ctypes.c_void_p,
    ctypes.c_int64,
    ctypes.c_float,
    ctypes.c_float,
    ctypes.c_void_p,
]
_lib.score_floats.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_void_p, ctypes.c_int64, ctypes.c_void_p]
CH, ST = (8, 16, 32, 32, 64, 64), (2, 2, 1, 2, 1)


def supported(fm):
    """True for the 12,994-parameter separable network, the only one score.cpp implements."""
    try:
        b = [(x.a, x.b) for x in fm.blocks]
        return (
            fm.stem[0].out_channels == CH[0]
            and len(b) == 5
            and all(
                a.groups == a.in_channels == CH[i]
                and a.stride == (ST[i],) * 3
                and p.kernel_size == (1, 1, 1)
                and p.out_channels == CH[i + 1]
                for i, (a, p) in enumerate(b)
            )
        )
    except AttributeError:
        return False


def _weights(fm):
    assert supported(fm)
    f = lambda t: t.detach().contiguous().numpy().astype(np.float32).ravel()
    parts = [f(fm.stem[0].weight), f(fm.stem[0].bias)]
    for x in fm.blocks:
        parts += [f(x.a.weight), f(x.a.bias), f(x.b.weight), f(x.b.bias)]
    return np.concatenate(parts + [f(fm.fc.weight), f(fm.fc.bias)])


def logits(fm, x):
    """Outputs (n, 2) of the network before the softmax for normalised float32 cubes, a tensor of shape (n,1,32,32,32)."""
    w = _weights(fm)
    x = x.detach().contiguous()
    assert x.dtype == torch.float32 and x.shape[1:] == (1, 32, 32, 32)
    z = torch.empty(len(x), 2)
    if _lib.score_floats(x.data_ptr(), len(x), w.ctypes.data, len(w), z.data_ptr()):
        raise ValueError("unexpected number of weights")
    return z


def class_probabilities(fm, x):
    return logits(fm, x).softmax(1)


def scorer(fm, mean, sd):
    w = _weights(fm)

    def run(u):
        u = np.ascontiguousarray(u)
        assert u.dtype == np.uint8 and u.shape[1:] == (32, 32, 32)
        z = np.empty((len(u), 2), np.float32)
        if _lib.score_cubes(u.ctypes.data, len(u), w.ctypes.data, len(w), mean, sd, z.ctypes.data):
            raise ValueError("unexpected number of weights")
        z = z.astype(np.float64)
        return (1 / (1 + np.exp(z[:, 0] - z[:, 1]))).astype(np.float32)

    return run
