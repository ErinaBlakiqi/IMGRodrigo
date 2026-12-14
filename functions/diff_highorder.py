"""Higher-order finite differences with configurable edge handling.

Drop-in extension of hetsi.diff.fd (same return layout: derivatives stacked on a new last axis).

order : accuracy order of the interior stencil (2, 4, 6, 8 ...) -> 2*(order//2)+1 points.
        order=2 reproduces np.gradient's interior stencil.
edge  : "shifted" - near a boundary keep the SAME number of points, shifting the window inward
                    (one-sided stencil, same formal order, but larger noise gain at the edge).
        "shrink"  - use the widest central stencil that fits; at the outermost voxel fall back to the
                    2-point one-sided difference (what np.gradient does with edge_order=1).
deriv : 1 for gradient, 2 for a direct second derivative (e.g. a direct Laplacian).
"""
import numpy as np
from math import factorial


def _weights(offsets, deriv, h):
    """Finite-difference weights for `deriv`-th derivative at 0 from samples at `offsets` (in voxels)."""
    offsets = np.asarray(offsets, dtype=float)
    n = offsets.size
    A = offsets[None, :] ** np.arange(n)[:, None]       # Vandermonde: row k -> offsets**k
    b = np.zeros(n)
    b[deriv] = factorial(deriv)
    return np.linalg.solve(A, b) / h ** deriv


def _diff_axis(data, h, axis, order=2, deriv=1, edge="shifted"):
    m = max(order // 2, 1)
    n = 2 * m + 1
    x = np.moveaxis(data, axis, 0)
    N = x.shape[0]
    if N < n:
        raise ValueError(f"axis of length {N} is too short for a {n}-point stencil")
    out = np.empty_like(x)
    for i in range(N):
        if edge == "shifted":
            start = min(max(i - m, 0), N - n)
            idx = np.arange(start, start + n)
        elif edge == "shrink":
            mi = min(m, i, N - 1 - i)
            if mi >= 1:
                idx = np.arange(i - mi, i + mi + 1)
            else:                                        # outermost voxel: 2-point one-sided
                idx = np.array([0, 1]) if i == 0 else np.array([N - 2, N - 1])
                if deriv == 2:                           # 2nd derivative needs 3 points
                    idx = np.arange(0, 3) if i == 0 else np.arange(N - 3, N)
        else:
            raise ValueError("edge must be 'shifted' or 'shrink'")
        w = _weights(idx - i, deriv, h)
        out[i] = np.tensordot(w, x[idx], axes=(0, 0))
    return np.moveaxis(out, 0, axis)


def fd(data, spacing, axes, order=2, edge="shifted", deriv=1):
    """Same interface as hetsi.diff.fd, plus order/edge/deriv."""
    d = [_diff_axis(data, spacing[a], a, order, deriv, edge) for a in axes]
    return d[0] if len(axes) == 1 else np.stack(d, axis=-1)


def lapl_direct(data, spacing, axes, order=2, edge="shifted"):
    """Direct Laplacian: sum of second derivatives, instead of applying fd twice."""
    return sum(_diff_axis(data, spacing[a], a, order, 2, edge) for a in axes)
