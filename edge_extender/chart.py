"""Sparse derivatives, bending penalty and tangent projection in the surface grid."""

import numpy as np
from scipy import sparse
from scipy.ndimage import gaussian_filter, distance_transform_edt


def unit(a):
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1.0e-9)


class Chart:
    def __init__(self, p, k, s, cell):
        self.cell = cell
        self.mask = m = k | s
        self.unknown = s[m]
        self.radius = distance_transform_edt(~s)[m]
        self.active = self.radius <= 4
        self.coords = p[m].copy()
        ids = np.zeros(m.shape, int)
        ids[m] = np.arange(m.sum())
        n = int(m.sum())
        d = []
        r = []
        G = []
        st = []
        h = []
        z = np.stack(np.nonzero(m), 1)

        def stencil(orders, weights):
            a = np.array([z + o for o in orders])
            valid = np.all((a >= 0) & (a < m.shape), axis=(0, 2))
            a = a[:, valid]
            active = m[a[..., 0], a[..., 1]].all(0)
            a = a[:, active]
            mat = ids[a[..., 0], a[..., 1]].T
            codes = np.arange(len(mat))[:, None] * np.ones((1, len(weights)), int)
            D = sparse.csr_matrix(
                (
                    np.broadcast_to(weights, mat.shape).ravel(),
                    (codes.ravel(), mat.ravel()),
                ),
                (len(mat), n),
            )
            return D, mat

        for offset in [(1, 0), (0, 1)]:
            v = np.array(offset)
            op, t = stencil([(0, 0), v], [-1.0, 1.0])
            d.append(op)
            r.append(t)
            c = t[:, 0]
            rr = t[:, 1]
            g = sparse.csr_matrix(
                (np.ones(len(t) * 2), (np.r_[c, rr], np.tile(np.arange(len(t)), 2))),
                shape=(n, len(t)),
            )
            G.append(sparse.diags(1 / np.maximum(1, g @ np.ones(len(t)))) @ g @ op)
            st.append((c, rr))
            h.append(stencil([-v, (0, 0), v], [1.0, -2.0, 1.0])[0])
        h.append(
            stencil([(0, 0), (0, 1), (1, 0), (1, 1)], [1.0, -1.0, -1.0, 1.0])[0]
            * np.sqrt(2.0)
        )
        H = sparse.vstack(h).tocsr()
        self.H = H.T @ H
        self.D = sparse.vstack(d).tocsr()
        self.idx = np.concatenate(r)
        self.G = G
        self.n = n
        self.z = z
        self.st = st
        self.select = self.unknown
        self.Du = self.D[:, self.select]
        self.Hu = self.H[self.select][:, self.select]

    def smooth(self, t, sigma):
        if sigma <= 0:
            return t
        p = np.zeros((*self.mask.shape, t.shape[1] + 1))
        p[self.mask, :-1] = t
        p[self.mask, -1] = 1.0
        v = gaussian_filter(p, (sigma, sigma, 0))[self.mask]
        return v[:, :-1] / v[:, -1:]

    def start(self):
        q = self.coords.copy()
        q[self.select] = 0
        q[self.select] = sparse.linalg.spsolve(self.Hu, -(self.H @ q)[self.select])
        return q

    def frame(self, q, sigma=0):
        """Orthonormalize the smoothed gradient by closest rotation."""
        a, b = [self.smooth(g @ q, sigma) for g in self.G]
        u, v = unit(a + b), unit(a - b)
        e, f = unit(u + v), unit(u - v)
        return e, f, unit(np.cross(e, f))

    def elastic(self, q, sigma=0.7, mu=0.15, target=0.25, rounds=3):
        d = self.D
        u = self.Du
        A = (u.T @ u + mu * self.Hu + target * sparse.eye(self.select.sum())).tocsc()
        solver = sparse.linalg.splu(A)
        q0 = q.copy()
        for i in range(rounds):
            a, b, n = self.frame(q, sigma)
            desired = np.concatenate(
                [unit(t[c] + t[r]) * self.cell for (c, r), t in zip(self.st, (a, b))]
            )
            rhs = (
                u.T @ (desired - d @ q)
                - mu * (self.H @ q)[self.select]
                + target * (q0 - q)[self.select]
            )
            dxyz = solver.solve(rhs)
            q[self.select] += dxyz
        return q
