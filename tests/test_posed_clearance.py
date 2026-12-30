"""The pruned posed clearance equals the full one bit for bit (value and box index)."""
import numpy as np

from libero_generator.common import posed as P


def test_pruned_clearance_identical():
    rng = np.random.default_rng(7)
    for it in range(400):
        n = int(rng.integers(9, 120)); C = rng.uniform(-1, 1, (n, 3))
        E = np.array([np.linalg.qr(rng.normal(size=(3, 3)))[0] for _ in range(n)]); H = rng.uniform(0.001, 0.2, (n, 3))
        if it % 3 == 0:                                              # ties
            H[:] = 0.05; C = np.round(C, 1)
        g = np.stack(np.meshgrid(*[np.linspace(-.05, .05, int(rng.integers(1, 12)))] * 3, indexing="ij"), -1).reshape(-1, 3)
        pts = g + rng.uniform(-1, 1, 3)
        C_, E_, H_ = (np.asarray(x) for x in (C, E, H))
        d = np.einsum("pok,ojk->poj", pts[:, None, :] - C_[None], E_)
        dist = np.linalg.norm(np.maximum(np.abs(d) - H_[None], 0.0), axis=2)
        i = np.unravel_index(int(np.argmin(dist)), dist.shape)
        assert P._clearance_pruned(pts, C_, E_, H_) == (float(dist[i]), int(i[1]))
