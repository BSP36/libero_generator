"""Identified translational plant of the environment's OSC_POSE controller (gripper open, free space).

MIMO ARX(3) per world axis i, inputs cross-coupled, outputs own-axis:
    dx_k[i] = sum_j (B[j] @ a_{k-j})[i] + sum_j C[j][i] * dx_{k-1-j}[i],   j = 0, 1, 2
dx_k = site displacement caused by action k (m/step), a = xyz action (units).
Fitted on free-space excitation runs (smooth random actions, amplitudes 0.3-1.0).
x and z are coupled (z input moves x and vice versa), which is why a per-axis model is not enough.
Inverse poles <= 0.93 (stable).
"""
import numpy as np

B = np.array([[[0.005053, -2e-06, -0.000238], [-2e-06, 0.005676, -4e-06], [-0.000806, -3.8e-05, 0.00596]], [[-0.001435, -3.2e-05, -0.000262], [5e-06, -1.5e-05, -7e-06], [-0.000786, 1.4e-05, -0.001832]], [[-0.00188, 3.5e-05, 0.000421], [9e-06, -0.002387, 1e-05], [0.001669, 3e-05, -0.003413]]])
C = np.array([[0.97622, 0.84095, 1.19868], [-0.16554, -0.06121, -0.28641], [0.06748, -0.0251, 0.03543]])
G_SS = np.linalg.inv(np.eye(3) - np.diag(C.sum(0))) @ B.sum(0)      # steady m/step per action unit
G_SS_INV = np.linalg.inv(G_SS)
B0_INV = np.linalg.inv(B[0])


class InverseFF:
    """Feed-forward actions that make the model's displacement equal the reference displacement v_k."""

    def __init__(self):
        self.a_hist = [np.zeros(3), np.zeros(3)]          # a_{k-1}, a_{k-2}
        self.v_hist = [np.zeros(3), np.zeros(3), np.zeros(3)]

    def step(self, v: np.ndarray) -> np.ndarray:
        rhs = v - B[1] @ self.a_hist[0] - B[2] @ self.a_hist[1] - sum(C[j] * self.v_hist[j] for j in range(3))
        a = B0_INV @ rhs
        self.a_hist = [a, self.a_hist[0]]; self.v_hist = [v, self.v_hist[0], self.v_hist[1]]
        return a
