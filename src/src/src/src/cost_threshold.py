import numpy as np


def optimal_threshold(y_true, p, c_fn=10.0, c_fp=1.0, grid=None):
    """Minimize C(tau) = c_fn * FN(tau) + c_fp * FP(tau); default predicted if p >= tau."""
    y, p = np.asarray(y_true), np.asarray(p)
    grid = np.linspace(0.01, 0.99, 197) if grid is None else grid

    def cost(t):
        pred = p >= t
        fn = np.sum((~pred) & (y == 1))
        fp = np.sum(pred & (y == 0))
        return c_fn * fn + c_fp * fp

    costs = np.array([cost(t) for t in grid])
    tau_star = float(grid[int(costs.argmin())])
    net_loss_reduction = float(
        (cost(0.5) - costs.min()) / cost(0.5)
    )  # Relative net loss reduction

    return tau_star, net_loss_reduction
