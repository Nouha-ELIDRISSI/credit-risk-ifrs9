import numpy as np
from scipy.stats import ks_2samp


def calculate_psi(expected, actual, num_buckets=10) -> float:
    """Compute Population Stability Index (PSI) between reference and current distributions."""
    limits = np.percentile(expected, np.linspace(0, 100, num_buckets + 1))
    limits[0] -= 1e-5
    limits[-1] += 1e-5

    e_pct = np.histogram(expected, bins=limits)[0] / len(expected)
    a_pct = np.histogram(actual, bins=limits)[0] / len(actual)

    # Avoid log(0) and division by zero
    e_pct = np.where(e_pct == 0, 1e-4, e_pct)
    a_pct = np.where(a_pct == 0, 1e-4, a_pct)

    return float(np.sum((a_pct - e_pct) * np.log(a_pct / e_pct)))


def drift_report(ref, cur, psi_amber=0.10, psi_red=0.25, alpha=0.01) -> dict:
    psi = calculate_psi(ref, cur)
    ks_stat, ks_p = ks_2samp(ref, cur)
    zone = (
        "green"
        if psi < psi_amber
        else ("amber" if psi <= psi_red else "red")
    )

    return {
        "psi": psi,
        "zone": zone,
        "ks_stat": float(ks_stat),
        "ks_reject_H0": bool(ks_p < alpha),
    }
