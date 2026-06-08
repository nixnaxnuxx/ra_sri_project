import numpy as np


def mean_norm_error(actual: np.ndarray, reference: np.ndarray) -> float:
    """
    Computes mean Euclidean norm error over time.
    actual and reference shape: (T, D)
    """
    actual = np.asarray(actual)
    reference = np.asarray(reference)

    if actual.shape != reference.shape:
        raise ValueError(f"Shape mismatch: actual {actual.shape}, reference {reference.shape}")

    return float(np.mean(np.linalg.norm(actual - reference, axis=1)))


def mean_abs_torque(tau: np.ndarray) -> float:
    """
    Computes mean torque magnitude.
    tau shape: (T, n_joints)
    """
    tau = np.asarray(tau)
    return float(np.mean(np.linalg.norm(tau, axis=1)))


def energy_proxy(tau: np.ndarray, qvel: np.ndarray, dt: float) -> float:
    """
    Computes energy proxy:
        sum |tau * qvel| dt
    """
    tau = np.asarray(tau)
    qvel = np.asarray(qvel)

    if tau.shape != qvel.shape:
        raise ValueError(f"Shape mismatch: tau {tau.shape}, qvel {qvel.shape}")

    power = np.abs(tau * qvel)
    return float(np.sum(power) * dt)