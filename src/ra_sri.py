import yaml


def load_ra_sri_config(config_path: str) -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def normalize_error(error_value: float, reference_value: float, epsilon: float = 1e-8) -> float:
    """
    Normalizes an error into [0, 1).

    Formula:
        E_hat = E / (E + E_ref + epsilon)
    """
    return error_value / (error_value + reference_value + epsilon)


def compute_ra_sri(errors: dict, config: dict) -> dict:
    """
    Computes RA-SRI from a dictionary of raw errors.

    errors example:
        {
            "E_ee": 0.03,
            "E_q": 0.08,
            "E_tau": 1.2,
            "E_energy": 1.5
        }
    """
    weights = config["weights"]
    references = config["reference"]
    epsilon = float(config.get("epsilon", 1e-8))
    kappa = float(config.get("kappa", 1.0))

    normalized = {}
    gap_loss = 0.0

    for key, value in errors.items():
        if key not in weights:
            continue

        e_ref = float(references[key])
        w = float(weights[key])

        e_hat = normalize_error(float(value), e_ref, epsilon)
        normalized[key] = e_hat
        gap_loss += w * e_hat

    ra_sri = 1.0 - (gap_loss / (gap_loss + kappa))

    return {
        "RA_SRI": ra_sri,
        "L_gap": gap_loss,
        "normalized_errors": normalized,
    }