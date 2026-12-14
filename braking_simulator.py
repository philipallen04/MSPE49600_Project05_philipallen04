import numpy as np


def evaluate_braking(beta, *, v0, v1, mu_tire=1.10):
    """Constant-deceleration model at the first axle grip limit."""
    beta, v0, v1, mu = map(float, (beta, v0, v1, mu_tire))
    if not np.all(np.isfinite([beta, v0, v1, mu])):
        raise ValueError("All inputs must be finite.")
    if not (0.45 <= beta <= 0.75 and v0 > v1 > 0):
        raise ValueError("Require 0.45 <= beta <= 0.75; v0 > v1 > 0.")
    if not (0.90 <= mu <= 1.10):
        raise ValueError("Require 0.90 <= mu_tire <= 1.10.")

    g, mass, wheelbase, height = 9.80665, 1500.0, 2.50, 0.50
    static_front = 0.45
    transfer_factor = mu * height / wheelbase
    a_front = mu * g * static_front / (beta - transfer_factor)
    a_rear = mu * g * (1 - static_front) / (
        1 - beta + transfer_factor
    )
    decel = min(a_front, a_rear)
    transfer = mass * decel * height / wheelbase
    front_load = static_front * mass * g + transfer
    rear_load = (1 - static_front) * mass * g - transfer
    if np.isclose(a_front, a_rear, rtol=1e-9, atol=1e-12):
        limiting = "both"
    else:
        limiting = "front" if a_front < a_rear else "rear"

    return {
        "beta": beta, "v0_mps": v0, "v1_mps": v1,
        "mu_tire": mu,
        "distance_m": (v0**2 - v1**2) / (2 * decel),
        "duration_s": (v0 - v1) / decel,
        "decel_mps2": decel,
        "front_load_N": front_load,
        "rear_load_N": rear_load,
        "limiting_axle": limiting,
    }
