import os
import sys
import numpy as np
import pandas as pd
import mujoco

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.metrics import mean_norm_error, mean_abs_torque, energy_proxy
from src.ra_sri import load_ra_sri_config, compute_ra_sri


MODEL_PATH = os.path.join(PROJECT_ROOT, "models", "two_link_arm.xml")
CONFIG_PATH = os.path.join(PROJECT_ROOT, "configs", "ra_sri_weights.yaml")

RAW_DIR = os.path.join(PROJECT_ROOT, "results", "raw")
PROCESSED_DIR = os.path.join(PROJECT_ROOT, "results", "processed")


def inverse_kinematics_2link(x: float, y: float, l1: float = 0.5, l2: float = 0.5) -> np.ndarray:
    """
    Analytical inverse kinematics for planar 2-link arm.
    Returns [q1, q2].
    """
    r2 = x**2 + y**2
    cos_q2 = (r2 - l1**2 - l2**2) / (2 * l1 * l2)
    cos_q2 = np.clip(cos_q2, -1.0, 1.0)

    q2 = np.arccos(cos_q2)
    k1 = l1 + l2 * np.cos(q2)
    k2 = l2 * np.sin(q2)
    q1 = np.arctan2(y, x) - np.arctan2(k2, k1)

    return np.array([q1, q2])


def reference_trajectory(t: float) -> tuple[np.ndarray, np.ndarray]:
    """
    Circular end-effector reference trajectory.
    Returns x_ref and q_ref.
    """
    center = np.array([0.55, 0.0])
    #radius = 0.15
    #omega = 2 * np.pi / 5.0  # one circle every 5 seconds

    radius = 0.22
    omega = 2 * np.pi / 3.0

    x = center[0] + radius * np.cos(omega * t)
    y = center[1] + radius * np.sin(omega * t)

    x_ref = np.array([x, y])
    q_ref = inverse_kinematics_2link(x, y)

    return x_ref, q_ref


def apply_payload_level(model: mujoco.MjModel, payload_level: float):
    """
    Adjusts payload mass.
    payload_level examples:
        0.0, 0.1, 0.2, 0.3, 0.4
    """
    payload_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "ee")

    if payload_body_id < 0:
        raise ValueError("Could not find payload/end-effector body named 'ee'.")

    #base_mass = 0.05
    #model.body_mass[payload_body_id] = base_mass * (1.0 + payload_level)
    
    base_mass = 0.20
    model.body_mass[payload_body_id] = base_mass * (1.0 + 3.0 * payload_level)


def run_single_trial(payload_level: float, trial_id: int, duration: float = 10.0, dt: float = 0.001):
    model = mujoco.MjModel.from_xml_path(MODEL_PATH)
    data = mujoco.MjData(model)

    rng = np.random.default_rng(seed=trial_id)
    
    data.qpos[:2] = np.array([0.0, 0.5]) + rng.normal(0, 0.03, size=2)
    data.qvel[:2] = rng.normal(0, 0.02, size=2)
    
    mujoco.mj_forward(model, data)

    # Set timestep
    model.opt.timestep = dt

    # Apply payload perturbation
    apply_payload_level(model, payload_level)

    # Controller gains
    kp = np.array([25.0, 20.0])
    kd = np.array([2.0, 1.5])

    n_steps = int(duration / dt)

    records = []

    for step in range(n_steps):
        t = step * dt

        x_ref, q_ref = reference_trajectory(t)

        q = data.qpos[:2].copy()
        qvel = data.qvel[:2].copy()

        # PD control
        tau = kp * (q_ref - q) - kd * qvel

        # Torque clipping
        #tau = np.clip(tau, -5.0, 5.0)
        tau = np.clip(tau, -2.0, 2.0)

        data.ctrl[:] = tau

        mujoco.mj_step(model, data)

        site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "end_effector")
        ee_pos_3d = data.site_xpos[site_id].copy()
        x_ee = ee_pos_3d[:2]

        records.append({
            "time": t,
            "payload_level": payload_level,
            "trial_id": trial_id,
            "q1": q[0],
            "q2": q[1],
            "dq1": qvel[0],
            "dq2": qvel[1],
            "tau1": tau[0],
            "tau2": tau[1],
            "qref1": q_ref[0],
            "qref2": q_ref[1],
            "xee": x_ee[0],
            "yee": x_ee[1],
            "xref": x_ref[0],
            "yref": x_ref[1],
        })

    df = pd.DataFrame(records)

    raw_filename = f"arm_payload_{int(payload_level*100)}_trial_{trial_id}.csv"
    raw_path = os.path.join(RAW_DIR, raw_filename)
    df.to_csv(raw_path, index=False)

    # Compute metrics
    actual_ee = df[["xee", "yee"]].values
    ref_ee = df[["xref", "yref"]].values

    actual_q = df[["q1", "q2"]].values
    ref_q = df[["qref1", "qref2"]].values

    tau_arr = df[["tau1", "tau2"]].values
    qvel_arr = df[["dq1", "dq2"]].values

    errors = {
        "E_ee": mean_norm_error(actual_ee, ref_ee),
        "E_q": mean_norm_error(actual_q, ref_q),
        "E_tau": mean_abs_torque(tau_arr),
        "E_energy": energy_proxy(tau_arr, qvel_arr, dt),
    }

    config = load_ra_sri_config(CONFIG_PATH)
    result = compute_ra_sri(errors, config)

    summary = {
        "payload_level": payload_level,
        "trial_id": trial_id,
        **errors,
        "L_gap": result["L_gap"],
        "RA_SRI": result["RA_SRI"],
    }

    return summary


def main():
    os.makedirs(RAW_DIR, exist_ok=True)
    os.makedirs(PROCESSED_DIR, exist_ok=True)

    payload_levels = [0.0, 0.1, 0.2, 0.3, 0.4]
    n_trials = 10

    summaries = []

    for payload_level in payload_levels:
        for trial_id in range(n_trials):
            print(f"Running payload={payload_level}, trial={trial_id}")
            summary = run_single_trial(payload_level, trial_id)
            summaries.append(summary)

    summary_df = pd.DataFrame(summaries)
    summary_path = os.path.join(PROCESSED_DIR, "arm_payload_summary.csv")
    summary_df.to_csv(summary_path, index=False)

    print(f"\nSaved summary to {summary_path}")
    print(summary_df.groupby("payload_level")[["E_ee", "E_q", "E_tau", "E_energy", "RA_SRI"]].mean())


if __name__ == "__main__":
    main()