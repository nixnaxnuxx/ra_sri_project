import os
import pandas as pd
import matplotlib.pyplot as plt

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

SUMMARY_PATH = os.path.join(PROJECT_ROOT, "results", "processed", "arm_payload_summary.csv")
FIGURE_DIR = os.path.join(PROJECT_ROOT, "results", "figures")
TABLE_DIR = os.path.join(PROJECT_ROOT, "paper_outputs", "tables")

#adding baseline
E_EE_REF = 0.02
EPSILON = 1e-8

def main():
    print("Running plot_payload_results.py")
    print("SUMMARY_PATH:", SUMMARY_PATH)
    print("FIGURE_DIR:", FIGURE_DIR)
    print("TABLE_DIR:", TABLE_DIR)
    
    os.makedirs(FIGURE_DIR, exist_ok=True)
    os.makedirs(TABLE_DIR, exist_ok=True)

    if not os.path.exists(SUMMARY_PATH):
        raise FileNotFoundError(
            f"Could not find summary file:\n{SUMMARY_PATH}\n\n"
            "Run src/run_arm_payload_experiment.py first and make sure it finishes successfully."
        )

    df = pd.read_csv(SUMMARY_PATH)
    
    #for baseline
    df["E_ee_norm"] = df["E_ee"] / (df["E_ee"] + E_EE_REF + EPSILON)
    df["R_track"] = 1.0 - df["E_ee_norm"]

    grouped = df.groupby("payload_level").agg(
        mean_ra_sri=("RA_SRI", "mean"),
        std_ra_sri=("RA_SRI", "std"),
        mean_r_track=("R_track", "mean"),
        std_r_track=("R_track", "std"),
        mean_ee=("E_ee", "mean"),
        std_ee=("E_ee", "std"),
        mean_energy=("E_energy", "mean"),
        std_energy=("E_energy", "std"),
    ).reset_index()

    baseline = grouped.iloc[0]
    
    grouped["ra_sri_change_pct"] = (
        (grouped["mean_ra_sri"] - baseline["mean_ra_sri"])
        / baseline["mean_ra_sri"]
    ) * 100
    
    grouped["energy_change_pct"] = (
        (grouped["mean_energy"] - baseline["mean_energy"])
        / baseline["mean_energy"]
    ) * 100
    
    grouped["tracking_error_change_pct"] = (
        (grouped["mean_ee"] - baseline["mean_ee"])
        / baseline["mean_ee"]
    ) * 100

    # Plot RA-SRI
    plt.figure()
    plt.errorbar(
        grouped["payload_level"] * 100,
        grouped["mean_ra_sri"],
        yerr=grouped["std_ra_sri"],
        marker="o",
        capsize=4,
    )
    plt.xlabel("Payload increase (%)")
    plt.ylabel("RA-SRI")
    plt.title("RA-SRI under Payload Perturbation")
    plt.grid(True)
    plt.savefig(os.path.join(FIGURE_DIR, "ra_sri_vs_payload.png"), dpi=300, bbox_inches="tight")
    plt.close()

    # Plot tracking error
    plt.figure()
    plt.errorbar(
        grouped["payload_level"] * 100,
        grouped["mean_ee"],
        yerr=grouped["std_ee"],
        marker="o",
        capsize=4,
    )
    plt.xlabel("Payload increase (%)")
    plt.ylabel("Mean End-Effector Error (m)")
    plt.title("Tracking Error under Payload Perturbation")
    plt.grid(True)
    plt.savefig(os.path.join(FIGURE_DIR, "tracking_error_vs_payload.png"), dpi=300, bbox_inches="tight")
    plt.close()

    # Plot energy
    plt.figure()
    plt.errorbar(
        grouped["payload_level"] * 100,
        grouped["mean_energy"],
        yerr=grouped["std_energy"],
        marker="o",
        capsize=4,
    )
    plt.xlabel("Payload increase (%)")
    plt.ylabel("Energy Proxy")
    plt.title("Energy Proxy under Payload Perturbation")
    plt.grid(True)
    plt.savefig(os.path.join(FIGURE_DIR, "energy_vs_payload.png"), dpi=300, bbox_inches="tight")
    plt.close()
    
    # Plot RA-SRI vs tracking-only baseline
    plt.figure()
    plt.errorbar(
        grouped["payload_level"] * 100,
        grouped["mean_ra_sri"],
        yerr=grouped["std_ra_sri"],
        marker="o",
        capsize=4,
        label="RA-SRI",
    )
    
    plt.errorbar(
        grouped["payload_level"] * 100,
        grouped["mean_r_track"],
        yerr=grouped["std_r_track"],
        marker="s",
        capsize=4,
        label="Tracking-only reliability",
    )
    
    plt.xlabel("Payload increase (%)")
    plt.ylabel("Reliability Score")
    plt.title("RA-SRI vs Tracking-Only Reliability under Payload Perturbation")
    plt.ylim(0, 1.05)
    plt.grid(True)
    plt.legend()
    plt.savefig(
        os.path.join(FIGURE_DIR, "ra_sri_vs_tracking_baseline_payload.png"),
        dpi=300,
        bbox_inches="tight",
    )
    plt.close()

    # Zoomed RA-SRI plot
    plt.figure()
    plt.errorbar(
        grouped["payload_level"] * 100,
        grouped["mean_ra_sri"],
        yerr=grouped["std_ra_sri"],
        marker="o",
        capsize=4,
    )
    plt.xlabel("Payload increase (%)")
    plt.ylabel("RA-SRI")
    plt.title("Zoomed RA-SRI under Payload Perturbation")
    plt.ylim(
        grouped["mean_ra_sri"].min() - 0.003,
        grouped["mean_ra_sri"].max() + 0.003,
    )
    plt.grid(True)
    
    zoom_path = os.path.join(FIGURE_DIR, "ra_sri_vs_payload_zoomed.png")
    plt.savefig(zoom_path, dpi=300, bbox_inches="tight")
    plt.close()
    
    print("Saved zoomed RA-SRI figure:", zoom_path)
    
    os.makedirs(TABLE_DIR, exist_ok=True)
    table_path = os.path.join(TABLE_DIR, "payload_result_table.csv")
    grouped.to_csv(table_path, index=False)

    print(grouped)
    print(f"Saved figures to {FIGURE_DIR}")
    print(f"Saved table to {table_path}")


if __name__ == "__main__":
    main()