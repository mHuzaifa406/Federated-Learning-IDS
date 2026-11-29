"""Generate paper-ready tables and figures from the verified Phase 9 binary runs.

Run from the repository root:
    python -m scripts.generate_paper_results

Outputs are written to results/paper_results/. The script does not train models,
change checkpoints, alter the calibration, or tune any threshold.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = RESULTS / "paper_results"

FILES = {
    "test_c07_nodef": "binary_test_phase9_nodef_s57/binary_independent_test_metrics.json",
    "test_c07_cctrt": "binary_test_phase9_cctrt_s57/binary_independent_test_metrics.json",
    "test_c05_nodef": "binary_test_phase9_client05_nodef_s58/binary_independent_test_metrics.json",
    "test_c05_cctrt": "binary_test_phase9_client05_cctrt_s58/binary_independent_test_metrics.json",
    "clean_s58_summary": "binary_cctrt_eval_clean_s58/calibrated_detection_summary.json",
    "attack_c05_summary": "binary_cctrt_eval_client05_cctrt_s58/calibrated_detection_summary.json",
    "attack_c05_online": "phase9_delayed_client05_p0.2000_start4_s58_ps2028_binary_client05_cctrt_s58/phase9_online_detection_metrics.csv",
    "attack_c05_rounds": "phase9_delayed_client05_p0.2000_start4_s58_ps2028_binary_client05_cctrt_s58/phase9_round_metrics.csv",
    "attack_c05_nodef_rounds": "phase9_delayed_client05_p0.2000_start4_s58_ps2028_binary_client05_nodef_s58/phase9_round_metrics.csv",
    "attack_c07_meta": "phase9_delayed_client07_p0.2000_start4_s57_ps2028_binary_cctrt_s57/phase9_metadata.json",
    "attack_c07_online": "phase9_delayed_client07_p0.2000_start4_s57_ps2028_binary_cctrt_s57/phase9_online_detection_metrics.csv",
    "attack_c07_rounds": "phase9_delayed_client07_p0.2000_start4_s57_ps2028_binary_cctrt_s57/phase9_round_metrics.csv",
    "attack_c07_nodef_rounds": "phase9_delayed_client07_p0.2000_start4_s57_ps2028_binary_nodef_s57/phase9_round_metrics.csv",
    "calibration": "binary_phase9_cctrt_calibration_q975.json",
}


CURVE_FILE_OVERRIDES = {
    "test_c07_nodef": "paper_test_curve_exports/client07_nodef_s57/binary_independent_test_metrics.json",
    "test_c07_cctrt": "paper_test_curve_exports/client07_cctrt_s57/binary_independent_test_metrics.json",
    "test_c05_nodef": "paper_test_curve_exports/client05_nodef_s58/binary_independent_test_metrics.json",
    "test_c05_cctrt": "paper_test_curve_exports/client05_cctrt_s58/binary_independent_test_metrics.json",
}


def read_json(key: str) -> dict[str, Any]:
    # Prefer refreshed inference reports containing ROC/PR curves when they
    # exist; otherwise use the already committed metric reports.
    override = CURVE_FILE_OVERRIDES.get(key)
    override_path = RESULTS / override if override else None
    path = override_path if override_path is not None and override_path.is_file() else RESULTS / FILES[key]
    if not path.is_file():
        raise FileNotFoundError(f"Required result file is missing: {path}")
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def read_csv(key: str) -> pd.DataFrame:
    path = RESULTS / FILES[key]
    if not path.is_file():
        raise FileNotFoundError(f"Required result file is missing: {path}")
    return pd.read_csv(path)


def write_table(df: pd.DataFrame, stem: str) -> None:
    df.to_csv(OUT / f"{stem}.csv", index=False)
    # Write Markdown without requiring the optional 'tabulate' package.
    def cell(value: Any) -> str:
        if pd.isna(value):
            return "—"
        if isinstance(value, (float, np.floating)):
            return f"{float(value):.4f}"
        return str(value).replace("|", "\\|").replace("\n", " ")
    headers = [str(c) for c in df.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in df.itertuples(index=False, name=None):
        lines.append("| " + " | ".join(cell(v) for v in row) + " |")
    (OUT / f"{stem}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def save_figure(fig: plt.Figure, stem: str) -> None:
    fig.tight_layout()
    fig.savefig(OUT / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def build_test_table() -> pd.DataFrame:
    cases = [
        ("Client 7 / seed 57", "No defense", "test_c07_nodef"),
        ("Client 7 / seed 57", "CCTRT", "test_c07_cctrt"),
        ("Client 5 / seed 58", "No defense", "test_c05_nodef"),
        ("Client 5 / seed 58", "CCTRT", "test_c05_cctrt"),
    ]
    rows = []
    for scenario, method, key in cases:
        m = read_json(key)
        if m.get("test_set_used_for_training_or_calibration") is not False:
            raise ValueError(f"{key}: test set was marked as used for training/calibration.")
        attack = m["per_binary_class_metrics"]["Attack"]
        rows.append({
            "Scenario": scenario,
            "Method": method,
            "Accuracy (%)": 100 * m["accuracy"],
            "Balanced accuracy (%)": 100 * m["balanced_accuracy"],
            "Macro F1 (%)": 100 * m["macro_f1"],
            "Weighted F1 (%)": 100 * m["weighted_f1"],
            "ROC AUC (%)": (100 * m["roc_auc"]) if m.get("roc_auc") is not None else None,
            "Average precision (%)": (100 * m["average_precision"]) if m.get("average_precision") is not None else None,
            "Attack precision (%)": 100 * attack["precision"],
            "Attack recall (%)": 100 * attack["recall"],
            "Benign false-alarm rate (%)": 100 * m["benign_false_alarm_rate"],
            "Missed attacks (FN)": m["attack_to_benign_missed_count"],
            "False alarms (FP)": m["benign_false_alarm_count"],
        })
    return pd.DataFrame(rows)


def build_class_recall_table() -> pd.DataFrame:
    keys = [
        ("No defense", "test_c05_nodef"),
        ("CCTRT", "test_c05_cctrt"),
    ]
    rows = []
    for method, key in keys:
        metrics = read_json(key)["per_original_attack_category"]
        for item in metrics.values():
            rows.append({
                "Attack category": item["class_name"],
                "Test support": item["support"],
                f"{method} recall (%)": 100 * item["attack_recall"],
            })
    df = pd.DataFrame(rows)
    return df.pivot_table(
        index=["Attack category", "Test support"],
        values=["No defense recall (%)", "CCTRT recall (%)"],
        aggfunc="first",
    ).reset_index()


def build_detection_table() -> pd.DataFrame:
    calibration = read_json("calibration")
    clean = read_json("clean_s58_summary")
    rows = []
    for label, key, onset in [
        ("Client 7 / seed 57", "attack_c07_online", 4),
        ("Client 5 / seed 58", "attack_c05_online", 4),
    ]:
        data = read_csv(key)
        active = data[data["Attack_Active"].astype(bool)]
        target_alerts = active["Target_Calibrated_Alert"].astype(bool)
        target_rejections = active["Target_Rejected"].astype(bool)
        alert_rounds = active.loc[target_alerts, "Round"].astype(int).tolist()
        rejection_rounds = active.loc[target_rejections, "Round"].astype(int).tolist()
        honest_excluded = int(data["Honest_Excluded_Count"].fillna(0).sum())
        # The evaluator counts honest client-rounds across all 10 rounds,
        # including the pre-attack warm-up rounds.
        honest_opportunities = 9 * len(data.groupby("Round"))
        rows.append({
            "Scenario": label,
            "Attack onset round": onset,
            "Active attack rounds": len(active),
            "Target alert rounds": f"{int(target_alerts.sum())}/{len(active)}",
            "Target exclusion rounds": f"{int(target_rejections.sum())}/{len(active)}",
            "First alert round": min(alert_rounds) if alert_rounds else None,
            "First exclusion round": min(rejection_rounds) if rejection_rounds else None,
            "Honest false exclusions": honest_excluded,
            "Honest client-round opportunities": honest_opportunities,
            "Honest false-exclusion rate (%)": (
                100 * honest_excluded / honest_opportunities if honest_opportunities else 0.0
            ),
        })
    rows.append({
        "Scenario": "All-honest holdout / seed 58",
        "Attack onset round": None,
        "Active attack rounds": 0,
        "Target alert rounds": "N/A",
        "Target exclusion rounds": "N/A",
        "First alert round": None,
        "First exclusion round": None,
        "Honest false exclusions": clean["false_excluded_client_rounds"],
        "Honest client-round opportunities": clean["client_round_opportunities"],
        "Honest false-exclusion rate (%)": 100 * clean["false_exclusion_rate"],
    })
    return pd.DataFrame(rows)


def build_round_table() -> pd.DataFrame:
    rows = []
    for scenario, method_key in [
        ("Client 5 / seed 58", "attack_c05_rounds"),
        ("Client 7 / seed 57", "attack_c07_rounds"),
    ]:
        defended = read_csv(method_key)
        for _, r in defended.iterrows():
            rows.append({
                "Scenario": scenario,
                "Round": int(r["Round"]),
                "Attack active": bool(r["Attack_Active"]),
                "Validation accuracy (%)": 100 * r["Validation_accuracy"],
                "Balanced accuracy (%)": 100 * r["Validation_balanced_accuracy"],
                "Macro F1 (%)": 100 * r["Validation_macro_f1"],
                "Accepted clients": int(r["Accepted_Clients"]),
                "Rejected clients": int(r["Rejected_Clients"]),
                "Rejected client IDs": str(r.get("Rejected_Client_IDs", "—")),
            })
    return pd.DataFrame(rows)


def build_configuration_table() -> pd.DataFrame:
    c = read_json("calibration")
    return pd.DataFrame([
        ("Dataset", "CIC-IDS-2017"),
        ("Prediction task", "Binary: Benign vs Attack"),
        ("Input features", "78"),
        ("Model", "MLP: 78 input features, 2 output classes"),
        ("Clients", str(c["clients"])),
        ("Federated rounds", str(c["rounds"])),
        ("Partition", f"Dirichlet non-IID, alpha={c['dirichlet_alpha']}, seed={c['partition_seed']}"),
        ("Local epochs", str(c["training_configuration"]["local_epochs"])),
        ("Learning rate", str(c["training_configuration"]["learning_rate"])),
        ("Batch size", str(c["training_configuration"]["batch_size"])),
        ("Calibration seeds", ", ".join(map(str, c["training_seeds"]))),
        ("Calibration quantile", str(c["quantile"])),
        ("Calibrated Z threshold", f"{c['threshold_z']:.6f}"),
        ("Persistence", "2 consecutive alert rounds"),
        ("Attack scenarios", "20% label-flipping; client 7 and client 5; onset round 4"),
        ("Independent binary test split", "565,573 records; Benign 454,264; Attack 111,309"),
    ], columns=["Experimental setting", "Value"])


def plot_methodology_overview() -> None:
    """Draw the implemented Phase 9 pipeline, not an aspirational design."""
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

    stages = [
        ("CIC-IDS-2017", "78 input features"),
        ("Preprocessing", "Cleaning and normalization"),
        ("Non-IID partition", "10 clients; Dirichlet alpha = 0.5"),
        ("Local binary MLP", "Benign vs Attack"),
        ("Signal extraction", "Similarity, trust, temporal consistency"),
        ("Online causal CCTRT", "Client-round anomaly score"),
        ("Clean-reference calibration", "Z threshold + 2-round persistence"),
        ("Client screening", "Accept or reject updates"),
        ("Weighted FedAvg", "Accepted clients only"),
        ("Global IDS model", "Validation and inference"),
    ]
    fig, ax = plt.subplots(figsize=(17, 4.2))
    ax.set_xlim(0, 17)
    ax.set_ylim(0, 4.2)
    ax.axis("off")
    x_positions = np.linspace(0.25, 15.25, len(stages))
    y = 2.0
    box_w, box_h = 1.45, 1.32
    for i, ((title, detail), x) in enumerate(zip(stages, x_positions)):
        box = FancyBboxPatch(
            (x, y), box_w, box_h,
            boxstyle="round,pad=0.06,rounding_size=0.08",
            linewidth=1.1, edgecolor="black", facecolor="white"
        )
        ax.add_patch(box)
        ax.text(x + box_w / 2, y + 0.88, title, ha="center", va="center",
                fontsize=8.2, fontweight="bold", wrap=True)
        ax.text(x + box_w / 2, y + 0.38, detail, ha="center", va="center",
                fontsize=7.0, wrap=True)
        if i < len(stages) - 1:
            arrow = FancyArrowPatch(
                (x + box_w + 0.03, y + box_h / 2),
                (x_positions[i + 1] - 0.05, y + box_h / 2),
                arrowstyle="-|>", mutation_scale=10, linewidth=1.0, color="black"
            )
            ax.add_patch(arrow)
    ax.text(8.5, 3.72, "Implemented Federated IDS and Calibrated CCTRT Workflow",
            ha="center", va="center", fontsize=13, fontweight="bold")
    ax.text(8.5, 0.85,
            "Each communication round: local updates → causal scoring → calibrated screening → accepted-only aggregation",
            ha="center", va="center", fontsize=9)
    save_figure(fig, "figure_0_methodology_overview")


def plot_test_metrics(test_table: pd.DataFrame) -> None:
    metrics = ["Accuracy (%)", "Balanced accuracy (%)", "Macro F1 (%)", "Attack recall (%)"]
    labels = [
        f"{row['Scenario']}\n{row['Method']}"
        for _, row in test_table.iterrows()
    ]
    fig, ax = plt.subplots(figsize=(10.5, 5.8))
    x = np.arange(len(metrics))
    width = 0.18
    for i, (_, row) in enumerate(test_table.iterrows()):
        values = [row[m] for m in metrics]
        ax.bar(x + (i - 1.5) * width, values, width, label=labels[i])
    ax.set_xticks(x)
    ax.set_xticklabels(["Accuracy", "Balanced accuracy", "Macro F1", "Attack recall"])
    ax.set_ylabel("Score (%)")
    ax.set_ylim(0, 100)
    ax.set_title("Independent-test classification performance")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8, ncol=2)
    save_figure(fig, "figure_1_test_performance")


def plot_confusion_matrices() -> None:
    keys = [
        ("Client 7 / seed 57 — no defense", "test_c07_nodef"),
        ("Client 7 / seed 57 — CCTRT", "test_c07_cctrt"),
        ("Client 5 / seed 58 — no defense", "test_c05_nodef"),
        ("Client 5 / seed 58 — CCTRT", "test_c05_cctrt"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(9.5, 8.2))
    for ax, (title, key) in zip(axes.flat, keys):
        m = read_json(key)
        cm = np.asarray(m["confusion_matrix_rows_true_columns_predicted"], dtype=int)
        image = ax.imshow(cm, interpolation="nearest")
        ax.set_title(title, fontsize=9)
        ax.set_xticks([0, 1], ["Benign", "Attack"])
        ax.set_yticks([0, 1], ["Benign", "Attack"])
        ax.set_xlabel("Predicted label")
        ax.set_ylabel("True label")
        threshold = cm.max() / 2
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                        color="white" if cm[i, j] > threshold else "black", fontsize=9)
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    save_figure(fig, "figure_2_confusion_matrices")


def plot_attack_category_recall() -> None:
    no_def = read_json("test_c05_nodef")["per_original_attack_category"]
    cctrt = read_json("test_c05_cctrt")["per_original_attack_category"]
    names = [no_def[str(i)]["class_name"] for i in range(1, 7)]
    n = [100 * no_def[str(i)]["attack_recall"] for i in range(1, 7)]
    d = [100 * cctrt[str(i)]["attack_recall"] for i in range(1, 7)]
    support = [no_def[str(i)]["support"] for i in range(1, 7)]
    x = np.arange(len(names))
    width = 0.36
    fig, ax = plt.subplots(figsize=(10, 5.6))
    ax.bar(x - width / 2, n, width, label="No defense")
    ax.bar(x + width / 2, d, width, label="CCTRT")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{name}\n(n={s})" for name, s in zip(names, support)], fontsize=8)
    ax.set_ylabel("Attack recall (%)")
    ax.set_ylim(0, 100)
    ax.set_title("Per-category attack recall — client 5, seed 58")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    save_figure(fig, "figure_3_attack_category_recall")


def plot_round_trajectories() -> None:
    scenarios = [
        ("Client 5 / seed 58", "attack_c05_nodef_rounds", "attack_c05_rounds"),
        ("Client 7 / seed 57", "attack_c07_nodef_rounds", "attack_c07_rounds"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True)
    metrics = [
        ("Validation_macro_f1", "Macro F1 (%)"),
        ("Validation_balanced_accuracy", "Balanced accuracy (%)"),
    ]
    for row, (scenario, no_def_key, defended_key) in enumerate(scenarios):
        no_def = read_csv(no_def_key)
        defended = read_csv(defended_key)
        for col, (metric, label) in enumerate(metrics):
            ax = axes[row, col]
            ax.plot(no_def["Round"], 100 * no_def[metric], marker="o", label="No defense")
            ax.plot(defended["Round"], 100 * defended[metric], marker="s", label="CCTRT")
            ax.axvline(4, linestyle="--", alpha=0.6, label="Attack onset" if row == 0 and col == 0 else None)
            ax.set_title(f"{scenario}: {label}")
            ax.set_xlabel("Federated round")
            ax.set_ylabel(label)
            ax.set_xticks(range(1, 11))
            ax.grid(alpha=0.25)
            if row == 0 and col == 0:
                ax.legend(fontsize=8)
    save_figure(fig, "figure_4_round_performance_trajectories")


def plot_calibrated_scores() -> None:
    calibration = read_json("calibration")
    threshold = float(calibration["threshold_z"])
    scenarios = [
        ("Client 7 / seed 57", "attack_c07_online", 7),
        ("Client 5 / seed 58", "attack_c05_online", 5),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True)
    for ax, (title, key, client) in zip(axes, scenarios):
        data = read_csv(key)
        z = pd.to_numeric(data["Target_Calibrated_Anomaly_Z"], errors="coerce")
        rounds = data["Round"]
        alerts = data["Target_Calibrated_Alert"].astype(bool)
        rejected = data["Target_Rejected"].astype(bool)
        ax.plot(rounds, z, marker="o", label="Target client calibrated Z")
        ax.axhline(threshold, linestyle="--", label=f"Threshold = {threshold:.2f}")
        ax.axvline(4, linestyle=":", alpha=0.7, label="Attack onset (round 4)")
        for _, r in data[alerts].iterrows():
            ax.scatter(r["Round"], r["Target_Calibrated_Anomaly_Z"], marker="^", s=70, label="Alert" if "Alert" not in ax.get_legend_handles_labels()[1] else None)
        for _, r in data[rejected].iterrows():
            ax.scatter(r["Round"], r["Target_Calibrated_Anomaly_Z"], marker="x", s=80, label="Excluded" if "Excluded" not in ax.get_legend_handles_labels()[1] else None)
        ax.set_title(title)
        ax.set_xlabel("Federated round")
        ax.set_xticks(range(1, 11))
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Calibrated anomaly Z-score")
    axes[1].legend(fontsize=8, loc="best")
    save_figure(fig, "figure_5_calibrated_detection_timeline")


def plot_roc_pr_curves() -> bool:
    cases = [
        ("Client 7 / seed 57 — no defense", "test_c07_nodef"),
        ("Client 7 / seed 57 — CCTRT", "test_c07_cctrt"),
        ("Client 5 / seed 58 — no defense", "test_c05_nodef"),
        ("Client 5 / seed 58 — CCTRT", "test_c05_cctrt"),
    ]
    reports = [(label, read_json(key)) for label, key in cases]
    if any(
        report.get("roc_curve_points") is None
        or report.get("precision_recall_curve_points") is None
        or report.get("roc_auc") is None
        or report.get("average_precision") is None
        for _, report in reports
    ):
        return False

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2))
    for label, report in reports:
        roc = report["roc_curve_points"]
        pr = report["precision_recall_curve_points"]
        axes[0].plot(
            roc["x"], roc["y"],
            label=f"{label} (AUC={report['roc_auc']:.3f})"
        )
        axes[1].plot(
            pr["x"], pr["y"],
            label=f"{label} (AP={report['average_precision']:.3f})"
        )

    prevalence = reports[0][1]["binary_class_counts"]["Attack"] / reports[0][1]["test_records"]
    axes[0].plot([0, 1], [0, 1], linestyle="--", label="Chance")
    axes[0].set_xlabel("False positive rate")
    axes[0].set_ylabel("True positive rate")
    axes[0].set_title("ROC curves")
    axes[0].grid(alpha=0.25)
    axes[1].axhline(prevalence, linestyle="--", label=f"Attack prevalence = {prevalence:.3f}")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_title("Precision–recall curves")
    axes[1].grid(alpha=0.25)
    axes[0].legend(fontsize=7, loc="lower right")
    axes[1].legend(fontsize=7, loc="best")
    save_figure(fig, "figure_7_roc_and_precision_recall_curves")
    return True


def plot_accepted_clients() -> None:
    scenarios = [
        ("Client 7 / seed 57", "attack_c07_rounds"),
        ("Client 5 / seed 58", "attack_c05_rounds"),
    ]
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for title, key in scenarios:
        data = read_csv(key)
        ax.plot(data["Round"], data["Accepted_Clients"], marker="o", label=title)
    ax.set_xticks(range(1, 11))
    ax.set_xlabel("Federated round")
    ax.set_ylabel("Number of accepted clients")
    ax.set_ylim(0, 10.5)
    ax.set_title("Client acceptance under calibrated CCTRT")
    ax.grid(alpha=0.25)
    ax.legend()
    save_figure(fig, "figure_6_accepted_clients")


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)

    plot_methodology_overview()
    test_table = build_test_table()
    category_table = build_class_recall_table()
    detection_table = build_detection_table()
    round_table = build_round_table()
    configuration_table = build_configuration_table()

    write_table(configuration_table, "table_1_experiment_configuration")
    write_table(test_table, "table_2_independent_test_performance")
    write_table(category_table, "table_3_attack_category_recall_client05")
    write_table(detection_table, "table_4_detection_and_false_exclusion")
    write_table(round_table, "table_5_roundwise_validation_and_aggregation")

    # Confusion-count table supports the confusion-matrix figure.
    confusion_rows = []
    for scenario, key in [
        ("Client 7 / seed 57 — no defense", "test_c07_nodef"),
        ("Client 7 / seed 57 — CCTRT", "test_c07_cctrt"),
        ("Client 5 / seed 58 — no defense", "test_c05_nodef"),
        ("Client 5 / seed 58 — CCTRT", "test_c05_cctrt"),
    ]:
        m = read_json(key)
        tn, fp = m["confusion_matrix_rows_true_columns_predicted"][0]
        fn, tp = m["confusion_matrix_rows_true_columns_predicted"][1]
        confusion_rows.append({"Scenario": scenario, "TN": tn, "FP": fp, "FN": fn, "TP": tp})
    write_table(pd.DataFrame(confusion_rows), "table_6_confusion_matrix_counts")

    plot_test_metrics(test_table)
    plot_confusion_matrices()
    plot_attack_category_recall()
    plot_round_trajectories()
    plot_calibrated_scores()
    plot_accepted_clients()
    roc_pr_created = plot_roc_pr_curves()

    notes = [
        "# Paper results package",
        "",
        "Generated from the repository's committed Phase 9 binary experiment outputs.",
        "",
        "## Suggested placement",
        "- Table 1: experimental configuration in the Experimental Setup section.",
        "- Table 2: independent-test performance for the two paired attack scenarios.",
        "- Table 3: category-wise attack recall; discuss severe minority-category weaknesses.",
        "- Table 4: target alerts/exclusions and honest-client false exclusions.",
        "- Table 5: round-wise validation and aggregation trajectory (full data in CSV).",
        "- Table 6 and Figure 2: confusion-matrix counts and matrices.",
        "- Figures 1, 3, 4, 5 and 6: performance, class-wise recall, training trajectory, detector timeline and accepted clients.",
        "- Figure 7: test-set ROC and precision-recall curves. It is generated after the evaluator has been rerun to save continuous attack probabilities.",
        "",
        "## Interpretation cautions",
        "- Client 7/seed 57 and client 5/seed 58 are separate paired scenarios; do not pool them as repeated-seed averages.",
        "- For client 5/seed 58, the calibrated target was not excluded in any of 7 active attack rounds; two honest client-round exclusions occurred.",
        "- For client 7/seed 57, the calibrated target was excluded in 6 of 7 active attack rounds after the two-consecutive-alert rule; no honest exclusions were recorded in that run.",
        "- The seed-58 all-honest holdout had 2 false-excluded client-rounds out of 100 (2.0%), both for client 3.",
        "- CCTRT should not be described as improving classifier accuracy. Report the measured paired differences and detection trade-offs.",
        "- The binary test split was not used in binary training/calibration, but it was examined in earlier seven-class project analyses; do not call it historically unseen.",
        "- The detector calibration is based on three clean seeds and one fixed non-IID partition. Generalization across partitions, clients and attack strategies remains limited.",
        "",
        "All figures are saved as 300-DPI PNG and vector PDF; tables are saved as CSV and Markdown.",
    ]
    (OUT / "README_paper_results.md").write_text("\n".join(notes) + "\n", encoding="utf-8")

    print("Paper-ready tables and figures generated in:", OUT)
    print("Tables: 6 (CSV + Markdown)")
    print("Figures:", "8" if roc_pr_created else "7 (ROC/PR pending refreshed test evaluations)", "(300-DPI PNG + PDF)")
    print("No model training, calibration or test-set tuning was performed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
