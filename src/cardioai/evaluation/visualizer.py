"""
CardioAI - 12-Lead ECG Clinical Visualizer & Diagnostic Report Generator
========================================================================
Plots high-resolution 12-lead ECG waveforms with medical-style gridlines,
highlights high-risk coronary lead attributions, and produces publication-ready
diagnostic explanation charts.
"""

from pathlib import Path
from typing import Optional
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np

from cardioai.data.ptbxl_schema import STANDARD_12_LEADS
from cardioai.evaluation.explain import PredictionExplanation, CORONARY_TERRITORIES


# Colors for coronary territories
TERRITORY_COLORS = {
    "Anterior (LAD)": "#2b5c8f",      # Deep blue
    "Inferior (RCA/LCx)": "#d95f02",  # Vivid orange-red
    "Lateral (LCx)": "#2ca25f",       # Jade green
    "Reference": "#7570b3",           # Muted purple
}


def plot_ecg_explanation_report(
    signal: np.ndarray,
    explanation: PredictionExplanation,
    output_path: Optional[Path] = None,
    fs: float = 100.0,
    title_suffix: str = "",
) -> plt.Figure:
    """
    Renders an explainability dashboard containing:
      1. Clinical 12-lead ECG waveform grid (12 subplots with time-gridlines).
      2. Lead-level attribution bar chart with coronary vascular territory colors.
      3. Territory aggregate pie chart.
      4. Diagnostic summary banner with clinical disclaimer.
    """
    fig = plt.figure(figsize=(18, 12), facecolor="#f8f9fa")
    n_samples, n_leads = signal.shape
    time_sec = np.arange(n_samples) / fs

    # 4-row layout:
    # Row 0: Banner / summary card (handled in suptitle & text boxes)
    # Rows 1-3: Left 65% is 12-Lead ECG (3 rows x 4 cols), Right 35% is Attribution Charts
    gs = gridspec.GridSpec(
        nrows=4,
        ncols=5,
        figure=fig,
        height_ratios=[0.08, 1, 1, 1],
        width_ratios=[1, 1, 1, 1, 2.2],
        hspace=0.35,
        wspace=0.30,
        left=0.05,
        right=0.96,
        top=0.92,
        bottom=0.06,
    )

    # -------------------------------------------------------------
    # Top Header & Diagnostic Banner
    # -------------------------------------------------------------
    ecg_id_str = f"ECG #{explanation.ecg_id}" if explanation.ecg_id else "Patient Recording"
    prob_pct = explanation.mi_probability * 100.0
    risk_color = "#b30000" if explanation.risk_category == "High Risk" else (
        "#d95f02" if explanation.risk_category == "Moderate / Borderline" else "#1b7837"
    )

    banner_ax = fig.add_subplot(gs[0, :])
    banner_ax.axis("off")
    gt_str = ""
    if "ground_truth" in explanation.metadata:
        gt_str = f" | Ground Truth: {explanation.metadata['ground_truth']}"

    summary_text = (
        f"CARDIOAI DIAGNOSTIC EXPLANATION — {ecg_id_str}\n"
        f"Prediction: {explanation.predicted_label.upper()} ({prob_pct:.1f}% Confidence) | "
        f"Risk Category: {explanation.risk_category.upper()} | "
        f"Dominant Territory: {explanation.dominant_territory}{gt_str}"
    )
    banner_ax.text(
        0.5, 0.5, summary_text,
        ha="center", va="center",
        fontsize=13, fontweight="bold",
        color=risk_color,
        bbox=dict(boxstyle="round,pad=0.6", facecolor="#ffffff", edgecolor=risk_color, linewidth=2),
    )

    # -------------------------------------------------------------
    # 12-Lead ECG Grid (3 rows x 4 columns)
    # Standard sequence:
    # Col 0: I, II, III
    # Col 1: aVR, aVL, aVF
    # Col 2: V1, V2, V3
    # Col 3: V4, V5, V6
    # -------------------------------------------------------------
    lead_matrix = [
        ["I", "aVR", "V1", "V4"],
        ["II", "aVL", "V2", "V5"],
        ["III", "aVF", "V3", "V6"],
    ]

    top_3_leads = set(explanation.top_contributing_leads)
    temp_saliency = explanation.metadata.get("temporal_saliency") if explanation.metadata else None
    temp_arr = np.asarray(temp_saliency, dtype=np.float32) if temp_saliency is not None else None

    for r_idx in range(3):
        for c_idx in range(4):
            lead_name = lead_matrix[r_idx][c_idx]
            lead_idx = STANDARD_12_LEADS.index(lead_name)
            lead_sig = signal[:, lead_idx]
            attr = explanation.lead_attributions[lead_name]

            ax = fig.add_subplot(gs[r_idx + 1, c_idx])
            is_top = lead_name in top_3_leads

            # Background styling: highlight top contributing leads
            bg_color = "#fff3cd" if is_top else "#ffffff"
            line_color = "#b30000" if is_top else "#222222"
            ax.set_facecolor(bg_color)

            # Optional temporal saliency shading (from 1D-CNN gradient attribution)
            if temp_arr is not None and len(temp_arr) == len(time_sec):
                high_mask = temp_arr >= 0.55
                if np.any(high_mask):
                    ax.fill_between(
                        time_sec,
                        float(np.min(lead_sig)),
                        float(np.max(lead_sig)),
                        where=high_mask,
                        color="#ffb3b3",
                        alpha=0.35,
                        interpolate=True,
                    )

            # ECG gridlines (simulating ECG graph paper)
            ax.grid(True, which="major", color="#f0b6b6", linestyle=":", linewidth=0.7, alpha=0.8)
            ax.minorticks_on()
            ax.grid(True, which="minor", color="#fce4e4", linestyle=":", linewidth=0.4, alpha=0.6)

            ax.plot(time_sec, lead_sig, color=line_color, linewidth=1.1)

            # Label badge
            badge_title = f"Lead {lead_name} ({attr.relative_importance_pct:.1f}%)"
            if is_top:
                badge_title = f"★ {badge_title} ★"
            ax.set_title(
                badge_title,
                fontsize=10,
                fontweight="bold" if is_top else "normal",
                color="#b30000" if is_top else "#333333",
                pad=3,
            )

            # Format axis
            ax.set_xlim(0, max(time_sec))
            if r_idx == 2:
                ax.set_xlabel("Time (s)", fontsize=8)
            else:
                ax.set_xticklabels([])

            ax.tick_params(labelsize=7)

    # -------------------------------------------------------------
    # Right Column: Attribution Charts (gs[1:, 4])
    # Sub-Grid: Bar chart (top) and Territory Summary (bottom)
    # -------------------------------------------------------------
    bar_ax = fig.add_subplot(gs[1:3, 4])
    bar_ax.set_facecolor("#ffffff")

    leads_order = list(STANDARD_12_LEADS)
    importances = [explanation.lead_attributions[l].relative_importance_pct for l in leads_order]
    bar_colors = [TERRITORY_COLORS.get(explanation.lead_attributions[l].territory, "#777777") for l in leads_order]

    y_pos = np.arange(len(leads_order))
    bars = bar_ax.barh(y_pos, importances, color=bar_colors, edgecolor="#444444", linewidth=0.5, height=0.65)
    bar_ax.set_yticks(y_pos)
    bar_ax.set_yticklabels(leads_order, fontsize=9, fontweight="bold")
    bar_ax.invert_yaxis()  # Top down: I to V6
    bar_ax.set_xlabel("Relative Diagnostic Attribution (%)", fontsize=10, fontweight="bold")
    bar_ax.set_title("Lead-Level Attribution to Prediction", fontsize=11, fontweight="bold", pad=8)
    bar_ax.grid(axis="x", linestyle="--", alpha=0.5)

    # Add data values at end of bars
    for bar in bars:
        w = bar.get_width()
        bar_ax.text(w + 0.3, bar.get_y() + bar.get_height() / 2, f"{w:.1f}%", va="center", fontsize=8)

    # Territory Summary Panel
    pie_ax = fig.add_subplot(gs[3, 4])
    pie_ax.set_facecolor("#ffffff")

    terr_names = list(explanation.territory_attributions.keys())
    terr_values = [explanation.territory_attributions[t] for t in terr_names]
    pie_colors = [TERRITORY_COLORS.get(t, "#888888") for t in terr_names]

    # Donut chart
    wedges, texts, autotexts = pie_ax.pie(
        terr_values,
        labels=terr_names,
        autopct="%1.1f%%",
        startangle=140,
        colors=pie_colors,
        wedgeprops=dict(width=0.45, edgecolor="#ffffff", linewidth=2),
        textprops=dict(fontsize=8),
    )
    for at in autotexts:
        at.set_fontsize(8)
        at.set_weight("bold")
    pie_ax.set_title("Vascular Territory Breakdown", fontsize=11, fontweight="bold", pad=6)

    # -------------------------------------------------------------
    # Bottom Medical Disclaimer
    # -------------------------------------------------------------
    fig.text(
        0.5, 0.015,
        "CRITICAL MEDICAL DISCLAIMER: CardioAI is an educational research prototype and NOT an approved medical device. "
        "Predictions are retrospective research estimates and must NEVER replace professional clinical judgment.",
        ha="center", fontsize=8, color="#777777", style="italic",
    )

    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=200, bbox_inches="tight")
        print(f"[+] Diagnostic explanation chart saved to: {output_path}")

    return fig
