"""Visualize the two without-ARP combined datasets for data understanding."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

TIMEZONE = "Asia/Kuala_Lumpur"
OUT = Path("data_understanding/visualizations")
OUT.mkdir(parents=True, exist_ok=True)

FILES = {
    "orientation_optimisation_withoutARP": Path(
        r"C:\FYP\coding\dataset\processed\combined\orientation_optimisation_withoutARP_combined.csv"
    ),
    "irradiance_prediction_withoutARP": Path(
        r"C:\FYP\coding\dataset\processed\combined\irradiance_prediction_withoutARP_combined.csv"
    ),
}


def save_fig(fig, name: str) -> None:
    fig.savefig(OUT / name, dpi=100, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {name}")


for name, fpath in FILES.items():
    print("=" * 70)
    print(f"VISUALIZING: {name}")
    print(f"Source: {fpath}")

    df = pd.read_csv(fpath)
    df["Datetime"] = pd.to_datetime(df["Datetime"])
    df = df.sort_values("Datetime").reset_index(drop=True)

    print(f"Time range: {df['Datetime'].min()} to {df['Datetime'].max()}")
    print(f"Unique dates: {df['Datetime'].dt.date.nunique()}")
    print(f"Total rows: {len(df)}")

    # --- Plot 1: Irradiance time series ---
    irr_cols = [c for c in df.columns if any(k in c.upper() for k in ("DNI", "DHI", "GHI"))]
    if len(irr_cols) >= 2:
        fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)
        for i, col in enumerate(irr_cols[:3]):
            axes[i].plot(df["Datetime"], df[col], linewidth=0.8)
            axes[i].set_ylabel(col)
            axes[i].set_title(f"{col} over time")
        axes[-1].set_xlabel("Datetime")
        fig.suptitle(f"{name}: Irradiance over time", y=1.02)
        fig.tight_layout()
        save_fig(fig, f"{name}_irradiance_timeseries.png")

    # --- Plot 2: IoT sensors ---
    iot_cols = [
        c for c in df.columns
        if c.lower() in ("voltage", "current", "power", "temp", "hum") or c.lower().startswith("ldr")
    ]
    iot_cols = [c for c in iot_cols if c in df.columns]
    if len(iot_cols) >= 2:
        n = len(iot_cols)
        fig, axes = plt.subplots(n, 1, figsize=(14, 3 * n), sharex=True)
        if n == 1:
            axes = [axes]
        for i, col in enumerate(iot_cols):
            axes[i].plot(df["Datetime"], df[col], linewidth=0.8)
            axes[i].set_ylabel(col)
            axes[i].set_title(f"{col} over time")
        axes[-1].set_xlabel("Datetime")
        fig.suptitle(f"{name}: IoT sensor measurements", y=1.02)
        fig.tight_layout()
        save_fig(fig, f"{name}_iot_timeseries.png")

    # --- Plot 3: Cloud property distributions ---
    cloud_cols = [c for c in df.columns if c.upper() in ("CLOT", "CLTH", "CLER_23", "CLTYPE")]
    cloud_cols = [c for c in cloud_cols if c in df.columns]
    if len(cloud_cols) >= 1:
        n = min(len(cloud_cols), 3)
        fig, axes = plt.subplots(1, n, figsize=(5 * n, 4))
        if n == 1:
            axes = [axes]
        for i, col in enumerate(cloud_cols[:3]):
            valid = df[df[col] > 0]
            if len(valid) > 0:
                axes[i].hist(valid[col], bins=30, edgecolor="black")
                axes[i].set_xlabel(col)
                axes[i].set_ylabel("Count")
                axes[i].set_title(f"{col} distribution (positive)")
            else:
                axes[i].text(0.5, 0.5, "No positive values", ha="center", va="center")
                axes[i].set_title(f"{col}: no positive values")
        fig.suptitle(f"{name}: Cloud property distributions", y=1.02)
        fig.tight_layout()
        save_fig(fig, f"{name}_cloud_distributions.png")

    # --- Plot 4: Correlation heatmap ---
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    corr_cols = [c for c in numeric_cols if df[c].nunique() > 2]
    if len(corr_cols) >= 3:
        fig, ax = plt.subplots(figsize=(10, 8))
        im = ax.imshow(df[corr_cols].corr(), cmap="RdBu", vmin=-1, vmax=1)
        ax.set_xticks(range(len(corr_cols)))
        ax.set_yticks(range(len(corr_cols)))
        ax.set_xticklabels(corr_cols, rotation=45, ha="right")
        ax.set_yticklabels(corr_cols)
        for i in range(len(corr_cols)):
            for j in range(len(corr_cols)):
                val = df[corr_cols].corr().iloc[i, j]
                ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=8)
        ax.set_title(f"{name}: Correlation matrix")
        fig.colorbar(im, ax=ax)
        fig.tight_layout()
        save_fig(fig, f"{name}_correlation.png")

    # --- Plot 5: Monthly mean irradiance ---
    df_month = df.copy()
    df_month["month"] = df_month["Datetime"].dt.month
    irr_for_month = [
        c for c in df.columns
        if any(k in c.upper() for k in ("DNI", "DHI", "GHI")) and c in df.columns
    ]
    if len(irr_for_month) >= 1:
        monthly = df_month.groupby("month")[irr_for_month].mean()
        fig, ax = plt.subplots(figsize=(10, 5))
        for col in irr_for_month:
            ax.plot(monthly.index, monthly[col], marker="o", label=col)
        ax.set_xlabel("Month")
        ax.set_ylabel("Mean Irradiance (W/m^2)")
        ax.set_title(f"{name}: Monthly mean irradiance")
        ax.set_xticks(range(1, 13))
        ax.legend()
        fig.tight_layout()
        save_fig(fig, f"{name}_monthly_irradiance.png")

    print()

print("All visualizations saved to:", OUT.resolve())
