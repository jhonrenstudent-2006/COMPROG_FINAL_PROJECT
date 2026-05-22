# visualize.py
# MODULE 4: Visualization Suite
# Creates 3 static charts and 2 animated charts, all saved to outputs/

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import seaborn as sns
import os

# Ensure outputs folder exists
os.makedirs("outputs", exist_ok=True)

def plot_histogram(df: pd.DataFrame):
    """STATIC CHART 1: Histogram of Temperature Drift Distribution."""
    print("[VIZ] Generating histogram...")
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.hist(df['Temp_Drift'], bins=40, color='steelblue', edgecolor='white', alpha=0.85)
    ax.axvline(0, color='red', linestyle='--', linewidth=1.5, label='Zero Drift (Ideal Baseline)')
    ax.axvline(df['Temp_Drift'].mean(), color='orange', linestyle='-', linewidth=1.5,
               label=f"Mean Drift = {df['Temp_Drift'].mean():.3f} °C")
    ax.set_title("Distribution of Reactor Temperature Sensor Drift", fontsize=14)
    ax.set_xlabel("Temperature Drift (°C)", fontsize=12)
    ax.set_ylabel("Frequency (Number of Readings)", fontsize=12)
    ax.legend()
    plt.tight_layout()
    plt.savefig("outputs/plot_histogram.png", dpi=150)
    plt.close()
    print("[VIZ] Histogram saved to outputs/plot_histogram.png")


def plot_boxplot(df: pd.DataFrame):
    """STATIC CHART 2: Boxplot of Temperature Drift per Reactor Run."""
    print("[VIZ] Generating boxplot...")
    fig, ax = plt.subplots(figsize=(14, 6))
    run_data = [df[df['Reactor_Run_ID'] == r]['Temp_Drift'].values
                for r in sorted(df['Reactor_Run_ID'].unique())]
    labels = [f"Run {int(r)}" for r in sorted(df['Reactor_Run_ID'].unique())]

    bp = ax.boxplot(run_data, labels=labels, patch_artist=True,
                    medianprops=dict(color='red', linewidth=1.5))
    for patch in bp['boxes']:
        patch.set_facecolor('lightsteelblue')

    ax.axhline(0, color='darkred', linestyle='--', linewidth=1, label='Zero Drift Baseline')
    ax.set_title("Temperature Sensor Drift per Reactor Run (Runs 1–15)", fontsize=14)
    ax.set_xlabel("Reactor Run ID", fontsize=12)
    ax.set_ylabel("Temperature Drift (°C)", fontsize=12)
    ax.tick_params(axis='x', rotation=45)
    ax.legend()
    plt.tight_layout()
    plt.savefig("outputs/plot_boxplot.png", dpi=150)
    plt.close()
    print("[VIZ] Boxplot saved to outputs/plot_boxplot.png")


def plot_heatmap(df: pd.DataFrame):
    """STATIC CHART 3: Correlation Heatmap of all sensor variables."""
    print("[VIZ] Generating heatmap...")
    corr_cols = ['Reactor_Temp_C', 'Jacket_Flow_Rate_L_min',
                 'Pressure_atm', 'Reactant_A_Conc_mol_L',
                 'Product_B_Conc_mol_L', 'Temp_Drift']
    corr_matrix = df[corr_cols].corr()

    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap='coolwarm',
                vmin=-1, vmax=1, ax=ax, linewidths=0.5,
                annot_kws={"size": 10})
    ax.set_title("Sensor Variable Correlation Matrix\n(Includes Computed Drift Column)", fontsize=13)
    plt.tight_layout()
    plt.savefig("outputs/plot_heatmap.png", dpi=150)
    plt.close()
    print("[VIZ] Heatmap saved to outputs/plot_heatmap.png")


def plot_scatter(df: pd.DataFrame):
    """STATIC CHART 4: Scatter plot — Temperature vs. Pressure colored by Run."""
    print("[VIZ] Generating scatter plot...")
    fig, ax = plt.subplots(figsize=(10, 6))
    scatter = ax.scatter(df['Pressure_atm'], df['Reactor_Temp_C'],
                         c=df['Reactor_Run_ID'], cmap='tab20',
                         alpha=0.5, s=10)
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label("Reactor Run ID", fontsize=11)
    ax.set_title("Reactor Temperature vs. Pressure (Colored by Run ID)", fontsize=14)
    ax.set_xlabel("Pressure (atm)", fontsize=12)
    ax.set_ylabel("Reactor Temperature (°C)", fontsize=12)
    plt.tight_layout()
    plt.savefig("outputs/plot_scatter.png", dpi=150)
    plt.close()
    print("[VIZ] Scatter plot saved to outputs/plot_scatter.png")


def animate_drift_trend(df: pd.DataFrame):
    """ANIMATED CHART 1: Mean drift per run builds over time (bar chart animation)."""
    print("[VIZ] Generating drift trend animation (this may take 10–20 seconds)...")

    run_means = df.groupby('Reactor_Run_ID')['Temp_Drift'].mean().reset_index()
    run_means = run_means.sort_values('Reactor_Run_ID').reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(12, 5))

    def update(frame):
        ax.clear()
        data = run_means.iloc[:frame + 1]
        colors = ['tomato' if v > 0 else 'steelblue' for v in data['Temp_Drift']]
        ax.bar(data['Reactor_Run_ID'], data['Temp_Drift'], color=colors, edgecolor='white')
        ax.axhline(0, color='black', linewidth=1, linestyle='--')
        ax.set_xlim(0.5, run_means['Reactor_Run_ID'].max() + 0.5)
        ax.set_ylim(run_means['Temp_Drift'].min() - 2, run_means['Temp_Drift'].max() + 2)
        ax.set_title("Sensor Drift by Reactor Run (Animated Build)", fontsize=13)
        ax.set_xlabel("Reactor Run ID")
        ax.set_ylabel("Mean Temperature Drift (°C)")
        ax.text(0.98, 0.95, f"Run {int(data['Reactor_Run_ID'].iloc[-1])}",
                transform=ax.transAxes, ha='right', va='top', fontsize=11, color='gray')

    ani = animation.FuncAnimation(fig, update, frames=len(run_means),
                                   interval=400, repeat=False)
    ani.save("outputs/animation_drift_trend.gif", writer='pillow', fps=3)
    plt.close()
    print("[VIZ] Drift trend animation saved to outputs/animation_drift_trend.gif")


def animate_temp_timeseries(df: pd.DataFrame):
    """ANIMATED CHART 2: Temperature time series draws itself run-by-run."""
    print("[VIZ] Generating time series animation (this may take 20–30 seconds)...")

    runs_to_show = sorted(df['Reactor_Run_ID'].unique())[:8]  # First 8 runs for clarity
    fig, ax = plt.subplots(figsize=(12, 5))

    def update(frame):
        ax.clear()
        run_id = runs_to_show[frame]
        run_data = df[df['Reactor_Run_ID'] == run_id]
        mean_temp = run_data['Reactor_Temp_C'].mean()

        ax.plot(run_data['Timestamp_min'], run_data['Reactor_Temp_C'],
                color='steelblue', linewidth=1.5)
        ax.axhline(mean_temp, color='orange', linestyle='--', linewidth=1,
                   label=f"Run Mean: {mean_temp:.2f} °C")
        ax.axhline(df['Reactor_Temp_C'].mean(), color='red', linestyle=':',
                   linewidth=1, label=f"Global Mean: {df['Reactor_Temp_C'].mean():.2f} °C")
        ax.set_title(f"Reactor Temperature Sensor — Run {int(run_id)}", fontsize=13)
        ax.set_xlabel("Time (minutes)")
        ax.set_ylabel("Temperature (°C)")
        ax.set_ylim(55, 115)
        ax.legend(loc='upper right')

    ani = animation.FuncAnimation(fig, update, frames=len(runs_to_show),
                                   interval=900, repeat=True)
    ani.save("outputs/animation_temp_timeseries.gif", writer='pillow', fps=1)
    plt.close()
    print("[VIZ] Time series animation saved to outputs/animation_temp_timeseries.gif")


def generate_all_plots(df: pd.DataFrame):
    """Master function — calls all 5 visualization functions."""
    plot_histogram(df)
    plot_boxplot(df)
    plot_heatmap(df)
    plot_scatter(df)
    animate_drift_trend(df)
    animate_temp_timeseries(df)
    print("\n[VIZ] All visualizations complete.")