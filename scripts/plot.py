#!/usr/bin/env python3
"""Generates validation and Monte Carlo analysis charts for hopper-gnc."""

import argparse
from pathlib import Path
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle


def load_csv(path: Path) -> dict[str, np.ndarray]:
    with path.open("r", encoding="utf-8") as f:
        header = f.readline().strip().split(",")
    raw = np.genfromtxt(path, delimiter=",", names=True, dtype=None, encoding="utf-8")
    if raw.ndim == 0:
        raw = np.array([raw])
    return {col: np.asarray(raw[col]) for col in header}


def setup_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": "#0d1117",
        "axes.facecolor": "#161b22",
        "axes.edgecolor": "#30363d",
        "axes.labelcolor": "#e6edf3",
        "axes.titlecolor": "#f0f6fc",
        "text.color": "#e6edf3",
        "xtick.color": "#8b949e",
        "ytick.color": "#8b949e",
        "grid.color": "#30363d",
        "grid.alpha": 0.55,
        "legend.facecolor": "#161b22",
        "legend.edgecolor": "#30363d",
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.labelsize": 10,
    })


def plot_trajectory_3d(tel: dict[str, np.ndarray], out_path: Path) -> None:
    fig = plt.figure(figsize=(13.5, 6.2), dpi=220, constrained_layout=True)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.25, 1.0])

    ax3d = fig.add_subplot(gs[:, 0], projection="3d")
    ax3d.set_facecolor("#161b22")
    for axis in (ax3d.xaxis, ax3d.yaxis, ax3d.zaxis):
        axis.pane.fill = False
        axis.pane.set_edgecolor("#30363d")
        axis._axinfo["grid"]["color"] = "#30363d"

    px, py, pz = tel["px"], tel["py"], tel["pz"]
    px_e, py_e, pz_e = tel["px_est"], tel["py_est"], tel["pz_est"]
    raw_px, raw_py, raw_pz = tel["raw_px"], tel["raw_py"], tel["raw_pz"]
    bo = tel["gps_blackout"].astype(bool)

    ax3d.plot(raw_px, raw_py, raw_pz, color="#f85149", lw=1.0, alpha=0.55, label="Raw GPS/Baro")
    ax3d.plot(px, py, pz, color="#f0f6fc", lw=2.2, label="True CG Trajectory")
    ax3d.plot(px_e, py_e, pz_e, color="#39c5cf", lw=1.4, ls="--", label="ES-EKF Estimate")

    if np.any(bo):
        ax3d.plot(px[bo], py[bo], pz[bo], color="#d29922", lw=3.4, alpha=0.9, label="5 s GPS Blackout")

    # 12 m landing pad circle at z = 0
    theta = np.linspace(0, 2 * np.pi, 80)
    ax3d.plot(6.0 * np.cos(theta), 6.0 * np.sin(theta), np.zeros_like(theta),
              color="#3fb950", lw=1.8, label="12 m Landing Pad")
    ax3d.scatter([px[0]], [py[0]], [pz[0]], color="#a371f7", s=45, label="Entry")
    ax3d.scatter([px[-1]], [py[-1]], [pz[-1]], color="#3fb950", s=55, marker="^", label="Touchdown")

    ax3d.set_xlabel("East X [m]", labelpad=8)
    ax3d.set_ylabel("North Y [m]", labelpad=8)
    ax3d.set_zlabel("Altitude Z [m]", labelpad=8)
    ax3d.set_title("3D Descent Trajectory (16 m/s Wind Shear + 5 s GPS Blackout)")
    ax3d.view_init(elev=22, azim=-48)
    ax3d.legend(loc="upper right", fontsize=8.2)

    # Top-right: Altitude & Vertical Velocity
    t = tel["time"]
    ax_alt = fig.add_subplot(gs[0, 1])
    ax_alt.plot(t, pz, color="#58a6ff", lw=2.0, label="Altitude Z [m]")
    ax_alt.set_ylabel("Altitude Z [m]", color="#58a6ff")
    ax_alt.grid(True)
    if np.any(bo):
        ax_alt.axvspan(t[bo][0], t[bo][-1], color="#d29922", alpha=0.18, label="GPS Blackout")

    ax_vz = ax_alt.twinx()
    ax_vz.plot(t, tel["vz"], color="#ff7b72", lw=1.8, ls="-.", label="Vertical Vel Vz [m/s]")
    ax_vz.set_ylabel("Vertical Vel Vz [m/s]", color="#ff7b72")
    ax_vz.tick_params(axis="y", colors="#ff7b72")
    ax_alt.set_title("Altitude & Descent Rate Profile")
    h1, l1 = ax_alt.get_legend_handles_labels()
    h2, l2 = ax_vz.get_legend_handles_labels()
    ax_alt.legend(h1 + h2, l1 + l2, loc="center right", fontsize=8.2)

    # Bottom-right: Thrust, Wind Magnitude, and Tilt
    ax_ctrl = fig.add_subplot(gs[1, 1])
    wind_mag = np.hypot(tel["wind_x"], tel["wind_y"])
    ax_ctrl.plot(t, tel["thrust"] / 1000.0, color="#3fb950", lw=2.0, label="Thrust [kN]")
    ax_ctrl.plot(t, wind_mag, color="#d29922", lw=1.7, label="Crosswind [m/s]")
    ax_ctrl.plot(t, tel["tilt_deg"], color="#a371f7", lw=1.6, label="Vehicle Tilt [deg]")
    if np.any(bo):
        ax_ctrl.axvspan(t[bo][0], t[bo][-1], color="#d29922", alpha=0.18)
    ax_ctrl.set_xlabel("Flight Time [s]")
    ax_ctrl.set_ylabel("Magnitude [kN / m/s / deg]")
    ax_ctrl.set_title("Thrust, Wind Gust & Attitude Response")
    ax_ctrl.grid(True)
    ax_ctrl.legend(loc="upper right", fontsize=8.2)

    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_ekf_covariance(tel: dict[str, np.ndarray], out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.2), dpi=220, constrained_layout=True)
    t = tel["time"]
    bo = tel["gps_blackout"].astype(bool)
    radar_idx = np.where(tel["pz"] < 250.0)[0]
    t_radar = t[radar_idx[0]] if len(radar_idx) > 0 else None

    def shade_events(ax) -> None:
        if np.any(bo):
            ax.axvspan(t[bo][0], t[bo][-1], color="#d29922", alpha=0.18, label="GPS Blackout (5 s)")
        if t_radar is not None:
            ax.axvline(t_radar, color="#3fb950", ls=":", lw=1.5, label="Radar Altimeter On (<250 m)")

    # Panel 1: 3D Position Error vs Raw Sensor Error
    ax = axes[0, 0]
    raw_err = np.sqrt(
        (tel["raw_px"] - tel["px"]) ** 2 +
        (tel["raw_py"] - tel["py"]) ** 2 +
        (tel["raw_pz"] - tel["pz"]) ** 2
    )
    ekf_p3_sig = 3.0 * np.sqrt(tel["p_std_x"] ** 2 + tel["p_std_y"] ** 2 + tel["p_std_z"] ** 2)
    ax.plot(t, raw_err, color="#f85149", lw=1.2, alpha=0.75, label="Raw GPS/Baro Error [m]")
    ax.plot(t, tel["pos_err"], color="#39c5cf", lw=2.0, label="ES-EKF 3D Error [m]")
    ax.plot(t, ekf_p3_sig, color="#58a6ff", lw=1.3, ls="--", label="ES-EKF 3-sigma Bound [m]")
    shade_events(ax)
    ax.set_title("Position Estimation Error: ES-EKF vs. Raw Sensors")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("3D Error [m]")
    ax.set_ylim(bottom=0.0, top=min(12.0, max(5.0, float(np.percentile(raw_err, 98) * 1.25))))
    ax.grid(True)
    ax.legend(loc="upper left", fontsize=8.0)

    # Panel 2: Per-Axis Vertical Error with +/- 3-sigma
    ax = axes[0, 1]
    ez = tel["pz_est"] - tel["pz"]
    sz3 = 3.0 * tel["p_std_z"]
    ax.fill_between(t, -sz3, sz3, color="#39c5cf", alpha=0.20, label="+/- 3-sigma Z Bound")
    ax.plot(t, ez, color="#39c5cf", lw=1.8, label="Vertical Error (est - true)")
    ax.plot(t, tel["px_est"] - tel["px"], color="#a371f7", lw=1.2, alpha=0.85, label="East Error X")
    ax.plot(t, tel["py_est"] - tel["py"], color="#ff7b72", lw=1.2, alpha=0.85, label="North Error Y")
    shade_events(ax)
    ax.set_title("Per-Axis Position Errors & Vertical 3-sigma Envelope")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Error [m]")
    ax.grid(True)
    ax.legend(loc="upper left", fontsize=8.0)

    # Panel 3: Attitude Estimation Error & 3-sigma
    ax = axes[1, 0]
    th3_deg = 3.0 * np.sqrt(tel["th_std_x"] ** 2 + tel["th_std_y"] ** 2 + tel["th_std_z"] ** 2) * (180.0 / np.pi)
    raw_att_diff = np.abs(tel["raw_tilt_deg"] - tel["tilt_deg"])
    ax.plot(t, raw_att_diff, color="#f85149", lw=1.2, alpha=0.7, label="Uncompensated Gyro Tilt Drift")
    ax.plot(t, tel["att_err_deg"], color="#39c5cf", lw=1.8, label="ES-EKF Attitude Error")
    ax.plot(t, th3_deg, color="#58a6ff", lw=1.3, ls="--", label="ES-EKF 3-sigma Bound")
    shade_events(ax)
    ax.set_title("Attitude Estimation Error & Gyro-Bias Compensation")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Attitude Error [deg]")
    ax.grid(True)
    ax.legend(loc="upper left", fontsize=8.0)

    # Panel 4: Online IMU Bias Convergence & 15-DOF NEES
    ax = axes[1, 1]
    ba_norm = np.sqrt(tel["ba_x"] ** 2 + tel["ba_y"] ** 2 + tel["ba_z"] ** 2)
    bg_norm = np.sqrt(tel["bg_x"] ** 2 + tel["bg_y"] ** 2 + tel["bg_z"] ** 2) * (180.0 / np.pi) * 3600.0
    ax.plot(t, tel["nees_15"], color="#58a6ff", lw=1.6, label="15-DOF NEES")
    ax.axhspan(10.5, 21.0, color="#3fb950", alpha=0.14, label="95% Consistency Band [10.5, 21.0]")
    ax.axhline(15.0, color="#3fb950", ls="--", lw=1.2, label="Ideal NEES = 15.0")
    shade_events(ax)
    ax2 = ax.twinx()
    ax2.plot(t, ba_norm * 1000.0, color="#d29922", lw=1.5, ls="-.", label="Est. |b_a| [mm/s^2]")
    ax2.plot(t, bg_norm, color="#f778ba", lw=1.3, ls=":", label="Est. |b_g| [deg/h]")
    ax2.set_ylabel("Estimated Bias Magnitude", color="#d29922")
    ax.set_title("15-DOF Filter NEES Consistency & Online Bias Estimates")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("15-DOF NEES")
    ax.set_ylim(0.0, max(32.0, float(np.percentile(tel["nees_15"], 98) * 1.15)))
    ax.grid(True)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=7.6)

    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_monte_carlo_cep(lqr: dict[str, np.ndarray], out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.2), dpi=220, constrained_layout=True)
    landed = lqr["landed"].astype(bool)
    bo = lqr["has_blackout"].astype(bool)
    rad = lqr["radial_error"]
    spd = lqr["touchdown_speed"]
    rad_ok = np.sort(rad[landed])

    cep50 = float(np.percentile(rad_ok, 50))
    cep90 = float(np.percentile(rad_ok, 90))
    cep99 = float(np.percentile(rad_ok, 99))

    # Panel 1: 60 m Initial Dispersion Disc colored by outcome
    ax = axes[0, 0]
    pad_circle = Circle((0.0, 0.0), 60.0, fill=False, edgecolor="#58a6ff", ls="--", lw=1.4, label="60 m Divert Envelope")
    ax.add_patch(pad_circle)
    sc = ax.scatter(lqr["x0"][landed], lqr["y0"][landed], c=rad[landed],
                    cmap="viridis", s=20, alpha=0.85, vmin=0.0, vmax=2.5, label="Landed")
    if np.any(~landed):
        ax.scatter(lqr["x0"][~landed], lqr["y0"][~landed], color="#f85149", marker="x", s=45, lw=1.8, label="Failed")
    cbar = fig.colorbar(sc, ax=ax)
    cbar.set_label("Touchdown Radial Error [m]")
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(-68, 68)
    ax.set_ylim(-68, 68)
    ax.set_title(f"Initial Dispersion Footprint (N={len(rad)}, {100.0 * np.mean(landed):.1f}% Landed)")
    ax.set_xlabel("Initial East X0 [m]")
    ax.set_ylabel("Initial North Y0 [m]")
    ax.grid(True)
    ax.legend(loc="upper right", fontsize=8.2)

    # Panel 2: Radial Error CDF with CEP50 / CEP90 / CEP99
    ax = axes[0, 1]
    cdf = np.linspace(1.0 / len(rad_ok), 100.0, len(rad_ok))
    ax.plot(rad_ok, cdf, color="#39c5cf", lw=2.3, label="LQR Landing Radial Error CDF")
    for val, pct, col in [(cep50, 50, "#3fb950"), (cep90, 90, "#d29922"), (cep99, 99, "#ff7b72")]:
        ax.axvline(val, color=col, ls="--", lw=1.5, label=f"CEP{pct} = {val:.3f} m")
        ax.scatter([val], [pct], color=col, s=40, zorder=5)
    ax.set_title("Circular Error Probable (CEP) Distribution")
    ax.set_xlabel("Touchdown Radial Error [m]")
    ax.set_ylabel("Cumulative Percentage [%]")
    ax.set_xlim(0.0, max(2.8, cep99 * 1.15))
    ax.set_ylim(0.0, 102.0)
    ax.grid(True)
    ax.legend(loc="lower right", fontsize=8.5)

    # Panel 3: Touchdown Radial Error vs Touchdown Speed
    ax = axes[1, 0]
    mask_gps = landed & (~bo)
    mask_bo = landed & bo
    ax.scatter(rad[mask_gps], spd[mask_gps], color="#39c5cf", s=18, alpha=0.65, label="Full GPS (Landed)")
    ax.scatter(rad[mask_bo], spd[mask_bo], color="#d29922", s=28, alpha=0.85, marker="^", label="5 s GPS Blackout (Landed)")
    ax.axvline(2.0, color="#3fb950", ls="--", lw=1.3, label="Nominal Spec (r < 2 m, v < 1.5 m/s)")
    ax.axhline(1.5, color="#3fb950", ls="--", lw=1.3)
    ax.set_title("Touchdown Dispersion: Radial Error vs. Impact Speed")
    ax.set_xlabel("Touchdown Radial Error [m]")
    ax.set_ylabel("Touchdown Speed [m/s]")
    ax.set_xlim(0.0, max(3.0, float(np.percentile(rad[landed], 99) * 1.15)))
    ax.set_ylim(0.0, max(2.2, float(np.percentile(spd[landed], 99) * 1.15)))
    ax.grid(True)
    ax.legend(loc="upper right", fontsize=8.2)

    # Panel 4: Touchdown Tilt & Propellant Margin Histograms
    ax = axes[1, 1]
    tilts = lqr["touchdown_tilt_deg"][landed]
    ax.hist(tilts, bins=28, color="#a371f7", alpha=0.78, edgecolor="#0d1117", label="Touchdown Tilt [deg]")
    ax.axvline(float(np.mean(tilts)), color="#39c5cf", ls="--", lw=1.8,
               label=f"Mean = {np.mean(tilts):.2f} deg, P95 = {np.percentile(tilts, 95):.2f} deg")
    ax.axvline(5.0, color="#ff7b72", ls=":", lw=1.6, label="5.0 deg Tilt Bound")
    ax.set_title("Touchdown Attitude Alignment Distribution (LQR)")
    ax.set_xlabel("Touchdown Tilt [deg]")
    ax.set_ylabel("Flight Count")
    ax.grid(True)
    ax.legend(loc="upper right", fontsize=8.2)

    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_lqr_vs_pid(
    lqr: dict[str, np.ndarray],
    pid: dict[str, np.ndarray],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.2), dpi=220, constrained_layout=True)

    lqr_ok = lqr["landed"].astype(bool)
    pid_ok = pid["landed"].astype(bool)

    # Panel 1: Landing Success Rate vs Initial Tilt Bin
    ax = axes[0, 0]
    bins = [(0.0, 3.0), (3.0, 6.0), (6.0, 10.0), (10.0, 15.1)]
    labels = ["0-3 deg", "3-6 deg", "6-10 deg", "10-15 deg"]
    lqr_rates, pid_rates = [], []
    for lo, hi in bins:
        m = (lqr["tilt0_deg"] >= lo) & (lqr["tilt0_deg"] < hi)
        lqr_rates.append(100.0 * np.mean(lqr_ok[m]) if np.any(m) else 0.0)
        pid_rates.append(100.0 * np.mean(pid_ok[m]) if np.any(m) else 0.0)
    x = np.arange(len(labels))
    w = 0.36
    b1 = ax.bar(x - w / 2, lqr_rates, width=w, color="#39c5cf", label=f"DARE LQR ({100*np.mean(lqr_ok):.1f}% overall)")
    b2 = ax.bar(x + w / 2, pid_rates, width=w, color="#f85149", label=f"Fixed PID ({100*np.mean(pid_ok):.1f}% overall)")
    for bars in (b1, b2):
        for rect in bars:
            h = rect.get_height()
            ax.text(rect.get_x() + rect.get_width() / 2, h + 1.5, f"{h:.0f}%",
                    ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 114)
    ax.set_title("Landing Success Rate by Initial Attitude Perturbation")
    ax.set_xlabel("Initial Tilt Bin")
    ax.set_ylabel("Landing Success Rate [%]")
    ax.grid(True, axis="y")
    ax.legend(loc="upper right", fontsize=8.2)

    # Panel 2: Landing Success Rate vs Peak Gust Bin
    ax = axes[0, 1]
    gbins = [(0.0, 4.0), (4.0, 8.0), (8.0, 12.0), (12.0, 16.1)]
    glabels = ["0-4 m/s", "4-8 m/s", "8-12 m/s", "12-16 m/s"]
    lqr_gr, pid_gr = [], []
    for lo, hi in gbins:
        m = (lqr["gust_peak"] >= lo) & (lqr["gust_peak"] < hi)
        lqr_gr.append(100.0 * np.mean(lqr_ok[m]) if np.any(m) else 0.0)
        pid_gr.append(100.0 * np.mean(pid_ok[m]) if np.any(m) else 0.0)
    b1 = ax.bar(x - w / 2, lqr_gr, width=w, color="#39c5cf", label="DARE LQR")
    b2 = ax.bar(x + w / 2, pid_gr, width=w, color="#f85149", label="Fixed PID")
    for bars in (b1, b2):
        for rect in bars:
            h = rect.get_height()
            ax.text(rect.get_x() + rect.get_width() / 2, h + 1.5, f"{h:.0f}%",
                    ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(glabels)
    ax.set_ylim(0, 114)
    ax.set_title("Landing Success Rate by Discrete Wind Gust Peak")
    ax.set_xlabel("1-Cosine Wind Gust Peak")
    ax.set_ylabel("Landing Success Rate [%]")
    ax.grid(True, axis="y")
    ax.legend(loc="upper right", fontsize=8.2)

    # Panel 3: Radial Error CDF (Landed Runs)
    ax = axes[1, 0]
    r_lqr = np.sort(lqr["radial_error"][lqr_ok])
    ax.plot(r_lqr, np.linspace(0, 100, len(r_lqr)), color="#39c5cf", lw=2.2,
            label=f"LQR (CEP50={np.median(r_lqr):.3f} m)")
    if np.any(pid_ok):
        r_pid = np.sort(pid["radial_error"][pid_ok])
        ax.plot(r_pid, np.linspace(0, 100, len(r_pid)), color="#f85149", lw=2.2, ls="--",
                label=f"PID (CEP50={np.median(r_pid):.3f} m)")
    ax.set_title("Touchdown Radial Error CDF (Successful Landings)")
    ax.set_xlabel("Touchdown Radial Error [m]")
    ax.set_ylabel("Cumulative Percentage [%]")
    ax.set_xlim(0.0, 5.0)
    ax.grid(True)
    ax.legend(loc="lower right", fontsize=8.5)

    # Panel 4: Touchdown Speed vs Tilt Scatter (LQR vs PID)
    ax = axes[1, 1]
    ax.scatter(lqr["touchdown_tilt_deg"][lqr_ok], lqr["touchdown_speed"][lqr_ok],
               color="#39c5cf", s=16, alpha=0.65, label=f"LQR (n={np.sum(lqr_ok)})")
    if np.any(pid_ok):
        ax.scatter(pid["touchdown_tilt_deg"][pid_ok], pid["touchdown_speed"][pid_ok],
                   color="#f85149", s=26, alpha=0.8, marker="s", label=f"PID (n={np.sum(pid_ok)})")
    ax.set_title("Touchdown Envelope: Impact Speed vs. Residual Tilt")
    ax.set_xlabel("Touchdown Tilt [deg]")
    ax.set_ylabel("Touchdown Speed [m/s]")
    ax.grid(True)
    ax.legend(loc="upper left", fontsize=8.5)

    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate hopper-gnc validation charts.")
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("docs/charts"))
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    setup_style()

    tel = load_csv(args.data / "flight_telemetry.csv")
    lqr = load_csv(args.data / "monte_carlo_lqr.csv")
    pid = load_csv(args.data / "monte_carlo_pid.csv")

    plot_trajectory_3d(tel, args.out / "trajectory_3d.png")
    plot_ekf_covariance(tel, args.out / "ekf_covariance.png")
    plot_monte_carlo_cep(lqr, args.out / "monte_carlo_cep.png")
    plot_lqr_vs_pid(lqr, pid, args.out / "lqr_vs_pid.png")
    print(f"Saved 4 charts to {args.out}")


if __name__ == "__main__":
    main()
