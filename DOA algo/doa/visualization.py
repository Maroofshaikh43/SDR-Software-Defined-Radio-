"""
doa/visualization.py
====================
Live matplotlib visualization for the DOA engine.

Layout
------
    ┌──────────────────────────┬──────────────────┐
    │                          │  Algorithm       │
    │    Radar Gauge           │  Metrics text    │
    │    (polar axes)          │  (right panel)   │
    │                          ├──────────────────┤
    │                          │  Spectrum plot   │
    │                          │  (beam/MVDR/MUSIC│
    └──────────────────────────┴──────────────────┘

The polar gauge is unchanged from the original code (needle + confidence
cone).  The right panel adds algorithm name, confidence %, phase difference,
SNR, correlation, RSSI bars, and the pseudo-spectrum.
"""
from __future__ import annotations

import logging
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

try:
    import matplotlib
    matplotlib.use("TkAgg")
    import matplotlib.pyplot as plt
    import matplotlib.gridspec as gridspec
    from matplotlib.patches import Arc, Polygon
    _MATPLOTLIB_AVAILABLE = True
except Exception as exc:
    logger.warning("matplotlib not available: %s", exc)
    _MATPLOTLIB_AVAILABLE = False

# Guard: import only what we need from matplotlib inside the class


class DOAVisualizer:
    """
    Live DOA visualization window.

    Keeps the original radar-gauge look while adding metrics and spectra.

    Parameters
    ----------
    antenna_angles : tuple
        Nominal DOA angles for left and right antennas (degrees).
    scan_angles : np.ndarray
        Scan angle array used by spectral algorithms (for spectrum x-axis).
    """

    def __init__(
        self,
        antenna_angles: tuple = (-45.0, 45.0),
        scan_angles: Optional[np.ndarray] = None,
    ) -> None:
        self.available = _MATPLOTLIB_AVAILABLE
        if not self.available:
            return

        if scan_angles is None:
            scan_angles = np.linspace(-90.0, 90.0, 361)
        self._scan = scan_angles
        self._ant_angles = antenna_angles

        self._fig = None
        self._built = False

    def build(self) -> bool:
        """
        Build the figure.  Returns True if successful.
        Call once before the first update().
        """
        if not self.available:
            return False
        try:
            plt.ion()
            self._fig = plt.figure(figsize=(12, 6), facecolor="#1a1a2e")
            self._fig.canvas.manager.set_window_title("DOA Drone Tracker")

            # ── Grid: left (polar) | right top (metrics) | right bottom (spectrum)
            gs = gridspec.GridSpec(
                2, 2,
                width_ratios=[1.5, 1],
                height_ratios=[1, 1],
                left=0.05, right=0.97,
                top=0.93, bottom=0.08,
                hspace=0.35, wspace=0.35,
            )

            # ── Polar radar gauge (spans both rows on the left) ───────────
            self._ax_radar = self._fig.add_subplot(
                gs[:, 0], projection="polar", facecolor="#0d0d1a"
            )
            self._setup_radar()

            # ── Metrics text panel (top right) ────────────────────────────
            self._ax_metrics = self._fig.add_subplot(gs[0, 1])
            self._ax_metrics.set_facecolor("#0d0d1a")
            self._ax_metrics.axis("off")
            self._metrics_text = self._ax_metrics.text(
                0.05, 0.95, "",
                transform=self._ax_metrics.transAxes,
                va="top", ha="left",
                fontsize=9, family="monospace",
                color="#e0e0e0",
            )

            # ── Spectrum plot (bottom right) ──────────────────────────────
            self._ax_spec = self._fig.add_subplot(gs[1, 1])
            self._ax_spec.set_facecolor("#0d0d1a")
            self._ax_spec.set_xlabel("Angle (deg)", color="#a0a0c0", fontsize=8)
            self._ax_spec.set_ylabel("Power (norm.)", color="#a0a0c0", fontsize=8)
            self._ax_spec.tick_params(colors="#a0a0c0", labelsize=7)
            for spine in self._ax_spec.spines.values():
                spine.set_edgecolor("#444466")
            self._spec_line, = self._ax_spec.plot(
                self._scan, np.zeros_like(self._scan),
                color="#4fc3f7", linewidth=1.2, label="Spectrum"
            )
            self._spec_vline = self._ax_spec.axvline(
                0.0, color="#ff5252", linewidth=1.5, linestyle="--", label="DOA"
            )
            self._ax_spec.set_xlim(-90, 90)
            self._ax_spec.set_ylim(0, 1.05)
            self._ax_spec.legend(fontsize=7, facecolor="#1a1a2e", labelcolor="#e0e0e0", loc="upper right")
            self._spec_title = self._ax_spec.set_title("Spectrum", color="#a0a0c0", fontsize=8)

            self._fig.canvas.draw_idle()
            self._built = True
            return True
        except Exception as exc:
            logger.error("Could not build visualization: %s", exc)
            self.available = False
            return False

    def _setup_radar(self) -> None:
        """Configure the polar radar gauge (matches original look)."""
        ax = self._ax_radar
        ax.set_theta_zero_location("N")
        ax.set_theta_direction(-1)
        ax.set_thetamin(-90)
        ax.set_thetamax(90)
        ax.set_rlim(0, 1)
        ax.set_xticklabels([])
        ax.set_yticklabels([])
        ax.grid(False)

        # Manual angle labels
        for a in range(-90, 91, 30):
            rad = np.radians(a)
            ax.text(
                np.sin(rad) * 1.1, np.cos(rad) * 1.1,
                f"{a}°", ha="center", va="center",
                fontsize=8, weight="bold", color="#c0c0e0",
            )

        # Minor ticks every 10°
        for a in range(-90, 91, 10):
            if a % 30 == 0:
                continue
            rad = np.radians(a)
            ax.plot(
                [np.sin(rad) * 0.96, np.sin(rad) * 1.0],
                [np.cos(rad) * 0.96, np.cos(rad) * 1.0],
                color="#444466", linewidth=0.8,
            )

        # Antenna position markers
        for angle, label in zip(self._ant_angles, ["L", "R"]):
            rad = np.radians(angle)
            ax.text(
                np.sin(rad) * 0.80, np.cos(rad) * 0.80,
                label, ha="center", va="center",
                fontsize=9, color="#64b5f6", weight="bold",
            )

        # Background arc
        arc = Arc(
            (0, 0), 2.0, 2.0,
            theta1=-90, theta2=90,
            linewidth=2, color="#2a2a5a", fill=False,
        )
        ax.add_patch(arc)

        # Confidence cone (starts invisible)
        self._cone = Polygon(
            np.zeros((4, 2)), closed=True,
            facecolor="#3d5af1", edgecolor="none", alpha=0.45, zorder=2,
        )
        ax.add_patch(self._cone)
        self._cone.set_visible(False)

        # Needle
        self._needle, = ax.plot(
            [0, 0], [0, 0],
            color="#ff4444", linewidth=3,
            solid_capstyle="round", zorder=3,
        )
        self._needle.set_visible(False)

        # Centre dot
        ax.plot(0, 0, "o", color="#ffffff", markersize=5, zorder=4)

        # Primary info text (angle + label)
        self._info_text = ax.text(
            0, 0.22, "",
            ha="center", va="center",
            fontsize=13, weight="bold", color="#ffffff", zorder=5,
        )

        # Secondary info (Kalman angle + algorithm)
        self._sub_text = ax.text(
            0, -0.20, "",
            ha="center", va="center",
            fontsize=8, color="#a0a0d0", zorder=5,
        )

        self._ax_radar.set_facecolor("#0d0d1a")

    # ── Public update method ──────────────────────────────────────────────
    def update(
        self,
        angle_deg: float,
        filtered_angle_deg: float,
        confidence: float,
        label: str,
        algo_name: str,
        rssi_left: float,
        rssi_right: float,
        snr_db: float,
        phase_diff_rad: float,
        phase_var: float,
        correlation: float,
        quality_score: float,
        spectrum: Optional[np.ndarray],
        spectrum_label: str = "Spectrum",
        target_detected: bool = True,
    ) -> None:
        """
        Update all visualization elements.

        Parameters
        ----------
        angle_deg         : raw DOA estimate (degrees).
        filtered_angle_deg: Kalman-filtered DOA (degrees).
        confidence        : algorithm confidence (0–1).
        label             : classifier label string.
        algo_name         : selected algorithm name.
        rssi_left / right : per-channel RSSI (dBFS).
        snr_db            : SNR in dB.
        phase_diff_rad    : measured Δφ (radians).
        phase_var         : phase circular variance (0–1).
        correlation       : cross-channel coherence (0–1).
        quality_score     : composite quality 0–1.
        spectrum          : pseudo-spectrum array or None.
        spectrum_label    : title for spectrum plot.
        target_detected   : show needle and data only when True.
        """
        if not self.available or not self._built:
            return
        try:
            self._update_radar(
                angle_deg, filtered_angle_deg, confidence,
                label, algo_name, target_detected,
            )
            self._update_metrics(
                algo_name, confidence, label,
                rssi_left, rssi_right, snr_db,
                phase_diff_rad, phase_var, correlation,
                quality_score, filtered_angle_deg, angle_deg,
                target_detected,
            )
            self._update_spectrum(spectrum, angle_deg, spectrum_label, target_detected)

            self._fig.canvas.draw_idle()
            self._fig.canvas.flush_events()
        except Exception as exc:
            logger.debug("Visualization update error: %s", exc)

    def clear(self) -> None:
        """Hide all live elements (called when no signal detected)."""
        if not self.available or not self._built:
            return
        try:
            self._needle.set_visible(False)
            self._cone.set_visible(False)
            self._info_text.set_text("No signal")
            self._sub_text.set_text("")
            self._metrics_text.set_text("")
            self._spec_line.set_ydata(np.zeros_like(self._scan))
            self._spec_vline.set_xdata([0.0])
            self._spec_title.set_text("Spectrum — No Signal")
            self._ax_radar.set_title("No drone signal detected", color="#888888", pad=10)
            self._fig.canvas.draw_idle()
            self._fig.canvas.flush_events()
        except Exception as exc:
            logger.debug("Visualization clear error: %s", exc)

    # ── Internal update helpers ───────────────────────────────────────────
    def _update_radar(
        self,
        raw_deg: float,
        filt_deg: float,
        confidence: float,
        label: str,
        algo: str,
        detected: bool,
    ) -> None:
        ax = self._ax_radar

        if not detected:
            self._needle.set_visible(False)
            self._cone.set_visible(False)
            self._info_text.set_text("No signal")
            self._sub_text.set_text("")
            ax.set_title("No drone signal", color="#666688", pad=10)
            return

        # Needle at filtered angle
        rad = np.radians(filt_deg)
        nx = np.sin(rad) * 0.93
        ny = np.cos(rad) * 0.93
        self._needle.set_data([0, nx], [0, ny])
        self._needle.set_visible(True)

        # Confidence cone (tapered wedge around needle)
        cone_verts = _build_cone(filt_deg, confidence)
        self._cone.set_xy(cone_verts)
        self._cone.set_visible(True)

        self._info_text.set_text(f"{filt_deg:+.1f}°\n{label}\n{confidence*100:.0f}% conf")
        self._sub_text.set_text(f"raw={raw_deg:+.1f}°  algo={algo}")
        ax.set_title(f"DOA — {label}  ({algo})", color="#9090cc", pad=10)

    def _update_metrics(
        self,
        algo: str,
        conf: float,
        label: str,
        rssi_l: float,
        rssi_r: float,
        snr: float,
        dphi: float,
        pvar: float,
        corr: float,
        qscore: float,
        filt_angle: float,
        raw_angle: float,
        detected: bool,
    ) -> None:
        if not detected:
            self._metrics_text.set_text("— No target —")
            return

        dphi_deg = float(np.degrees(dphi))
        lines = [
            f"Algorithm : {algo}",
            f"Confidence: {conf*100:.1f}%",
            f"",
            f"Raw angle : {raw_angle:+.2f}°",
            f"Kalman    : {filt_angle:+.2f}°",
            f"Phase Δφ  : {dphi_deg:+.2f}° ({dphi:.4f} rad)",
            f"Phase var : {pvar:.4f}",
            f"",
            f"SNR       : {snr:.1f} dB",
            f"Coherence : {corr:.3f}",
            f"Quality   : {qscore:.3f}",
            f"",
            f"RSSI Left : {rssi_l:.1f} dBFS",
            f"RSSI Right: {rssi_r:.1f} dBFS",
            f"Class     : {label}",
        ]
        self._metrics_text.set_text("\n".join(lines))

    def _update_spectrum(
        self,
        spectrum: Optional[np.ndarray],
        angle_deg: float,
        title: str,
        detected: bool,
    ) -> None:
        if spectrum is None or not detected:
            self._spec_line.set_ydata(np.zeros_like(self._scan))
            self._spec_title.set_text("Spectrum — waiting")
            return

        spec = np.asarray(spectrum, dtype=float)
        if len(spec) == len(self._scan):
            # Normalise to [0, 1] for display
            s_max = max(float(np.max(spec)), 1e-30)
            self._spec_line.set_ydata(spec / s_max)
        else:
            self._spec_line.set_ydata(np.zeros_like(self._scan))

        self._spec_vline.set_xdata([angle_deg])
        self._spec_title.set_text(title)


# ── Confidence cone geometry (identical logic to original code) ────────────────
def _build_cone(
    angle_deg: float,
    confidence: float,
    length: float = 0.90,
    min_half_deg: float = 2.0,
    max_half_deg: float = 18.0,
    n_points: int = 24,
) -> np.ndarray:
    """
    Build polygon vertices for the tapered confidence cone.

    The cone is widest at mid-length (sine-shaped radial profile) and
    narrow near the origin and tip.  Width scales with (1 − confidence):
    high confidence = thin sliver; low confidence = wide fan.
    """
    confidence = float(np.clip(confidence, 0.0, 1.0))
    half_deg_peak = max_half_deg - (max_half_deg - min_half_deg) * confidence
    rad = np.radians(angle_deg)
    x_tip = length * np.sin(rad)
    y_tip = length * np.cos(rad)

    t = np.linspace(0.0, 1.0, n_points)
    half_w_rad = np.radians(half_deg_peak * np.sin(np.pi * t))

    theta_c = t * x_tip
    r_c = t * y_tip

    left_pts = np.column_stack([theta_c - half_w_rad, r_c])
    right_pts = np.column_stack([theta_c + half_w_rad, r_c])
    return np.vstack([left_pts, right_pts[::-1]])
