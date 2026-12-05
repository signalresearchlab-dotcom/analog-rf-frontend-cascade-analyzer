#!/usr/bin/env python3
"""
Signal Research Lab — Analog RF Receiver Front-End Cascade Analyzer
Computes Friis Cascaded Noise Figure (NF), System Sensitivity (MDS),
Cascaded IIP3, Spurious-Free Dynamic Range (SFDR), and Two-Tone IMD3 Spectrum.
"""
from __future__ import annotations
import json, math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def run_analog_rf_cascade() -> dict:
    # 4-Stage Analog RF Receiver Front-End (1.5 GHz L-Band Front-End)
    stages = [
        {"name": "1. Preselect SAW BPF", "gain_db": -1.5, "nf_db": 1.5, "iip3_dbm": 45.0},
        {"name": "2. GaAs pHEMT LNA",    "gain_db": 18.0, "nf_db": 0.9, "iip3_dbm": 5.0},
        {"name": "3. Image-Reject BPF",  "gain_db": -2.0, "nf_db": 2.0, "iip3_dbm": 40.0},
        {"name": "4. Gilbert-Cell Mixer","gain_db": 7.5,  "nf_db": 8.5, "iip3_dbm": 12.0},
    ]

    # 1. Friis Cascaded Noise Figure & Gain
    f_total = 0.0
    g_cum_lin = 1.0
    g_cum_db = 0.0
    stage_nf_contrib = []

    for idx, st in enumerate(stages):
        g_lin = 10.0 ** (st["gain_db"] / 10.0)
        f_lin = 10.0 ** (st["nf_db"] / 10.0)
        contrib = (f_lin - 1.0) / g_cum_lin if idx > 0 else f_lin
        stage_nf_contrib.append(contrib)
        f_total += contrib
        g_cum_lin *= g_lin
        g_cum_db += st["gain_db"]

    nf_total_db = 10.0 * math.log10(f_total)

    # 2. Cascaded Input IP3 (IIP3)
    inv_iip3_sum = 0.0
    g_prev_lin = 1.0
    for st in stages:
        iip3_mw = 10.0 ** (st["iip3_dbm"] / 10.0)
        inv_iip3_sum += g_prev_lin / iip3_mw
        g_prev_lin *= 10.0 ** (st["gain_db"] / 10.0)

    iip3_total_dbm = 10.0 * math.log10(1.0 / inv_iip3_sum)
    p1db_in_dbm = iip3_total_dbm - 9.6

    # 3. Minimum Detectable Signal (MDS) & SFDR for 1 MHz IF Bandwidth
    bw_hz = 1.0e6
    noise_floor_dbm = -174.0 + 10.0 * math.log10(bw_hz) + nf_total_db
    mds_dbm = noise_floor_dbm + 10.0  # 10 dB required SNR
    sfdr_db = (2.0 / 3.0) * (iip3_total_dbm - noise_floor_dbm)

    # 4. Two-Tone Input Sweep (-60 dBm to -10 dBm) & IMD3 Spectrum at Pin = -25 dBm
    pin_sweep = np.linspace(-60.0, -5.0, 200)
    pout_fund = pin_sweep + g_cum_db
    pout_imd3 = 3.0 * pin_sweep - 2.0 * iip3_total_dbm + g_cum_db

    # Synthesize Two-Tone IF Spectrum (f1 = 10.0 MHz, f2 = 10.4 MHz -> IMD3 at 9.6 & 10.8 MHz)
    fs = 40.0e6
    n_smp = 16384
    t = np.arange(n_smp) / fs
    pin_test_dbm = -25.0
    pout_f_dbm = pin_test_dbm + g_cum_db
    pout_i3_dbm = 3.0 * pin_test_dbm - 2.0 * iip3_total_dbm + g_cum_db

    a_f = 10.0 ** (pout_f_dbm / 20.0)
    a_i3 = 10.0 ** (pout_i3_dbm / 20.0)
    rng = np.random.default_rng(2026)
    sig = (
        a_f * (np.cos(2 * np.pi * 10.0e6 * t) + np.cos(2 * np.pi * 10.4e6 * t))
        + a_i3 * (np.cos(2 * np.pi * 9.6e6 * t) + np.cos(2 * np.pi * 10.8e6 * t))
    )
    # Add thermal noise floor scaled to 1 MHz reference
    nf_out_dbm = noise_floor_dbm + g_cum_db
    noise_rms = (10.0 ** (nf_out_dbm / 20.0)) * math.sqrt(fs / (2.0 * bw_hz))
    sig += noise_rms * rng.standard_normal(n_smp)

    spec = np.abs(np.fft.rfft(sig * np.hanning(n_smp))) * 2.0 / (n_smp * 0.5)
    spec_dbm = 20.0 * np.log10(spec + 1e-18)
    freqs_mhz = np.fft.rfftfreq(n_smp, d=1.0 / fs) / 1e6

    # Generate 4-Panel Analog RF Hardware Dashboard
    out_dir = Path("results")
    out_dir.mkdir(parents=True, exist_ok=True)
    fig, axs = plt.subplots(2, 2, figsize=(14.5, 9.5), facecolor="#0b1320")
    for ax in axs.flat:
        ax.set_facecolor("#111c2e")
        ax.tick_params(colors="#94a3b8")
        ax.grid(True, linestyle="--", alpha=0.25, color="#64748b")

    # Panel 1: Stage-by-Stage Cumulative Gain & Noise Figure
    names = [s["name"] for s in stages]
    cum_gains = np.cumsum([s["gain_db"] for s in stages])
    cum_nfs = [10.0 * math.log10(sum(stage_nf_contrib[:i+1])) for i in range(len(stages))]
    x_idx = np.arange(len(stages))
    axs[0, 0].bar(x_idx - 0.18, cum_gains, width=0.35, color="#38bdf8", label="Cumulative Gain (dB)")
    axs[0, 0].bar(x_idx + 0.18, cum_nfs, width=0.35, color="#f43f5e", label="Friis Noise Figure (dB)")
    axs[0, 0].set_xticks(x_idx)
    axs[0, 0].set_xticklabels(names, rotation=12, fontsize=8.5)
    axs[0, 0].set_title(f"1. Analog Front-End Cascade (Gain: {g_cum_db:.1f} dB | Total NF: {nf_total_db:.2f} dB)", color="white", fontsize=10.5)
    axs[0, 0].set_ylabel("Decibels (dB)", color="#94a3b8")
    axs[0, 0].legend(facecolor="#0b1320", labelcolor="white", fontsize=8.5)

    # Panel 2: IIP3 & SFDR Intercept Point Sweep
    axs[0, 1].plot(pin_sweep, pout_fund, color="#10b981", lw=1.8, label="Fundamental Output (1:1 Slope)")
    axs[0, 1].plot(pin_sweep, pout_imd3, color="#f59e0b", lw=1.8, label="3rd-Order IMD3 Output (3:1 Slope)")
    axs[0, 1].axhline(nf_out_dbm, color="#94a3b8", linestyle="--", lw=1.0, label=f"Output Noise Floor ({nf_out_dbm:.1f} dBm)")
    axs[0, 1].scatter([iip3_total_dbm], [iip3_total_dbm + g_cum_db], color="#f43f5e", s=70, zorder=5, label=f"IIP3 = {iip3_total_dbm:.2f} dBm | SFDR = {sfdr_db:.1f} dB")
    axs[0, 1].set_ylim(-110, 40)
    axs[0, 1].set_title("2. Receiver Linearity (IIP3) & Spurious-Free Dynamic Range (SFDR)", color="white", fontsize=10.5)
    axs[0, 1].set_xlabel("Input Tone Power — Pin (dBm)", color="#94a3b8")
    axs[0, 1].set_ylabel("Output Power — Pout (dBm)", color="#94a3b8")
    axs[0, 1].legend(facecolor="#0b1320", labelcolor="white", fontsize=8.0)

    # Panel 3: Two-Tone IF Output Spectrum Showing Fundamental Tones & IMD3 Products
    zoom = (freqs_mhz >= 8.5) & (freqs_mhz <= 12.0)
    axs[1, 0].plot(freqs_mhz[zoom], spec_dbm[zoom], color="#38bdf8", lw=1.3)
    axs[1, 0].set_title(f"3. Two-Tone IF Spectrum at Pin = -25 dBm (IM3 Suppression: {pout_f_dbm - pout_i3_dbm:.1f} dBc)", color="white", fontsize=10.2)
    axs[1, 0].set_xlabel("IF Frequency (MHz)", color="#94a3b8")
    axs[1, 0].set_ylabel("Output Tone Power (dBm)", color="#94a3b8")

    # Panel 4: Noise Figure Contribution Breakdown Pie/Bar
    pct_nf = [100.0 * c / f_total for c in stage_nf_contrib]
    axs[1, 1].barh(names, pct_nf, color=["#f59e0b", "#10b981", "#64748b", "#38bdf8"], height=0.5)
    axs[1, 1].set_title("4. Friis Noise Factor Contribution by Hardware Stage (%)", color="white", fontsize=10.5)
    axs[1, 1].set_xlabel("Contribution to Total Receiver Noise (%)", color="#94a3b8")

    fig.suptitle("Signal Research Lab — Analog RF Front-End Cascade, Noise Figure & IIP3 Linearity Analyzer", color="white", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    out_png = out_dir / "analog_rf_cascade_dashboard.png"
    fig.savefig(out_png, dpi=180)
    plt.close(fig)

    report = {
        "system": "Analog RF Receiver Front-End Cascade (SAW BPF + GaAs LNA + Image BPF + Mixer)",
        "total_gain_db": round(g_cum_db, 2),
        "cascaded_noise_figure_db": round(nf_total_db, 2),
        "cascaded_iip3_dbm": round(iip3_total_dbm, 2),
        "input_p1db_dbm": round(p1db_in_dbm, 2),
        "sensitivity_mds_1mhz_dbm": round(mds_dbm, 2),
        "sfdr_1mhz_db": round(sfdr_db, 2),
    }
    (out_dir / "analog_rf_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report

if __name__ == "__main__":
    print(json.dumps(run_analog_rf_cascade(), indent=2))
