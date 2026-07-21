# -*- coding: utf-8 -*-

import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import hilbert, medfilt
from PyEMD import EMD
from obspy import read


def _ensure_dir(p):
    os.makedirs(p, exist_ok=True)
    return p


def decompose_signal(signal, fs, comp_label, out_dir, station_name="", filename_format=2):
    _ensure_dir(out_dir)
    emd = EMD()
    imfs = emd(signal)
    n_imf = imfs.shape[0]
    t = np.arange(len(signal)) / fs

    csv_paths = []
    if filename_format == 2:
        for i in range(n_imf):
            df = pd.DataFrame({"Time (s)": t, f"IMF{i+1}": imfs[i]})
            csv_name = f"{station_name}_{comp_label}_IMF{i+1}.csv"
            csv_path = os.path.join(out_dir, csv_name)
            df.to_csv(csv_path, index=False)
            csv_paths.append(csv_path)
    else:
        df = pd.DataFrame(imfs.T, columns=[f"IMF{i+1}" for i in range(n_imf)])
        df.insert(0, "Time (s)", t)
        csv_path = os.path.join(out_dir, f"IMF_{comp_label}.csv")
        df.to_csv(csv_path, index=False)
        csv_paths = [csv_path]

    npz_path = os.path.join(out_dir, f"IMF_{comp_label}.npz")
    np.savez(npz_path, imfs=imfs, fs=fs)

    plt.figure(figsize=(8, 1.2 * n_imf))
    for i, imf in enumerate(imfs):
        plt.subplot(n_imf, 1, i + 1)
        plt.plot(t, imf)
        plt.ylabel(f"IMF{i+1}")
    plt.xlabel("Time (s)")
    plt.suptitle(f"IMF Components - {comp_label}")
    png_path = os.path.join(out_dir, f"IMF_{comp_label}.png")
    plt.tight_layout()
    plt.savefig(png_path, dpi=150)
    plt.close()

    return imfs, csv_paths, npz_path, png_path


def compute_analytic_and_hilbert(signal, imfs, fs, comp_label, out_dir):
    analytic_dir = os.path.join(out_dir, "ANALYTIC")
    _ensure_dir(analytic_dir)
    n_imf = imfs.shape[0]
    t = np.arange(len(signal)) / fs

    all_freq = []
    all_amp = []
    log_lines = []

    for i in range(n_imf):
        imf = imfs[i]
        analytic = hilbert(imf)
        amp = np.abs(analytic)
        phase = np.unwrap(np.angle(analytic))
        inst_freq = np.diff(phase) / (2 * np.pi) * fs
        if len(inst_freq) == 0:
            inst_freq = np.array([0.0] * len(amp))
        else:
            inst_freq = np.append(inst_freq, inst_freq[-1])

        csv_path = os.path.join(analytic_dir, f"analytic_IMF{i+1}_{comp_label}.csv")
        pd.DataFrame({
            "Time (s)": t,
            "Amplitude": amp,
            "Instantaneous Frequency (Hz)": inst_freq
        }).to_csv(csv_path, index=False)

        log_lines.append(f"[IMF{i+1}] MeanFreq={np.nanmean(inst_freq):.4f} Hz | MaxAmp={np.nanmax(amp):.4e}")
        all_freq.extend(inst_freq)
        all_amp.extend(amp)

    log_path = os.path.join(analytic_dir, f"analytic_summary_{comp_label}.txt")
    with open(log_path, "w") as f:
        f.write("\n".join(log_lines))

    return t, np.array(all_freq), np.array(all_amp)


def compute_hilbert_spectrum(t, freq, amp, fs, comp_label, out_dir):
    _ensure_dir(out_dir)
    if len(t) == 0 or len(freq) == 0:
        raise ValueError("Empty time or freq array for HHS plotting.")
    repeats = max(1, int(np.ceil(len(freq) / len(t))))
    t_rep = np.tile(t, repeats)[:len(freq)]

    plt.figure(figsize=(8, 5))
    plt.hist2d(t_rep, freq, weights=amp, bins=(200, 200), cmap="jet")
    plt.xlabel("Time (s)")
    plt.ylabel("Frequency (Hz)")
    plt.title(f"Hilbert-Huang Spectrum (Total) - {comp_label}")
    plt.colorbar(label="Amplitude")
    png_path = os.path.join(out_dir, f"HHS_Total_{comp_label}.png")
    plt.tight_layout()
    plt.savefig(png_path, dpi=150)
    plt.close()
    return png_path


def compute_hhs_per_imf(imfs, fs, comp_label, out_dir):
    hhs_dir = os.path.join(out_dir, "HHS_PER_IMF")
    _ensure_dir(hhs_dir)
    t = np.arange(len(imfs[0])) / fs
    png_paths = []
    for i, imf in enumerate(imfs):
        analytic = hilbert(imf)
        amp = np.abs(analytic)
        phase = np.unwrap(np.angle(analytic))
        freq = np.diff(phase) / (2 * np.pi) * fs
        freq = np.append(freq, freq[-1])
        plt.figure(figsize=(8, 4))
        plt.hist2d(t, freq, weights=amp, bins=(200, 200), cmap="jet")
        plt.xlabel("Time (s)")
        plt.ylabel("Frequency (Hz)")
        plt.title(f"HHS IMF{i+1} - {comp_label}")
        plt.colorbar(label="Amplitude")
        plt.tight_layout()
        png_path = os.path.join(hhs_dir, f"HHS_IMF{i+1}_{comp_label}.png")
        plt.savefig(png_path, dpi=150)
        plt.close()
        png_paths.append(png_path)
    return png_paths


def process_component_pipeline_page2(main_folder, station, comp_label, fs=100.0):
    base_dir = os.path.join(main_folder, station)
    out_dir = os.path.join(base_dir, "OUTPUT_HHT", comp_label.upper())
    imf_dir = os.path.join(out_dir, "IMF")
    _ensure_dir(imf_dir)
    _ensure_dir(out_dir)

    trim_dir = os.path.join(base_dir, "TRIMMED")

    if not os.path.isdir(trim_dir):
        raise FileNotFoundError(f"TRIMMED folder not found in {base_dir}. "
                                "Make sure the data has been trimmed before processing.")

    mseed_file = None
    for f in os.listdir(trim_dir):
        up = f.upper()
        if up.endswith(".MSEED") and (
            up.endswith(f"{comp_label.upper()}.MSEED") or f"CH{comp_label.upper()}" in up
        ):
            mseed_file = os.path.join(trim_dir, f)
            break

    if not mseed_file:
        raise FileNotFoundError(f"No TRIMMED MSEED file found for component "
                                f"{comp_label} in {trim_dir}")

    st = read(mseed_file)
    tr = st[0]
    signal = tr.data.astype(float)
    fs = tr.stats.sampling_rate

    imfs, csv_imf, npz_imf, png_imf = decompose_signal(signal, fs, comp_label, imf_dir,
                                                       station_name=station, filename_format=2)

    t, freq, amp = compute_analytic_and_hilbert(signal, imfs, fs, comp_label, out_dir)

    hhs_total_png = compute_hilbert_spectrum(t, freq, amp, fs, comp_label, out_dir)

    hhs_imf_paths = compute_hhs_per_imf(imfs, fs, comp_label, out_dir)

    return {
        "source_file": mseed_file,
        "imf_dir": imf_dir,
        "imf_csv": csv_imf,
        "npz_imf": npz_imf,
        "imf_png": png_imf,
        "analytic_dir": os.path.join(out_dir, "ANALYTIC"),
        "hhs_total": hhs_total_png,
        "hhs_per_imf": hhs_imf_paths
    }


def reconstruct_selected_imfs(main_folder, station, selected_dict):
    base_dir = os.path.join(main_folder, station, "OUTPUT_HHT")
    recon_root = os.path.join(base_dir, "RECON")
    _ensure_dir(recon_root)

    meta_path_global = os.path.join(recon_root, "selected_imfs.json")
    if os.path.exists(meta_path_global):
        with open(meta_path_global, "r") as f:
            meta_global = json.load(f)
    else:
        meta_global = {}

    results = {}
    for comp, idxs in selected_dict.items():
        imf_dir = os.path.join(base_dir, comp, "IMF")
        if not os.path.exists(imf_dir):
            raise FileNotFoundError(f"IMF folder not found: {imf_dir}")

        imf_files = sorted([f for f in os.listdir(imf_dir) if f.lower().endswith(".csv")])
        if not imf_files:
            raise FileNotFoundError(f"No IMF CSV files found in {imf_dir}")

        imfs = []
        t = None
        for f in imf_files:
            df = pd.read_csv(os.path.join(imf_dir, f))
            if t is None:
                if "Time (s)" in df.columns:
                    t = df["Time (s)"].values
                    imfs.append(df.iloc[:, 1].values)
                else:
                    imfs.append(df.iloc[:, 0].values)
            else:
                if "Time (s)" in df.columns:
                    imfs.append(df.iloc[:, 1].values)
                else:
                    imfs.append(df.iloc[:, 0].values)

        imfs = np.array(imfs)
        selected_0 = [i - 1 for i in idxs if 1 <= i <= imfs.shape[0]]
        if not selected_0:
            raise ValueError(f"No valid IMF selected for {comp}")

        recon = np.sum(imfs[selected_0, :], axis=0)
        save_dir_comp = os.path.join(base_dir, comp, "RECON")
        _ensure_dir(save_dir_comp)
        out_csv = os.path.join(save_dir_comp, f"{station}_{comp}_RECON.csv")
        pd.DataFrame({"Time (s)": t, "Amplitude": recon}).to_csv(out_csv, index=False)
        results[comp] = out_csv

        meta_comp_path = os.path.join(save_dir_comp, "selected_imfs.json")
        with open(meta_comp_path, "w") as f:
            json.dump({"selected_imfs": idxs}, f, indent=2)

        meta_global[comp] = {"selected_imfs": idxs}

    with open(meta_path_global, "w") as f:
        json.dump(meta_global, f, indent=2)

    return results


def compute_marginal_spectrum(freqs, amps, fs, comp_label, out_dir, n_bins=200):
    _ensure_dir(out_dir)
    freqs = np.asarray(freqs)
    amps = np.asarray(amps)
    valid = (np.isfinite(freqs)) & (np.isfinite(amps)) & (freqs > 0)
    freqs = freqs[valid]
    amps = amps[valid]
    if freqs.size == 0:
        raise ValueError("No valid frequency/amplitude samples for marginal.")

    f_bins = np.linspace(0, fs / 2, n_bins + 1)
    energy = amps ** 2.0
    M = np.zeros(len(f_bins) - 1)
    for i in range(len(f_bins) - 1):
        mask = (freqs >= f_bins[i]) & (freqs < f_bins[i + 1])
        M[i] = np.sum(energy[mask]) if np.any(mask) else 0.0

    f_mid = 0.5 * (f_bins[:-1] + f_bins[1:])
    if np.sum(M) > 0:
        M_norm = M / np.sum(M)
    else:
        M_norm = M

    df_out = pd.DataFrame({"Freq (Hz)": f_mid, "Energy": M, "Normalized Energy": M_norm})
    csv_path = os.path.join(out_dir, f"Marginal_{comp_label}.csv")
    df_out.to_csv(csv_path, index=False)

    plt.figure(figsize=(7, 4))
    plt.plot(f_mid, M_norm, lw=1.5)
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Normalized Energy")
    plt.title(f"Marginal Spectrum ({comp_label})")
    plt.grid(True, alpha=0.4)
    png_path = os.path.join(out_dir, f"Marginal_{comp_label}.png")
    plt.tight_layout()
    plt.savefig(png_path, dpi=150)
    plt.close()

    return csv_path, f_mid, M_norm


def process_combined_signal_page4(main_folder, station, fs=100.0):
    base_dir = os.path.join(main_folder, station, "OUTPUT_HHT")
    recon_dir = os.path.join(base_dir, "RECON")
    meta_file = os.path.join(recon_dir, "selected_imfs.json")
    if not os.path.exists(meta_file):
        raise FileNotFoundError("selected_imfs.json not found — run Reconstruction in Page 3 first!")

    with open(meta_file, "r") as f:
        selected = json.load(f)

    marginal_root = os.path.join(base_dir, "MARGINAL")
    _ensure_dir(marginal_root)
    marginal_paths = {}

    for comp in ["Z", "N", "E"]:
        if comp not in selected or not selected[comp].get("selected_imfs"):
            print(f"[INFO] No IMF selected for {comp}, skipping.")
            continue

        analytic_dir = os.path.join(base_dir, comp, "ANALYTIC")
        if not os.path.exists(analytic_dir):
            print(f"[WARNING] ANALYTIC folder not found for {comp}, skipping.")
            continue

        all_amp = []
        all_freq = []
        for imf_id in selected[comp]["selected_imfs"]:
            csv_path = os.path.join(analytic_dir, f"analytic_IMF{imf_id}_{comp}.csv")
            if not os.path.exists(csv_path):
                print(f"[WARNING] Analytic CSV not found: {csv_path}")
                continue
            df = pd.read_csv(csv_path)
            df.columns = df.columns.str.strip()
            if "Amplitude" not in df.columns or "Instantaneous Frequency (Hz)" not in df.columns:
                print(f"[WARNING] Unexpected analytic CSV format: {csv_path}, skipping")
                continue
            all_amp.extend(df["Amplitude"].values)
            all_freq.extend(df["Instantaneous Frequency (Hz)"].values)

        if len(all_amp) == 0:
            print(f"[WARNING] No valid analytic data for {comp}, skipping.")
            continue

        out_dir = os.path.join(marginal_root, comp)
        _ensure_dir(out_dir)
        csv_path, _, _ = compute_marginal_spectrum(np.array(all_freq), np.array(all_amp), fs, comp, out_dir)
        marginal_paths[comp] = csv_path

    print("[OK] process_combined_signal_page4 finished.")
    return marginal_paths


def compute_hvsr_from_marginals(marginal_paths, base_dir, display_name="HVSR"):
    for comp in ["Z", "N", "E"]:
        if comp not in marginal_paths or not os.path.exists(marginal_paths[comp]):
            raise FileNotFoundError(f"Marginal file {comp} not found: {marginal_paths.get(comp)}")

    dfZ, dfN, dfE = (pd.read_csv(marginal_paths[c]) for c in ["Z", "N", "E"])

    if "Normalized Energy" in dfZ.columns:
        mZ, mN, mE = dfZ["Normalized Energy"].values, dfN["Normalized Energy"].values, dfE["Normalized Energy"].values
    elif "Energy" in dfZ.columns:
        mZ, mN, mE = dfZ["Energy"].values, dfN["Energy"].values, dfE["Energy"].values
    else:
        raise ValueError("Energy column not found in the marginal file.")

    f = dfZ.iloc[:, 0].values

    H = np.sqrt((mN + mE) / 2.0 + 1e-12)
    V = np.sqrt(mZ + 1e-12)
    HVSR = H / V

    mask = (f >= 0.2) & (f <= 15.0)
    f, HVSR = f[mask], np.clip(HVSR[mask], 0, 50)

    HVSR = medfilt(HVSR, kernel_size=7)
    HVSR = np.nan_to_num(HVSR, nan=0, posinf=0, neginf=0)

    idx_peak = np.argmax(HVSR)
    f0, A0 = f[idx_peak], HVSR[idx_peak]

    hvsr_dir = os.path.join(base_dir, "HVSR_RESULTS")
    os.makedirs(hvsr_dir, exist_ok=True)
    csv_path = os.path.join(hvsr_dir, f"{display_name}_HVSR.csv")
    pd.DataFrame({"Freq (Hz)": f, "HVSR": HVSR}).to_csv(csv_path, index=False)

    hv_path = os.path.join(hvsr_dir, f"{display_name}.hv")
    with open(hv_path, "w") as f_hv:
        f_hv.write("# HVSR curve from HHT marginal spectrum\n")
        f_hv.write("# Frequency(Hz)    H/V\n")
        for fi, hvi in zip(f, HVSR):
            f_hv.write(f"{fi:.6f}    {hvi:.6f}\n")

    plt.figure(figsize=(7.5, 5.5))
    plt.semilogx(f, HVSR, lw=2.0, color="#007ACC", label="HVSR Curve")
    plt.scatter(f0, A0, color='red', s=60, zorder=5, label=f"f₀ = {f0:.2f} Hz, A₀ = {A0:.2f}")
    plt.axvline(f0, color='gray', linestyle='--', linewidth=1.2, alpha=0.7)
    plt.title(f"HVSR Curve — {display_name}", fontsize=13, weight="bold", pad=10)
    plt.xlabel("Frequency (Hz)", fontsize=11)
    plt.ylabel("H/V Ratio", fontsize=11)
    plt.grid(True, which="both", linestyle="--", alpha=0.4)
    plt.legend(fontsize=9, loc="upper right")
    plt.xlim(0.1, 20)
    plt.ylim(0, max(A0 * 1.4, np.percentile(HVSR, 95)))
    plt.tight_layout()

    png_path = os.path.join(hvsr_dir, f"{display_name}_HVSR.png")
    plt.savefig(png_path, dpi=200, bbox_inches="tight")
    plt.close()

    with open(os.path.join(hvsr_dir, f"{display_name}_HVSR_f0_A0.txt"), "w") as f_out:
        f_out.write(f"f0 = {f0:.6f} Hz\nA0 = {A0:.6f}\n")

    return csv_path, png_path, hv_path, f0, A0
