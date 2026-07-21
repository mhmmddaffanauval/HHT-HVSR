# HHT-HVSR

**An Experimental Implementation of the Hilbert–Huang Transform for Horizontal-to-Vertical Spectral Ratio (HVSR) Analysis**

HHT-HVSR is a Python-based desktop application developed to perform Horizontal-to-Vertical Spectral Ratio (HVSR) analysis using the Hilbert–Huang Transform (HHT). The application provides an alternative to conventional FFT-based HVSR analysis by utilizing adaptive time-frequency decomposition, making it more suitable for analyzing nonlinear and non-stationary microtremor signals.

This software was developed as part of an undergraduate research project in Geophysical Engineering at Universitas Pembangunan Nasional "Veteran" Yogyakarta.

---

# GUI Preview

| Trimming | HHT Processing |
|----------------|-------------|
| <img src="docs/screenshots/1_En_GUI.png" width="400"> | <img src="docs/screenshots/2_En_GUI.png" width="400"> |

| Reconstruction | HVSR Result |
|------------------|-------------|
| <img src="docs/screenshots/3_En_GUI.png" width="400"> | <img src="docs/screenshots/4_En_GUI.png" width="400"> |

The graphical interface integrates the complete HHT-HVSR workflow into a single desktop application, allowing users to import data, perform preprocessing, compute the Hilbert Spectrum, generate HVSR curves, and export analysis results.

---

# Overview

HHT-HVSR is designed to simplify microtremor data processing through an interactive graphical interface while implementing the Hilbert–Huang Transform (HHT) as the core signal analysis method.

The software combines data preprocessing, Empirical Mode Decomposition (EMD), Hilbert Transform, Hilbert Spectrum analysis, HVSR computation, and visualization into a single application.

The objective is to provide researchers and students with an easy-to-use platform for investigating site characteristics from ambient vibration data.

---

# Scientific Motivation

This project was developed to investigate the applicability of the Hilbert–Huang Transform as an alternative signal processing approach for HVSR analysis of ambient vibration data. Rather than replacing conventional FFT-based methods, this implementation provides a research platform for exploring adaptive time-frequency analysis of nonlinear and non-stationary microtremor signals.

---

# Research Background

The Horizontal-to-Vertical Spectral Ratio (HVSR) method has become one of the most widely used passive seismic techniques for estimating the fundamental frequency (f₀) of a site and characterizing near-surface geological conditions.

Most existing HVSR software relies on the Fast Fourier Transform (FFT), which assumes that the analyzed signal is stationary and linear. However, ambient vibration (microtremor) signals often exhibit nonlinear and non-stationary characteristics due to varying environmental vibration sources and complex subsurface conditions.

The Hilbert–Huang Transform (HHT), introduced by Huang et al. (1998), provides an adaptive signal analysis framework through Empirical Mode Decomposition (EMD) followed by the Hilbert Transform. Unlike FFT, HHT does not require predefined basis functions and is capable of representing localized time-frequency characteristics more effectively.

This application was developed to investigate the implementation of HHT for HVSR analysis and to provide an alternative computational workflow for microtremor signal processing.

---

# Why Hilbert–Huang Transform?

Compared to conventional FFT-based HVSR analysis, HHT provides several advantages:

- Adaptive decomposition using Empirical Mode Decomposition (EMD)
- Suitable for nonlinear and non-stationary signals
- High-resolution time-frequency representation
- Better preservation of local signal characteristics
- Flexible selection of Intrinsic Mode Functions (IMFs)
- No predefined basis functions required

---

# Methodology

The HHT-HVSR application implements a complete processing workflow for microtremor data analysis using the Hilbert–Huang Transform (HHT). The workflow consists of the following stages:

1. **Data Import**
   - Import three-component ambient vibration (microtremor) recordings.

2. **Signal Preprocessing**
   - Apply signal trimming to remove unwanted portions of the recordings before analysis.

3. **Empirical Mode Decomposition (EMD)**
   - Decompose each signal into a finite set of Intrinsic Mode Functions (IMFs).

4. **IMF Selection**
   - Select the IMFs that best represent the microtremor signal for subsequent processing.

5. **Hilbert Transform**
   - Apply the Hilbert Transform to the selected IMFs to obtain instantaneous amplitude and instantaneous frequency.

6. **Hilbert Spectrum Analysis**
   - Construct the Hilbert Spectrum to investigate the signal's time-frequency characteristics.

7. **HVSR Computation**
   - Compute the Horizontal-to-Vertical Spectral Ratio (HVSR) using the processed signal components.

8. **Peak Identification**
   - Identify the dominant resonance frequency (f₀) from the HVSR curve.

9. **Visualization and Export**
   - Display analysis results and export figures or processed data for further interpretation.

---

# Processing Workflow

<p align="center">
<img src="docs/workflow.png" width="900">
</p>

The workflow illustrates the complete HHT-HVSR processing chain, from importing raw microtremor recordings to generating the final HVSR curve and identifying the site's dominant frequency.

---

# Features

- Import three-component microtremor recordings
- Interactive desktop graphical user interface (GUI)
- Signal trimming
- Empirical Mode Decomposition (EMD)
- Intrinsic Mode Function (IMF) selection
- Hilbert Transform
- Hilbert Spectrum visualization
- HVSR curve computation
- Fundamental frequency (f₀) identification
- Interactive plotting
- Export analysis results

---

# Installation

Clone the repository

```bash
git clone https://github.com/mhmmddaffanauval/HHT-HVSR.git
```

Move into the project directory

```bash
cd HHT-HVSR
```

Create a virtual environment

```bash
python -m venv .venv
```

Activate the virtual environment

**Windows**

```bash
.venv\Scripts\activate
```

**Linux/macOS**

```bash
source .venv/bin/activate
```

Install the required packages

```bash
pip install -r requirements.txt
```

Run the application

```bash
python src/main_gui.py
```

> **Note**
>
> The application has been tested using **Python 3.10** on Windows.

---

# Usage

1. Launch the application.
2. Import three-component microtremor data.
3. Define the trimming interval.
4. Perform Empirical Mode Decomposition (EMD).
5. Select the desired IMFs.
6. Compute the Hilbert Spectrum.
7. Generate the HVSR curve.
8. Identify the dominant frequency (f₀).
9. Save figures and exported results.

---

# Project Structure

```text
HHT-HVSR/
│
├── src/
│   ├── hht_functions.py
│   └── main_gui.py
│
├── examples/
│   ├── sample_data/
│   └── sample_result/
│
├── docs/
│   ├── screenshots/
│   └── workflow.png
│
├── .gitignore
├── LICENSE
├── README.md
├── requirements.txt
├── CITATION.cff
└── CHANGELOG.md
```

---

# Future Development

Future releases of HHT-HVSR may include:

- Batch processing of multiple datasets
- Additional export formats
- Enhanced visualization tools
- Improved peak detection algorithms
- Additional signal quality assessment
- Integration with conventional FFT-HVSR for comparative analysis
- Spectrum Analysis

---

# Citation

If you use this software in academic research, please cite this repository.

Citation information will be updated following future publication of the associated research.

---

# License

This project is distributed under the MIT License.

See the LICENSE file for more information.

----

# Author

**M. Daffa Nauval**

Bachelor of Geophysical Engineering

Universitas Pembangunan Nasional "Veteran" Yogyakarta

GitHub: https://github.com/mhmmddaffanauval