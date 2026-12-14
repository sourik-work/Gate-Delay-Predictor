# SKY130 Standard-Cell Gate Delay Predictor

Supervised machine learning models trained to predict propagation delay for SkyWater SKY130 (`sky130_fd_sc_hd`, `tt_025C_1v80`) standard cells, benchmarked against strict 2D bilinear Non-Linear Delay Model (NLDM) table interpolation.

- **Live Web App:** https://gate-delay-predictor.streamlit.app/
- **Technical Report (PDF):** [`week4/report.pdf`](week4/report.pdf)
- **Demo Video:** [Watch Demo on Google Drive](https://drive.google.com/file/d/1Qrhx26IXbIyGdmfl6NUJAtsKNsyu3R6S/view)

---

## Project Overview

In digital VLSI Static Timing Analysis (STA), cell propagation delay varies non-linearly with input transition time (slew), output capacitive load, gate topology, and drive strength. This repository builds an end-to-end timing prediction pipeline from raw SKY130 Liberty files to an interactive EDA-style Streamlit workbench:

1. **Dataset:** 2,058 timing entries parsed from `sky130_fd_sc_hd` (`tt_025C_1v80`, 1.80 V, 25 °C) across 12 combinational cells (`inv_1`, `inv_2`, `inv_4`, `buf_1`, `buf_2`, `nand2_1`, `nand2_2`, `nor2_1`, `nor2_2`, `and2_1`, `or2_1`, `xor2_1`), yielding 1,176 unique `(cell_type, drive_strength, rise_fall, slew, load)` grid points.
2. **Leakage-Free Evaluation:** Interior odd-indexed coordinates `{1, 3, 5} × {1, 3, 5}` (9 of 49 points per `7 × 7` lookup table) are held out for testing while retaining the `{0, 2, 4, 6} × {0, 2, 4, 6}` subgrid for training and strict 2D bilinear interpolation (`scipy.interpolate.RegularGridInterpolator`).
3. **Models Compared:** Linear Regression, Random Forest Regressor (`n_estimators=200`), Gradient Boosting Regressor (`n_estimators=200`, `learning_rate=0.1`), and 2D Bilinear Table Interpolation.
4. **Interactive Workbench:** Built with Streamlit and Plotly, featuring a monospace timing report, all-model comparison table, unsmoothed load-sweep curves with library breakpoints, a `7 × 7` NLDM surface heatmap, out-of-range extrapolation warnings, and CSV export.

---

## Benchmark Summary (Week 3 Hold-Out Test Set)

| Method | MAE (ps) | RMSE (ps) | Mean Error (%) | Max Error (ps) |
| :--- | :---: | :---: | :---: | :---: |
| Bilinear Interpolation (`RegularGridInterpolator`) | 11.04 | 18.26 | 5.80% | 75.17 |
| Random Forest Regressor | 26.02 | 59.86 | 9.80% | 495.24 |
| Gradient Boosting Regressor | 31.35 | 48.28 | 23.57% | 250.36 |
| Linear Regression | 87.66 | 109.73 | 87.74% | 280.03 |

---

## Repository Structure

```text
Gate-Delay-Predictor/
├── .streamlit/
│   └── config.toml                 # Light EDA theme & minimal toolbar config
├── week1/                          # SKY130 Liberty parsing & inv_1 delay-vs-load plot
├── week2/
│   ├── sky130_gate_delay.csv       # 2,058-row multi-cell timing dataset
│   └── gate-delay.ipynb            # Dataset extraction & EDA notebook
├── week3/
│   ├── gate-delay.ipynb            # Hold-out split, ML training & bilinear benchmark
│   └── model_comparison_errors.png # MAE (ps), MAPE (%), and Predicted vs. Actual plots
└── week4/
    ├── app.py                      # Deployed Streamlit STA workbench
    ├── requirements.txt            # Python dependencies
    └── report.pdf                  # 2-page technical report
```

---

## Run Locally

```bash
git clone https://github.com/sourik-work/Gate-Delay-Predictor.git
cd Gate-Delay-Predictor
pip install -r week4/requirements.txt
streamlit run week4/app.py
```
