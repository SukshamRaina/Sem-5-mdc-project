# Physics-Informed Neural Network (PINN) Multi-Dataset Evaluation Report

## 1. Executive Summary

This report presents the empirical prognostic evaluation of the **Physics-Informed Neural Network (PINN)** implemented as a **physics-constrained empirical RUL prediction model** across all four subsets of the NASA Commercial Modular Aero-Propulsion System Simulation (C-MAPSS) dataset: **FD001, FD002, FD003, and FD004**.

The legacy baseline relied on an unconstrained Stacked LSTM trained exclusively on FD001 without flight-regime conditioning or multi-dataset artifacts. The deployed Conv1D + stacked GRU PINN system introduces:
1. **Dual-Head Sequence Architecture**: A temporal `Conv1D(32, kernel=3, ReLU)` + stacked `GRU(48 -> 24)` encoder concatenated with normalized cycle time `t_norm`, feeding a `Dense(32, ReLU)` trunk and two output heads: a linear RUL prediction head (`rul_output`, initialized with bias `+60.0`) and a Softplus auxiliary rate head (`rate_output`, $g_\theta(X, t) \ge 0$).
2. **Soft Governing ODE Residual Penalty**: During training, `tf.GradientTape` pairs predictions with the soft residual $R_{phys} = \frac{d\widehat{RUL}}{dt} + g_\theta(X, t)$ corresponding to the governing equation $\frac{d\widehat{RUL}}{dt} + g_\theta(X, t) = 0$.
3. **Soft Partial-Derivative Monotonicity & Boundary Penalties**: Soft regularization terms penalize positive explicit-time slopes ($\mathcal{L}_{mono}$) and negative RUL outputs ($\mathcal{L}_{bound}$).
4. **Condition-Aware Flight Regime Normalization**: 6-cluster KMeans grouping and per-regime scaling for multi-condition datasets (FD002 and FD004).
5. **Isolated Per-Dataset Artifacts**: Independent checkpoints, scalers, feature lists, configs, and metrics stored under `backend/artifacts/pinn/FD00X/`.

> [!IMPORTANT]
> **Scientific Scope Disclosure**: The implemented model is a physics-constrained empirical RUL regressor, not a calibrated physical solver. Because the physics and monotonicity penalties are soft regularizers that are orders of magnitude smaller than the supervised data MSE ($\mathcal{L}_{data}$), and because the automatic-differentiation derivative holds the sliding sensor window $X$ fixed, the constraints **do not guarantee** monotonically decreasing RUL predictions and the auxiliary head $g_\theta$ is **not a calibrated physical degradation rate**.

---

## 2. Experimental Setup, Target Clipping & Dataset Specifications

### 2.1 Training/Validation Clipping vs. Test Target Conventions

- **Training & Validation Targets**: Ground-truth RUL labels in training and validation splits (`train_pinn.py`, `clip_upper=True`) are piecewise-clipped at $RUL_{max} = 125$ cycles.
- **Official Saved Test Benchmarks (`pinn_metrics.json`)**: Stored benchmark metrics evaluate the final operational cycle of each test engine against **raw unclipped** `RUL_FD00X.txt` targets (`clip_upper=False` at test evaluation). Because FD002 and FD004 test engines include initial/early-life cycles above 125, raw unclipped RMSE/MAE/NASA values are substantially larger than under 125-clipped evaluation.
- **125-Clipped Test Evaluation**: To allow apples-to-apples comparison with literature benchmarks that clip test targets at 125 cycles, Section 3.2 reports 125-clipped test metrics separately. Raw and 125-clipped metrics are never mixed.

| Dataset | Operating Conditions | Fault Modes | Train Units | Val Units | Test Units | Selected Features | Condition Normalization |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **FD001** | 1 (Sea Level) | 1 (HPC Degradation) | 80 | 20 | 100 | 14 sensors | Standard MinMax |
| **FD002** | 6 (Alt: 0–42kft, Mach: 0–0.84) | 1 (HPC Degradation) | 208 | 52 | 259 | 18 (3 settings + 15 sensors) | 6-Cluster Regime Normalization |
| **FD003** | 1 (Sea Level) | 2 (HPC + Fan Degradation) | 80 | 20 | 100 | 15 sensors | Standard MinMax |
| **FD004** | 6 (Alt: 0–42kft, Mach: 0–0.84) | 2 (HPC + Fan Degradation) | 199 | 50 | 248 | 19 (3 settings + 16 sensors) | 6-Cluster Regime Normalization |

*Note on FD004 Engine Counts*: `train_FD004.txt` contains 249 engine trajectories (split into 199 train / 50 validation), and `test_FD004.txt` / `RUL_FD004.txt` contain 248 test engines.

---

## 3. Benchmark Results (Raw Unclipped vs. 125-Clipped)

Metrics evaluated at the final cycle of each test engine:
- **RMSE** (Root Mean Squared Error): $\sqrt{\frac{1}{N}\sum_{i=1}^N (y_i - \hat{y}_i)^2}$
- **MAE** (Mean Absolute Error): $\frac{1}{N}\sum_{i=1}^N |y_i - \hat{y}_i|$
- **R² Score** (Coefficient of Determination): $1 - \frac{\sum (y_i - \hat{y}_i)^2}{\sum (y_i - \bar{y})^2}$
- **NASA PHM 2008 Asymmetric Penalty Score**:
  $$S = \sum_{i=1}^N s_i, \quad s_i = \begin{cases} \exp\left(-\frac{d_i}{13}\right) - 1 & \text{for } d_i < 0 \text{ (early / safe)} \\ \exp\left(\frac{d_i}{10}\right) - 1 & \text{for } d_i \ge 0 \text{ (late / dangerous)} \end{cases}$$
  where $d_i = \hat{y}_i - y_i$.

### 3.1 Primary Stored Benchmarks — Raw Unclipped Test Targets (`pinn_metrics.json`)

| Dataset | Test Engines | Feature Dim | RMSE (cycles) | MAE (cycles) | R² Score | NASA PHM Score | Mean Aux Rate $g_\theta$ (uncalibrated) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **FD001** | 100 | 14 | **14.335** | **10.328** | **0.8810** | **327.81** | 0.000053 |
| **FD002** | 259 | 18 | **25.854** | **16.983** | **0.7689** | **6559.40** | 0.053690 |
| **FD003** | 100 | 15 | **13.103** | **9.356** | **0.8998** | **324.07** | 0.000004 |
| **FD004** | 248 | 19 | **25.910** | **17.925** | **0.7742** | **6053.31** | 0.032038 |

### 3.2 Piece-Wise Standard Benchmarks — 125-Clipped Test Targets (`np.clip(y_true, 0, 125)`)

| Dataset | Test Engines | Feature Dim | RMSE (cycles) | MAE (cycles) | R² Score | NASA PHM Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **FD001** | 100 | 14 | **12.762** | **9.258** | **0.8986** | **273.82** |
| **FD002** | 259 | 18 | **13.060** | **9.513** | **0.9075** | **757.48** |
| **FD003** | 100 | 15 | **11.607** | **7.796** | **0.9122** | **291.45** |
| **FD004** | 248 | 19 | **13.576** | **9.437** | **0.9002** | **955.77** |

---

## 4. Comparison: PINN vs. Legacy Stacked LSTM (FD001 Baseline)

Both models were evaluated on the same 100 FD001 test engines under both target conventions:

### 4.1 Raw Unclipped FD001 Test Convention
| Metric | Legacy Stacked LSTM | Conv1D-GRU PINN | Delta / Comparison |
| :--- | :---: | :---: | :--- |
| **Architecture** | Unconstrained LSTM (2 layers, 100/50 units) | Dual-head `Conv1D(32)` + `GRU(48 -> 24)` + Soft ODE/Monotonicity Penalties | Physics-constrained empirical RUL model |
| **Multi-Dataset Support** | FD001 only | Native pipelines for **FD001, FD002, FD003, FD004** | Complete cross-fleet coverage |
| **Test RMSE (cycles)** | 14.493 | **14.335** | **-0.158 (-1.1% error reduction)** |
| **Test MAE (cycles)** | 11.244 | **10.328** | **-0.916 (-8.1% error reduction)** |
| **R² Score** | 0.8784 | **0.8810** | **+0.0026 (+0.3% variance explained)** |
| **NASA Score** | **319.76** | 327.81 | +8.05 (LSTM achieves lower asymmetric penalty) |
| **Explicit-Time Regularization** | None | Soft penalty $\mathcal{L}_{mono} = \text{mean}(\max(0, \partial\widehat{RUL}/\partial t|_X)^2)$ | Soft penalty; does not guarantee monotonicity |
| **Auxiliary Outputs** | RUL only | Derived $D(t) = 1 - \widehat{RUL}/125$ and uncalibrated Softplus head $g_\theta$ | Auxiliary telemetry; $g_\theta$ is uncalibrated |

### 4.2 125-Clipped FD001 Test Convention
Under the 125-clipped test convention on FD001:
- **Legacy LSTM**: RMSE = 13.097, MAE = 10.174, $R^2 = 0.8932$, NASA Score = 280.94
- **FD001 PINN**: RMSE = **12.762**, MAE = **9.258**, $R^2 = \mathbf{0.8986}$, NASA Score = **273.82**

---

## 5. Dataset-Specific Predictive & Regime Characteristics

### 5.1 FD001 (Single Condition, Single Failure Mode)
- **Characteristics**: Single sea-level operating condition with HPC degradation across 14 selected sensor channels.
- **Accuracy**: High empirical accuracy (`RMSE = 14.335` raw / `12.762` clipped; `R² = 0.8810` raw / `0.8986` clipped).

### 5.2 FD002 (Six Operating Conditions, Single Failure Mode)
- **Characteristics**: 6 flight operating regimes across altitude, Mach number, and throttle resolver angle using 18 features (3 settings + 15 sensors).
- **Condition Normalization**: 6-cluster KMeans regime clustering and per-regime feature scaling align sensor baselines across altitude and throttle shifts (`RMSE = 25.854` raw / `13.060` clipped; `R² = 0.7689` raw / `0.9075` clipped).

### 5.3 FD003 (Single Condition, Two Failure Modes)
- **Characteristics**: Single operating condition with two failure modes (HPC + Fan degradation) across 15 selected sensors.
- **Accuracy**: Strongest single-condition accuracy across all four datasets (`RMSE = 13.103` raw / `11.607` clipped; `R² = 0.8998` raw / `0.9122` clipped).

### 5.4 FD004 (Six Operating Conditions, Two Failure Modes)
- **Characteristics**: Combines 6 operating regimes with dual fault modes across 19 features (`RMSE = 25.910` raw / `13.576` clipped; `R² = 0.7742` raw / `0.9002` clipped across 248 test units).

---

## 6. Physics Regularization, Derivative Semantics & Observed Limitations

During training (`PINNTrainer.train_step` in `backend/app/ml/pinn_model.py`), total loss is:
$$\mathcal{L}_{total} = \mathcal{L}_{data} + \lambda_{physics}\mathcal{L}_{physics} + \lambda_{mono}\mathcal{L}_{mono} + \lambda_{bound}\mathcal{L}_{bound}$$
with $\mathcal{L}_{data} = \text{MSE}(y, \widehat{RUL})$, $\lambda_{physics} = 0.1$, $\lambda_{mono} = 0.1$, and $\lambda_{bound} = 0.05$.

Diagnostic inspection of the trained checkpoints (`FD001`–`FD004`) establishes four critical limitations:

1. **Loss Scale & Gradient Imbalance**:
   - Validation data MSE ($\mathcal{L}_{data} \approx 71.7\text{--}229.2$ across datasets) is orders of magnitude larger than the weighted physics terms ($0.1 \cdot \mathcal{L}_{physics} \approx 0.00013\text{--}0.00065$ and $0.1 \cdot \mathcal{L}_{mono} \approx 0.00013\text{--}0.00047$).
   - Shared backbone gradient norms are roughly $10^5\times\text{--}10^6\times$ larger for $\mathcal{L}_{data}$ than for $\mathcal{L}_{physics}$ or $\mathcal{L}_{mono}$, so training optimization is overwhelmingly driven by point-wise RUL regression rather than differential constraints.

2. **Explicit-Time Partial Derivative Holding Sensor Window Fixed**:
   - `tf.GradientTape` computes `d_rul_dt = (1 / 100) * ∂(RUL_hat)/∂(t_norm)`, differentiating only with respect to the scalar normalized cycle input `t_norm` while holding the 30-cycle sensor sequence `X` fixed.
   - Consequently, `d_rul_dt` reflects partial sensitivity to the explicit time coordinate at fixed sensor inputs rather than the total trajectory derivative $\frac{d\widehat{RUL}}{dt}$ as sensor readings evolve along an engine trajectory.

3. **Non-Monotonicity Under Soft Regularization**:
   - Because $\mathcal{L}_{mono}$ is a soft quadratic penalty of small relative weight, **monotonically decreasing RUL predictions are not guaranteed**.
   - At final-cycle test evaluation points, $\partial\widehat{RUL}/\partial t|_X > 0$ was observed in **100.0%** of FD001, **42.5%** of FD002, **68.0%** of FD003, and **67.7%** of FD004 test engines.
   - Across consecutive sliding-window test trajectories, step-to-step RUL increases occurred in **41.4%–45.6%** of transitions and affected **99%–100%** of multi-window test engines.

4. **Uncalibrated Auxiliary Rate Head ($g_\theta$)**:
   - The `rate_output` head has **no direct supervised target** ($\nabla_{rate}\mathcal{L}_{data} = 0$) and receives gradient signal solely through the weak residual $\lambda_{physics}\mathcal{L}_{physics}$.
   - In single-condition checkpoints (`FD001`, `FD003`), `g_theta` effectively collapsed near zero (test means `0.000053` and `0.000004`).
   - In multi-condition checkpoints (`FD002`, `FD004`), `g_theta` inverted across predicted health tiers (e.g., mean `~0.096` / `~0.051` when predicted RUL $> 80$, versus `~0.000001` / `0.000000` when predicted RUL $\le 25$). Therefore, `rate_pred` must not be interpreted or deployed as a calibrated physical wear or degradation rate.

5. **Checkpoint Selection vs. Training History Metadata**:
   - During training, `EarlyStopping(..., restore_best_weights=True)` restores the minimum validation-loss checkpoint (`best_val_loss`: epoch 16 on FD001, epoch 12 on FD002, epoch 23 on FD003, epoch 17 on FD004), and all evaluation metrics (`validation_*`, `test_*`) come from that restored best model.
   - In saved `pinn_metrics.json` artifacts produced prior to metadata refinement, `final_train_loss` and `final_val_loss` logged the last executed epoch before restoration rather than the restored best epoch; updated `train_pinn.py` metadata generation explicitly separates `best_val_epoch` / `best_val_loss` from `final_*`.

---

## 7. Artifact Directory Structure

All model checkpoints, normalizers, feature configurations, evaluation plots, and metrics remain isolated per dataset:

```
backend/artifacts/pinn/
├── FD001/
│   ├── pinn_model.keras             # Restored best-checkpoint Conv1D-GRU PINN
│   ├── pinn_best_checkpoint.keras   # Early-stopping best validation checkpoint
│   ├── scaler.joblib                # Fitted CMapssPreprocessor bundle
│   ├── feature_columns.json         # 14 selected sensor columns
│   ├── model_metadata.json          # Architecture, parameters, seeds
│   ├── pinn_metrics.json            # Stored raw test metrics & run summary
│   ├── physics_config.json          # Loss weights, time scale & governing ODE
│   ├── training_history.json        # Per-epoch loss decomposition
│   └── plots/
│       ├── parity_plot.png          # True RUL vs Predicted RUL
│       ├── sample_engine_1_trajectory.png # Historical trajectory curve
│       └── training_history.png     # Loss convergence curves
├── FD002/
│   └── ... (isolated artifacts for 18 features, 6 regimes)
├── FD003/
│   └── ... (isolated artifacts for 15 features, 2 fault modes)
└── FD004/
    └── ... (isolated artifacts for 19 features, 6 regimes, 2 fault modes)
```
