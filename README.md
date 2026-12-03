# AI-Based Predictive Maintenance Using NASA C-MAPSS Datasets (PINN Architecture)

Academic Decision-Support Platform for Turbofan Engine Remaining Useful Life (RUL) Estimation, Physics-Constrained Empirical Modeling, Explainability, and Maintenance Optimization across NASA C-MAPSS Subsets (FD001, FD002, FD003, FD004).

> [!NOTE]
> **Academic Decision-Support Prototype Disclaimer**:
> This software platform is an academic research prototype developed strictly for educational and algorithmic evaluation using the NASA Ames Prognostics C-MAPSS datasets (FD001–FD004).
>
> **The risk categories, operational thresholds, priority classifications, and scheduling recommendations are prototype decision-support rules, NOT certified aviation maintenance or dispatch limits.**
>
> Neither this software nor its algorithms have been certified by the Federal Aviation Administration (FAA), the European Union Aviation Safety Agency (EASA), engine Original Equipment Manufacturers (OEMs), or any civil airworthiness authority. **Formal review and sign-off by licensed aviation maintenance personnel (FAA A&P or EASA Part 66 certified engineers) is strictly required** before any physical maintenance, component retirement, or aircraft dispatch action.

---

## 1. System Architecture Overview

```mermaid
graph TD
    subgraph pipeline ["Multi-Dataset Telemetry & Feature Pipeline"]
        A["NASA C-MAPSS Telemetry (FD001, FD002, FD003, FD004)"] --> B["CSV / Space-Separated Parser & Schema Validator"]
        B --> C["Operating Condition Clustering (K-Means k=6 on FD002/FD004)"]
        C --> D["CMapssPreprocessor (Zero-Leakage Variance Filtering & Normalization)"]
        D --> E["Sliding Window Sequence Generator (W=30 Cycles, [X, t_norm])"]
    end

    subgraph inference ["Physics-Informed Neural Network (PINN)"]
        E --> F["Conv1D Temporal Feature Extractor (32 filters, k=3)"]
        F --> G["Stacked GRU Recurrent Core (48 -> 24 units, Dropout 0.2)"]
        G --> H["Head 1: Linear RUL Predictor (bias +60.0)"]
        G --> I["Head 2: Softplus Auxiliary Rate g_theta >= 0 (Uncalibrated Residual Head)"]
        H & I --> J["tf.GradientTape Soft ODE Residual: d(RUL_hat)/dt + g_theta(X, t) = 0"]
    end

    subgraph decision ["Decision-Support & Fleet Operations"]
        H --> K["Configurable Risk Categorization (Critical, Warning, Moderate, Healthy)"]
        H & I --> L["Latent Degradation Index D(t) in [0, 1] & Auxiliary Rate Head"]
        K --> M["Actionable Priority Recommendations (P1-P4 + Licensed Human Review Flag)"]
        E & H --> N["tf.GradientTape Input Sensitivity Attribution & Subsystem Mapping"]
        M & H --> O["Deterministic Multi-Criteria Fleet Maintenance Scheduler"]
    end

    subgraph presentation ["Storage & Industrial Dashboard"]
        K & L & M & N & O --> P["FastAPI REST Endpoints (/predict, /predict/raw, /maintenance)"]
        P --> Q["Supabase PostgreSQL (or Resilient Thread-Safe In-Memory Store)"]
        P --> R["React 19 Industrial Dashboard with Multi-Dataset Switching"]
    end
```

---

## 2. Physics-Informed Neural Network (PINN) Formulation

The deployed model is a **physics-constrained empirical RUL prediction model** built on a Conv1D + stacked GRU backbone with soft ODE and partial-derivative penalties applied during training via automatic differentiation.

### Soft Governing ODE & Physics Residual
During training, predictions are coupled with an auxiliary Softplus head $g_\theta(X, t) \ge 0$ through the governing ODE form:

$$\frac{d(\widehat{\text{RUL}})}{dt} + g_\theta(X, t) = 0, \quad g_\theta(X, t) \ge 0$$

where:
- $\widehat{\text{RUL}}(X, t)$ is the predicted remaining useful life in operational flight cycles.
- $t$ is the current operational flight cycle ($t_{norm} = t / 100$).
- $X(t) \in \mathbb{R}^{W \times F}$ is the 30-cycle multivariate telemetry window.
- $g_\theta(X, t)$ is an **uncalibrated auxiliary rate head** (`rate_output`) coupled only via the soft physics residual loss.

The physics residual evaluated during training is:

$$\mathcal{R}_{phys} = \frac{d(\widehat{\text{RUL}})}{dt} + g_\theta(X, t)$$

### Coordinate Chain-Rule Scaling (Fixed Sensor Window $X$)
Because explicit cycle time is normalized as $t_{norm} = \frac{t}{100}$, `tf.GradientTape` differentiates $\widehat{\text{RUL}}$ with respect to scalar $t_{norm}$ **while holding the sliding sensor window $X$ fixed**:

$$\left.\frac{\partial \widehat{\text{RUL}}}{\partial t}\right|_X = \left.\frac{\partial \widehat{\text{RUL}}}{\partial t_{norm}}\right|_X \cdot \frac{d(t_{norm})}{dt} = \frac{1}{100} \left.\frac{\partial \widehat{\text{RUL}}}{\partial t_{norm}}\right|_X$$

This evaluates partial sensitivity to the explicit time coordinate rather than the full trajectory derivative along evolving sensor observations.

### Multi-Objective Loss Function
The network minimizes:

$$\mathcal{L}_{total} = \mathcal{L}_{data} + \lambda_{phys} \mathcal{L}_{phys} + \lambda_{mono} \mathcal{L}_{mono} + \lambda_{bound} \mathcal{L}_{bound}$$

1. **Supervised Data Loss ($\mathcal{L}_{data}$)**: Mean Squared Error (MSE) between predicted RUL and training/validation ground-truth targets clipped at $RUL_{max} = 125$.
2. **Physics Residual Loss ($\mathcal{L}_{phys}$)**: Mean squared physics residual:
   $$\mathcal{L}_{phys} = \frac{1}{B} \sum_{i=1}^B \left( \frac{1}{100} \left.\frac{\partial \widehat{\text{RUL}}_i}{\partial t_{norm, i}}\right|_{X_i} + g_\theta(X_i, t_i) \right)^2$$
3. **Soft Monotonicity Penalty ($\mathcal{L}_{mono}$)**: Soft quadratic penalty on positive explicit-time partial derivatives:
   $$\mathcal{L}_{mono} = \frac{1}{B} \sum_{i=1}^B \max\left(0, \frac{1}{100} \left.\frac{\partial \widehat{\text{RUL}}_i}{\partial t_{norm, i}}\right|_{X_i}\right)^2$$
4. **Boundary Condition Penalty ($\mathcal{L}_{bound}$)**: Penalizes negative RUL predictions:
   $$\mathcal{L}_{bound} = \frac{1}{B} \sum_{i=1}^B \max(0, -\widehat{\text{RUL}}_i)^2$$

**Loss Hyperparameters**: $\lambda_{phys} = 0.1$, $\lambda_{mono} = 0.1$, $\lambda_{bound} = 0.05$ across FD001–FD004. Because weighted $\lambda_{phys}\mathcal{L}_{phys}$ and $\lambda_{mono}\mathcal{L}_{mono}$ are orders of magnitude smaller than $\mathcal{L}_{data}$, these terms act as weak soft regularizers and do not enforce hard monotonicity or calibrate $g_\theta$.

#### Derived Latent Damage Index $D(t)$:
The normalized latent damage index $D(t) \in [0, 1]$ maps predicted remaining life relative to nominal $RUL_{max} = 125$:
$$D(t) = \max\left(0.0, \min\left(1.0, 1.0 - \frac{\widehat{\text{RUL}}(t)}{RUL_{max}}\right)\right)$$

### Neural Architecture
- **Input Dimension**: Dual-input representation taking temporal telemetry sequence $X \in \mathbb{R}^{B \times 30 \times F}$ and scalar normalized time coordinate $t_{norm} \in \mathbb{R}^{B \times 1}$.
- **Feature Extraction**: 1D Convolutional layer (`Conv1D`, 32 filters, kernel size 3, ReLU).
- **Recurrent Core**: Stacked GRU layers (`GRU(48)` $\rightarrow$ `Dropout(0.2)` $\rightarrow$ `GRU(24)` $\rightarrow$ `Dropout(0.2)`), concatenated with `t_norm` and passed through `Dense(32, ReLU)`.
- **Dual Output Heads**:
  - `rul_output`: `Dense(16, ReLU)` $\rightarrow$ `Dense(1, linear)` initialized with bias $+60.0$ cycles.
  - `rate_output`: `Dense(16, ReLU)` $\rightarrow$ `Dense(1, softplus)` producing non-negative auxiliary outputs $g_\theta \ge 0$ (uncalibrated).

---

## 3. NASA C-MAPSS Multi-Dataset Ingestion & Clustering

The system supports all four C-MAPSS subsets, encompassing single-condition and complex multi-condition flight profiles:

| Dataset | Operating Conditions | Fault Modes | Train Units | Test Units | Feature Count | Regime Clustering |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **FD001** | 1 (Sea Level) | HPC Degradation | 100 | 100 | 14 | None (Static) |
| **FD002** | 6 Operating Regimes | HPC Degradation | 260 | 259 | 18 | 6-Cluster KMeans |
| **FD003** | 1 (Sea Level) | HPC + Fan Degradation | 100 | 100 | 15 | None (Static) |
| **FD004** | 6 Operating Regimes | HPC + Fan Degradation | 249 | 248 | 19 | 6-Cluster KMeans |

### Multi-Regime Clustering (FD002 & FD004)
For multi-condition datasets, operational settings (`setting_1`: Altitude, `setting_2`: Mach Number, `setting_3`: Throttle Resolver Angle) define discrete flight regimes.
- A 6-cluster `KMeans` model is fitted **strictly on the training split** (zero data leakage).
- Each cycle's cluster label is one-hot encoded or scaled, allowing the PINN to contextualize thermal and pressure sensor dynamics relative to the active flight regime.

---

## 4. Benchmark Evaluation Results

All PINN models were evaluated against held-out NASA test engines using official ground-truth targets (`RUL_FD00X.txt`). While training and validation labels are piecewise-clipped at $RUL_{max} = 125$, the primary stored metrics (`pinn_metrics.json`) evaluate against **raw unclipped** `RUL_FD00X.txt`; 125-clipped test metrics are reported separately below.

### Official Raw Unclipped Test Benchmarks (FD001–FD004, Stored `pinn_metrics.json`)

| Dataset | Test Units | Features | Test RMSE | Test MAE | $R^2$ Score | NASA PHM Score | Mean Aux $g_\theta$ (Uncalibrated) | Best Val Epoch |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **FD001** | 100 | 14 | **14.335** | **10.328** | **0.8810** | **327.81** | $5.3 \times 10^{-5}$ | Epoch 16 |
| **FD002** | 259 | 18 | **25.854** | **16.983** | **0.7689** | **6559.40** | $0.05369$ | Epoch 12 |
| **FD003** | 100 | 15 | **13.103** | **9.356** | **0.8998** | **324.07** | $4.0 \times 10^{-6}$ | Epoch 23 |
| **FD004** | 248 | 19 | **25.910** | **17.925** | **0.7742** | **6053.31** | $0.03204$ | Epoch 17 |

### Standard 125-Clipped Test Benchmarks (FD001–FD004, `np.clip(y_true, 0, 125)`)

| Dataset | Test Units | Features | Test RMSE | Test MAE | $R^2$ Score | NASA PHM Score |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **FD001** | 100 | 14 | **12.762** | **9.258** | **0.8986** | **273.82** |
| **FD002** | 259 | 18 | **13.060** | **9.513** | **0.9075** | **757.48** |
| **FD003** | 100 | 15 | **11.607** | **7.796** | **0.9122** | **291.45** |
| **FD004** | 248 | 19 | **13.576** | **9.437** | **0.9002** | **955.77** |

*Evaluation metrics computed strictly from final test engine cycles against the true end-of-life targets.*

### Baseline Comparison on FD001 (Legacy Stacked LSTM vs. PINN)

Both models were audited on identical FD001 test engines across both raw targets and standard 125-clipped targets:

#### A. Raw Unclipped Target Convention:
| Metric | Legacy Stacked LSTM | FD001 PINN | Delta / Comparison |
| :--- | :---: | :---: | :---: |
| **RMSE (Cycles)** | 14.493 | **14.335** | **-0.158 (PINN improves by 1.1%)** |
| **MAE (Cycles)** | 11.244 | **10.328** | **-0.916 (PINN improves by 8.1%)** |
| **R² Score** | 0.8784 | **0.8810** | **+0.0026 (PINN higher correlation)** |
| **NASA PHM Score** | **319.76** | 327.81 | +8.05 (LSTM achieves lower asymmetric penalty) |

> [!IMPORTANT]
> **NASA Asymmetric Score Analysis**:
> The NASA PHM 2008 scoring metric exponentially penalizes late predictions ($\hat{y} > y$) via $e^{d/10}-1$ versus early predictions via $e^{-d/13}-1$. While the PINN achieves superior overall precision (lower RMSE, lower MAE, higher $R^2$), the legacy LSTM produced a slightly lower NASA score (319.76 vs 327.81) due to slightly more conservative skew on a handful of high-RUL engines.

#### B. 125-Clipped Target Convention:
When evaluated under the 125-cycle clipped target convention used during piecewise training:
- **Legacy LSTM**: RMSE = 13.097, MAE = 10.174, $R^2 = 0.8932$, NASA Score = 280.94
- **FD001 PINN**: RMSE = **12.762**, MAE = **9.258**, $R^2 = \mathbf{0.8986}$, NASA Score = **273.82**
- *Under the clipped convention, PINN outperforms the baseline on all four evaluation metrics.*

### Regularization & Monotonicity Behavior
- **Soft Penalty Scale**: Because weighted $\lambda_{phys}\mathcal{L}_{phys}$ and $\lambda_{mono}\mathcal{L}_{mono}$ are orders of magnitude smaller than $\mathcal{L}_{data}$, soft penalties do **not guarantee monotonic RUL predictions**.
- **Positive Slopes Observed**: Final-cycle test points still show positive partial derivatives $\partial\widehat{\text{RUL}}/\partial t|_X > 0$ (`100.0%` FD001, `42.5%` FD002, `68.0%` FD003, `67.7%` FD004), and sliding-window trajectories exhibit upward step-to-step fluctuations across `41.4%–45.6%` of steps (`99%–100%` of multi-window test engines).
- **Auxiliary Rate Head ($g_\theta$)**: Although non-negative by Softplus construction, `rate_output` receives no direct ground-truth supervision and is **uncalibrated**, collapsing near zero on FD001/FD003 and inverting across RUL tiers on FD002/FD004 (see `docs/PINN_EVALUATION.md`).

---

## 5. Phase 4: Explainability, Risk Analysis & Scheduling

### Physics-Informed Gradient Sensitivity & Degradation Drift
Rather than using computationally prohibitive SHAP approximations that flatten temporal dimensions, the platform employs **exact gradient sensitivity**:

$$\nabla_X \widehat{\text{RUL}} = \frac{\partial \widehat{\text{RUL}}}{\partial X}$$

- Evaluated directly via `tf.GradientTape` across the active computational graph.
- Latency is **< 15 milliseconds** per engine.
- Combined with empirical linear sensor drift slopes ($\text{units/cycle}$) and mapped to physical turbofan subsystems (LPC, HPC, LPT, Fan, Cooling Bleed).

> [!NOTE]
> **Directional Sensitivity vs. Causal Intervention**:
> Gradient sensitivity quantifies the local linear directional sensitivity of the RUL prediction with respect to input telemetry variations at the current operating point. It highlights which sensor channels most actively influence the network's output; it does not claim to represent counterfactual causal mechanisms or replace physical metallurgical failure analysis.

### Latent Degradation State $D(t)$
In addition to remaining flight cycles, the PINN outputs a normalized latent degradation index:

$$D(t) = \max\left(0.0, \min\left(1.0, 1.0 - \frac{\widehat{\text{RUL}}(t)}{RUL_{nominal}}\right)\right)$$

where $D(t) \in [0, 1]$ represents component life consumed ($0.0 = \text{nominal new}$, $1.0 = \text{end-of-life}$).

### Configurable Operational Risk Categories
- **`CRITICAL`** (RUL &le; 25.0 cycles): Immediate grounding; mandatory borescope inspection.
- **`WARNING`** (25.0 < RUL &le; 50.0 cycles): Accelerated wear; schedule maintenance in current planning window.
- **`MODERATE`** (50.0 < RUL &le; 80.0 cycles): Early degradation onset; increase telemetry logging frequency.
- **`HEALTHY`** (RUL > 80.0 cycles): Nominal operating parameters; routine servicing.

### Deterministic Multi-Criteria Fleet Scheduling
When multiple engines require maintenance, slots are allocated deterministically to eliminate ambiguity:
1. Priority Tier (`P1_IMMEDIATE` > `P2_URGENT` > `P3_ROUTINE` > `P4_DEFERRED`).
2. Remaining Useful Life ascending (engines closest to failure scheduled first).
3. Operating Cycles descending (older components prioritized).
4. Engine ID ascending (ensures strict reproducibility).

> [!NOTE]
> **Heuristic Decision Support**:
> Risk thresholds and fleet maintenance scheduling are deterministic rule-based algorithms designed for prototype academic demonstration, not certified aviation dispatch or MRO (Maintenance, Repair, and Overhaul) scheduling systems.

---

## 6. API Endpoints & Multi-Dataset Isolation

The FastAPI backend provides full multi-dataset isolation with in-memory model caching:

### Prediction Endpoints
- `GET /health`: Checks system status, active resident models, database connectivity, and CUDA availability.
- `POST /predict?dataset=FD00X`: Multipart CSV upload running PINN inference, auxiliary rate calculation, gradient attribution, and fleet scheduling.
- `POST /predict/raw`: JSON payload accepting raw CSV text with dataset parameter.
- `GET /predictions`: Paginated prediction history from Supabase or in-memory fallback.
- `GET /predictions/{id}`: Detailed prediction lookup by UUID.

### Maintenance & Scheduling Endpoints
- `POST /maintenance/schedule`: Generates prioritized hangar bay schedules.
- `GET /maintenance/records`: Lists maintenance work orders.
- `POST /maintenance/records`: Logs a new work order.
- `PATCH /maintenance/records/{id}`: Updates work order status or engineering notes.

---

## 7. How to Run, Train, and Test

### Prerequisites
- Python 3.10+ (Tested on Python 3.13)
- Node.js 18+ & npm
- TensorFlow 2.16+ (Tested on TensorFlow 2.21)

### Environment Setup
```bash
# 1. Clone repository
git clone https://github.com/SukshamRaina/Sem-5-mdc-project.git
cd Sem-5-mdc-project

# 2. Create and activate Python virtual environment
python -m venv venv
# On Windows PowerShell:
.\venv\Scripts\Activate.ps1
# On Linux/macOS:
source venv/bin/activate

# 3. Install backend dependencies
pip install -r backend/requirements.txt

# 4. Configure environment variables (optional)
cp backend/.env.example backend/.env
# Note: Supabase credentials are optional. If omitted, the backend automatically uses a thread-safe in-memory store for session persistence.
```

> [!IMPORTANT]
> **Pre-Trained Artifacts Included**:
> Trained PINN models, scalers, feature column mappings, and metadata for all four subsets (**FD001, FD002, FD003, FD004**) as well as the baseline LSTM are already preserved under `backend/artifacts/`. **Retraining is NOT required to evaluate or run the full platform.**

### Option A: Quickstart with Pre-Trained Models (Recommended for Evaluation)

```bash
# Step 1: Run the automated backend regression suite
python -m pytest backend/tests/ -v

# Step 2: Start the FastAPI backend server (Terminal 1)
uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload

# Step 3: Install frontend dependencies and start React dashboard (Terminal 2)
cd frontend
npm install
npm run dev
```
Open [http://localhost:5173](http://localhost:5173) in your browser. Use the interactive dataset selector and built-in sample quick-test selectors (`sample_FD001_engine_1.csv` through `sample_FD004_engine_1.csv`) to test live inference.

### Option B: Data Ingestion & Model Retraining (Optional)

If you wish to retrain or benchmark models from raw NASA C-MAPSS telemetry:
```bash
# 1. Ingest, validate, and stage raw text files
python backend/ml_pipeline/ingest_data.py

# 2. Train PINN on a specific dataset (e.g. FD001)
python backend/ml_pipeline/train_pinn.py --dataset FD001 --epochs 40 --batch-size 64

# 3. Train across all datasets sequentially
python backend/ml_pipeline/train_pinn.py --dataset all --epochs 40

# 4. Run full benchmark evaluation across FD001-FD004
python backend/ml_pipeline/evaluate_pinn.py --dataset all
```
Newly generated checkpoints and evaluation plots will be saved to `backend/artifacts/pinn/FD00X/`.

---

## 8. Preserved Legacy Artifacts & Backward Compatibility

The original Stacked LSTM baseline artifacts remain fully preserved in the repository:
- `backend/artifacts/lstm_model.keras`
- `backend/artifacts/scaler.joblib`
- `backend/artifacts/model_metadata.json`
- `backend/ml_pipeline/train_lstm.py`

Legacy requests or offline evaluation scripts can continue to invoke the LSTM baseline directly without regression.

---

## 9. Limitations & Scientific Boundaries

1. **Empirical Model vs. First-Principles Solver**: The PINN is a **physics-constrained empirical RUL prediction model** (a Conv1D-GRU regressor trained with soft ODE and monotonicity penalties). It is not a 3D CFD/FEA physical solver.
2. **Soft Penalties Do Not Guarantee Monotonicity**: Weighted $\mathcal{L}_{physics}$ and $\mathcal{L}_{mono}$ are orders of magnitude smaller than $\mathcal{L}_{data}$, and `tf.GradientTape` differentiates $\widehat{\text{RUL}}$ only with respect to explicit normalized time $t_{norm}$ while holding the sensor window $X$ fixed. Monotonically decreasing RUL predictions are **not guaranteed** either along explicit-time partials or across consecutive sliding-window cycles.
3. **Uncalibrated Auxiliary Rate Head ($g_\theta$)**: `rate_output` has no supervised target ($\nabla_{rate}\mathcal{L}_{data} = 0$), collapses near zero on FD001/FD003, and exhibits inverted ordering across RUL tiers on FD002/FD004. It must not be treated as a calibrated physical wear or degradation rate.
4. **Local Gradient Sensitivity vs. Causal Mechanics**: Subsystem attributions are derived via `tf.GradientTape` input gradients. They represent local first-order sensitivity around the input point, not counterfactual physical interventions or certified teardown diagnostics.
5. **Deterministic Point Predictions & Estimated Bounds**: The neural network outputs deterministic point estimates without Bayesian posterior sampling or statistical confidence intervals.
6. **Piecewise Target Clipping & Linear Head Variance**: Training and validation targets are clipped at 125 cycles while saved test benchmarks (`pinn_metrics.json`) use raw unclipped targets (with 125-clipped metrics reported separately). Because `rul_output` uses an unconstrained linear head, raw predictions on early-life engines can exceed 125 cycles without post-hoc clamping.
7. **Operating Regime Discretization**: For FD002 and FD004, operating regimes are partitioned via 6-cluster K-Means over flight settings ($Alt, Mach, TRA$).
