# Physics-Informed Neural Network (PINN) Formulation for Turbofan Remaining Useful Life

## 1. Introduction & Scientific Context

This document establishes the theoretical and mathematical foundation for the Physics-Informed Neural Network (PINN) implemented for Remaining Useful Life (RUL) estimation on the NASA C-MAPSS (Commercial Modular Aero-Propulsion System Simulation) benchmark datasets (**FD001, FD002, FD003, and FD004**).

> [!IMPORTANT]
> **Scientific Disclosure on Model Scope**:
> The model implemented herein is a **physically constrained degradation-kinetics PINN approximation**, rather than a full first-principles Navier-Stokes / 0D aerothermodynamic cycle simulator. Complete first-principles turbomachinery simulations require high-fidelity geometry, blade aerodynamic loss polars, and thermodynamic flow matching which are proprietary and abstracted in the C-MAPSS dataset.
> 
> Our PINN incorporates defensible, scientifically justified physical constraints:
> 1. An ordinary differential equation (ODE) governing latent mechanical degradation accumulation.
> 2. Analytical automatic differentiation of degradation derivatives with respect to operational time.
> 3. Monotonic irreversible damage constraints reflecting thermodynamic entropy and mechanical wear.
> 4. Physical boundary conditions at nominal initial and terminal failure states.

---

## 2. Physical Interpretation of C-MAPSS Variables

The NASA C-MAPSS dataset simulates high-bypass turbofan engines under run-to-failure conditions (Saxena et al., 2008). Each operational observation consists of 26 telemetry channels:

### 2.1 Identifiers & Temporal Coordinates
- **`unit_number` ($u$)**: Discrete integer identifier for an individual engine in the fleet.
- **`time_cycles` ($t$)**: Number of completed operational flight cycles (time coordinate).

### 2.2 Operational Settings (Flight Regimes $U(t)$)
- **`setting_1`**: Flight Altitude (0 to 42,000 feet). Directly determines ambient air density $\rho_{\infty}$, ambient temperature $T_{\infty}$, and ambient pressure $P_{\infty}$.
- **`setting_2`**: Flight Mach Number ($M \in [0.0, 0.84]$). Directly governs compressor face dynamic pressure and ram air compression.
- **`setting_3`**: Throttle Resolver Angle ($\text{TRA} \in [60, 100]\%$). Demands engine thrust output; determines fuel flow demand and combustor heat release.

### 2.3 Sensor Telemetry ($S(t)$)
The 21 physical sensor measurements represent thermodynamic state variables across turbofan engine stations:
- **Station 2 (Fan Inlet / LPC)**:
  - `sensor_1` ($T2$): Total temperature at fan inlet.
  - `sensor_2` ($T24$): Total temperature at LPC outlet (°R). Increases with LPC aerodynamic fouling.
  - `sensor_8` ($Nf$): Physical fan speed (rpm). Decreases as aerodynamic drag and blade degradation increase.
  - `sensor_13` ($Nf_{\text{dmd}}$): Corrected fan speed (rpm).
- **Station 3 (HPC - High Pressure Compressor)**:
  - `sensor_3` ($T30$): Total temperature at HPC outlet (°R). Elevates under blade erosion and compression loss.
  - `sensor_7` ($P30$): Total pressure at HPC outlet (psia). Drops as blade tip clearances widen and seals degrade.
  - `sensor_11` ($Ps30$): Static pressure at HPC outlet (psia).
  - `sensor_9` ($Nc$): Physical core rotor speed (rpm).
  - `sensor_14` ($Nc_{\text{dmd}}$): Corrected core rotor speed (rpm).
- **Station 4 / 5 (Combustor & Turbines - HPT / LPT)**:
  - `sensor_4` ($T50$): Total temperature at LPT outlet (°R / EGT). Key indicator of overall thermal efficiency loss.
  - `sensor_12` ($\phi$): Fuel-to-air static pressure ratio ($W_f / Ps30$). Reflects combustion efficiency drop.
  - `sensor_15` ($\text{BPR}$): Bypass ratio. Increases as core airflow decreases relative to bypass duct.
  - `sensor_17` ($htBleed$): Bleed enthalpy (BTU/lbm). Increases with thermal deterioration.
  - `sensor_20` ($W31$): High-Pressure Turbine (HPT) coolant bleed flow (lbm/s).
  - `sensor_21` ($W32$): Low-Pressure Turbine (LPT) coolant bleed flow (lbm/s).

---

## 3. Chosen Degradation-State Representation

### 3.1 Latent Degradation State $D(t)$
Let $D(t) \in [0, 1]$ denote the normalized latent degradation state of engine unit $u$ at cycle $t$:
$$D(t) = 0 \quad (\text{Brand-new engine, nominal health})$$
$$D(t) = 1 \quad (\text{Structural failure / operational retirement threshold})$$

### 3.2 Target Mapping to Remaining Useful Life (RUL)
In aircraft fleet operations, an engine operates during an initial "healthy plateau" where physical wear is negligible and telemetry does not deviate from nominal baselines. Once micro-cracks, erosion, or fouling initiate, degradation accelerates.

Following NASA benchmark convention, RUL is modeled as piecewise linear with maximum clipping threshold $RUL_{\max} = 125$ cycles:
$$\text{RUL}(t) = \min(RUL_{\max}, t_{\text{failure}} - t)$$

The relationship between latent degradation state $D(t)$ and Remaining Useful Life $\widehat{\text{RUL}}(t)$ is formulated as:
$$\widehat{\text{RUL}}(t) = RUL_{\max} \cdot (1 - D(t))$$
$$D(t) = 1 - \frac{\widehat{\text{RUL}}(t)}{RUL_{\max}}$$

---

## 4. Governing Physics Equations & Constraints

### 4.1 Degradation Kinetics & Rate Head Definition
Turbofan gas-path component degradation (blade erosion, aerodynamic fouling, thermal barrier spallation, and fatigue crack growth) accumulates monotonically under operational stress.

In our physics-constrained empirical degradation model, the neural network predicts:
1. **Remaining Useful Life**: $\widehat{\text{RUL}}(X, t)$ via an unconstrained linear head (bias init $+60.0$) in physical units of $[\text{cycles}]$.
2. **Auxiliary Rate-Head Output (Uncalibrated)**: $g_\theta(X, t) \ge 0$ via a Softplus activation head in dimensionless units of $[\text{cycles of RUL} / \text{flight cycle}]$ (coupled only through the soft physics residual loss; not a calibrated physical degradation rate).

The governing ordinary differential equation (ODE) and physics residual implemented in `PINNTrainer` are:
$$\frac{d(\widehat{\text{RUL}})}{dt} + g_\theta(X(t), t) = 0, \quad g_\theta(X(t), t) \ge 0$$

#### Relationship to Latent Damage Index $D(t)$:
Let $D(t) \in [0, 1]$ denote the normalized latent damage index ($0.0 = \text{nominal new}$, $1.0 = \text{failure threshold}$):
$$D(t) = 1.0 - \frac{\widehat{\text{RUL}}(t)}{RUL_{\max}}, \quad RUL_{\max} = 125.0 \text{ cycles}$$

Differentiating with respect to operational flight cycles $t$:
$$\frac{dD}{dt} = -\frac{1}{RUL_{\max}} \frac{d(\widehat{\text{RUL}})}{dt} = \frac{g_\theta(X(t), t)}{RUL_{\max}} \quad \left[\frac{1}{\text{cycle}}\right]$$

In the mathematical formulation, $g_\theta(X, t)$ acts as the **auxiliary rate-head output (uncalibrated)** opposing $\frac{d(\widehat{\text{RUL}})}{dt}$, while $\frac{g_\theta}{RUL_{\max}}$ corresponds to the nominal damage-rate term ($[1/\text{cycle}]$); empirically, $g_\theta$ receives no direct supervised target and is not a calibrated physical degradation rate (Section 6).

Rearranging the governing ODE yields the **Dimensionally Balanced Physics Residual**:
$$\mathcal{R}_{\text{phys}} = \frac{d(\widehat{\text{RUL}})}{dt} + g_\theta(X(t), t) = 0$$

### 4.2 Monotonicity Constraint (Irreversible Entropy / Damage)
In the absence of physical depot overhaul or component replacement, mechanical degradation is thermodynamically irreversible:
$$\frac{dD}{dt} \ge 0 \iff \frac{\partial \widehat{\text{RUL}}}{\partial t} \le 0$$

This fundamental physical principle enforces that as operating flight cycles elapse, Remaining Useful Life must never increase.

---

## 5. Automatic Differentiation & Loss Formulation

### 5.1 Coordinate Transformation & Chain Rule via `tf.GradientTape`
Let $t \in [1, N_{\max}]$ denote the continuous operational cycle, normalized for neural network numerical conditioning as:
$$t_{\text{norm}} = \frac{t}{T_{\text{scale}}}, \quad \text{where } T_{\text{scale}} = 100.0$$

The input tensor $t_{\text{norm}}$ is tracked differentiably during the forward pass using automatic differentiation:
```python
with tf.GradientTape() as outer_tape:
    with tf.GradientTape() as inner_tape:
        inner_tape.watch(t_batch)  # t_norm tensor
        rul_pred, rate_pred = model([X_batch, t_batch], training=True)

    # 1. Automatic Differentiation with respect to normalized coordinate:
    d_rul_dt_raw = inner_tape.gradient(rul_pred, t_batch)

    # 2. Coordinate Chain Rule to recover physical derivative:
    # d(RUL)/dt = d(RUL)/d(t_norm) * d(t_norm)/dt = (1 / T_scale) * d(RUL)/d(t_norm)
    d_rul_dt = (1.0 / self.time_scale) * d_rul_dt_raw
```

#### Physical Dimensionality & Units:
- $\widehat{\text{RUL}}$ has units of **cycles of remaining useful life**.
- $t$ has units of **operating flight cycles**.
- Therefore, the physical derivative $\frac{\partial \widehat{\text{RUL}}}{\partial t}$ is **dimensionless** ($\text{cycles}/\text{cycle}$):
  $$\left[ \frac{\partial \widehat{\text{RUL}}}{\partial t} \right] = \frac{\text{cycles}}{\text{cycle}} \approx \begin{cases} 0.0 & \text{during healthy plateau} \\ -1.0 & \text{during nominal wear} \\ < -1.0 & \text{during accelerated late wear} \end{cases}$$
- The auxiliary rate-head output (uncalibrated) $g_\theta \ge 0$ (via Softplus) enters the physics residual in nominal $[\text{cycles}/\text{cycle}]$ units, though without direct supervised calibration it must not be interpreted as a calibrated physical wear or degradation rate.

### 5.2 Composite Loss Function
The total optimization objective $\mathcal{L}_{\text{total}}$ is a composite multi-objective loss:
$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{data}} + \lambda_{\text{physics}} \mathcal{L}_{\text{physics}} + \lambda_{\text{monotonicity}} \mathcal{L}_{\text{monotonicity}} + \lambda_{\text{boundary}} \mathcal{L}_{\text{boundary}}$$

#### 1. Data Loss ($\mathcal{L}_{\text{data}}$)
Measures supervised RUL prediction accuracy against labeled ground truth:
$$\mathcal{L}_{\text{data}} = \frac{1}{B} \sum_{i=1}^B (\text{RUL}_i - \widehat{\text{RUL}}_i)^2$$

#### 2. Physics Residual Loss ($\mathcal{L}_{\text{physics}}$)
Enforces the governing degradation kinetics ODE $\frac{\partial \widehat{\text{RUL}}}{\partial t} = -g_\theta(X, t)$:
$$r_{\text{physics}, i} = \frac{\partial \widehat{\text{RUL}}_i}{\partial t} + g_{\theta}(X_i, t_i)$$
$$\mathcal{L}_{\text{physics}} = \frac{1}{B} \sum_{i=1}^B r_{\text{physics}, i}^2$$
Both terms in $r_{\text{physics}}$ share identical dimensions ($\text{cycles}/\text{cycle}$), ensuring natural balance with typical residuals $\mathcal{O}(0.01 - 0.1)$.

#### 3. Monotonicity Constraint Loss ($\mathcal{L}_{\text{monotonicity}}$)
Penalizes unphysical positive derivatives where predicted RUL increases over operational cycles (thermodynamic irreversibility of wear):
$$\mathcal{L}_{\text{monotonicity}} = \frac{1}{B} \sum_{i=1}^B \left( \max\left(0, \frac{\partial \widehat{\text{RUL}}_i}{\partial t}\right) \right)^2$$

#### 4. Boundary Condition Loss ($\mathcal{L}_{\text{boundary}}$)
Penalizes negative RUL projections:
$$\mathcal{L}_{\text{boundary}} = \frac{1}{B} \sum_{i=1}^B \left( \max(0, -\widehat{\text{RUL}}_i) \right)^2$$
*(Non-negative RUL at evaluation and inference is enforced via non-negative clipping $\max(0, \widehat{\text{RUL}})$).*

### 5.3 Configurable Loss Weights
- $\lambda_{\text{physics}} = 0.1$
- $\lambda_{\text{monotonicity}} = 0.1$
- $\lambda_{\text{boundary}} = 0.05$

---

## 6. Assumptions and Physical Limitations

1. **Piecewise Linear RUL Plateau**: Assumes initial degradation is negligible prior to cycle $t_{\text{init}} = t_{\text{failure}} - 125$. Real crack growth may follow smooth sub-exponential curves.
2. **Discrete vs. Continuous Cycles**: Flight cycles are discrete integer flights; we model $t$ continuously to evaluate analytical automatic derivatives.
3. **Soft Regularization vs. Hard Monotonicity**: The monotonicity penalty $\mathcal{L}_{\text{monotonicity}}$ acts on $\frac{\partial \widehat{\text{RUL}}}{\partial t_{\text{cycles}}}\big|_X$ (holding window $X$ fixed, scaled much smaller than $\mathcal{L}_{\text{data}}$). It is a soft training regularizer rather than a hard constraint over evolving sensor sequences $X(t)$, so neither negative derivatives nor strictly monotonic trajectories are guaranteed.
4. **Uncalibrated Auxiliary Rate Head**: $g_\theta$ (`rate_output`) receives no direct supervised ground-truth rate labels and optimizes only against the residual with $-\frac{\partial \widehat{\text{RUL}}}{\partial t}\big|_X$; therefore $g_\theta$ is an uncalibrated auxiliary residual output rather than an experimentally calibrated physical wear rate or OEM creep equation.
