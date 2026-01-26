# Aurora: A Foundation Model for the Earth System - Comprehensive Documentation

## 1. Introduction

Aurora is a state-of-the-art foundation model designed for global Earth system forecasting. Unlike traditional Numerical Weather Prediction (NWP) models that solve complex physical equations, Aurora is a large-scale AI model trained on vast amounts of historical atmospheric, chemical, and oceanographic data. It delivers high-resolution forecasts with ~1000x less compute and energy consumption than traditional methods.

## 2. Core Architecture

Aurora's "brain" is a hybrid neural network that combines two powerful architectures:

### 2.1. The Perceiver IO (Encoder/Decoder)
The Earth system involves many different variables (temperature, wind, pressure) at various resolutions and pressure levels. The **Perceiver** component allows Aurora to:
-   **Flexibility**: Ingest any number of input variables and pressure levels.
-   **Latent Processing**: Map complex high-dimensional data into a fixed-size latent space for efficient processing.
-   **Multi-Scale Support**: Handle different spatial resolutions (0.1°, 0.25°, 0.4°) seamlessly.

### 2.2. The Swin 3D Transformer (Backbone)
Once the data is in the latent space, the **Swin 3D Transformer** performs the actual "reasoning":
-   **Spatial-Temporal Modeling**: It captures how weather patterns move across the globe and evolve over time using 3D windowed attention.
-   **Efficiency**: The shifted window mechanism ensures high capacity without the quadratic memory cost of standard transformers.

## 3. The Foundation Model Approach

Aurora follows a two-stage lifecycle:
1.  **Pre-training**: Trained on the **ERA5** (atmospheric reanalysis) and **CMIP6** (climate simulations) datasets. During this stage, it learns the fundamental physics of the atmosphere.
2.  **Fine-tuning**: The model is adapted for specialized tasks:
    -   `AuroraHighRes`: 0.1° high-resolution weather.
    -   `AuroraAirPollution`: Atmospheric chemistry and pollution tracking.
    -   `AuroraWave`: Global ocean wave forecasting.

## 4. Advanced "Pro" Features

We have enhanced Aurora with professional-grade forecasting capabilities:

### 4.1. Flexible Lead-Time Predictions
The model is no longer limited to its default training timestep. By exposing the underlying `lead_time` embeddings, Aurora can now predict for arbitrary horizons.
-   **Specialized Class**: `Aurora10h` for 10-hour advance warnings.
-   **Flexible API**: `model.forward(batch, lead_time=timedelta(hours=10))`.

### 4.2. Probabilistic Ensemble Forecasting
Instead of a single "best guess," Aurora now supports ensemble methods to estimate uncertainty:
-   **Ensemble Rollout**: Runs multiple simulations with slight Gaussian perturbations to the initial conditions.
-   **Uncertainty Visualization**: High spread in the ensemble indicates low confidence (e.g., during complex storm formation).

### 4.3. Regional Customization: Rwanda Aviation System
Aurora has been specifically customized for the Rwanda region, with a focus on aviation safety:
-   **High Resolution**: 0.1° localized grid.
-   **Point-Based Forecasts**: Dedicated reports for Kigali (HRYR), Kamembe (HRZA), Gisenyi (HRYG), etc.
-   **Risk Assessment**: Automated flagging of **Wind, Visibility, and Thunderstorm** risks.

## 5. Usage Examples

### 5.1. Standard 10-Hour Prediction
```python
from aurora import Aurora10h, Batch
model = Aurora10h()
# ... load batch ...
prediction = model(batch) # Returns 10-hour forecast
```

### 5.2. Ensemble Forecasting
```python
from aurora import ensemble_rollout
# Generate 5 ensemble members for 2 steps
for step, members in enumerate(ensemble_rollout(model, batch, steps=2, n=5)):
    # members is a list of 5 possible weather states
    spread = calculate_uncertainty(members)
```

## 6. System Requirements & Performance

| Model | GPU Memory | Latency (0.25°) | Use Case |
| :--- | :--- | :--- | :--- |
| **Aurora Small** | 8GB | ~30s | Dev/Testing |
| **Aurora Base** | 40GB | ~2m | Global Research |
| **Aurora HighRes** | 80GB | ~5m | Operational Forecasts |

---
*Documentation maintained by Jules, Software Engineer.*
