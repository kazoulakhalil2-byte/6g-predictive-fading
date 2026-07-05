# 6G Cross-Layer Predictive Framework: Deep Fading Horizon Analysis

An end-to-end network data science framework combining **NS-3 (v3.47)** discrete-event simulation with a **PyTorch** deep learning pipeline to predict vehicular channel degradation risks 10ms before they occur in urban macro environments.

![Simulation Analysis](results/6g_predictive_fading_analysis.png)

## 🔬 Project Overview
In high-mobility 6G scenarios, reactive handoffs cause significant packet drops. This project demonstrates a proactive cross-layer architecture. By parsing subframe-level MAC telemetry logs from a multi-node network, a neural network mapping physical log-distance path loss (Okumura-Hata Urban model) forecasts predictive connection drops with zero immediate-channel data leakage.

### Key Metrics Achieved:
* **Overall Accuracy:** 94%
* **Class 1 (Degradation Risk) Recall:** 1.00 (Caught 100% of link drops)
* **Class 1 Precision:** 0.89
* **F1-Score:** 0.94

---

## 🛠️ System Architecture

### 1. Network Simulation (`ns3-simulation/`)
Built inside the NS-3 framework using the LTE/6G-bridge structures:
* **Path Loss Model:** `OkumuraHataPropagationLossModel` (Dense Urban Environment).
* **Node Mechanics:** 3 User Equipments (UE) configured with 3D structural elevation coordinates ($h_b = 30\text{m}$, $h_m = 1.5\text{m}$). Node 3 features high-velocity mobility moving at 45 m/s (162 km/h) out to a 1.8 km spatial threshold.
* **Telemetry Extract:** Subframe-level Downlink MAC scheduler metrics exported continuously via native trace macros.

### 2. Deep Learning Pipeline (`ai-pipeline/`)
A PyTorch Multi-Layer Perceptron (MLP) trained to address heavily balanced telemetry datasets:
* **Features Used:** `RNTI`, Physical Distance, Subframe Time, and Historical Sequence Lags (`mcs_lag10`, `size_lag10`).
* **Horizon Window:** 10ms predictive delay target.

---

## 🚀 How to Run the Project

### Prerequisites
* NS-3 (v3.47)
* Python 3.12+
* PyTorch, Pandas, NumPy, Scikit-Learn, Matplotlib

### Execution
1. Move `6g_ai_bridge.cc` to your NS-3 `scratch/` directory and execute:
   ```bash
   ./ns3 run scratch/6g_ai_bridge
