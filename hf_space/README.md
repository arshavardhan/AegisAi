---
title: AegisAI - Production AI Trust & Reliability Shield
emoji: 🛡️
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 6.27.0
app_file: app.py
pinned: false
license: mit
short_description: Model-agnostic AI reliability shield for calibration, uncertainty & OOD detection
---

# AegisAI: Production ML Trust & Reliability Shield

**AegisAI** is a model-agnostic, domain-agnostic reliability shield that sits in front of machine learning and deep learning models to evaluate:
- **Probability Calibration** (Isotonic regression & Platt sigmoid scaling)
- **Predictive Uncertainty & Shannon Entropy**
- **Out-of-Distribution (OOD) Detection** (per-feature Z-score)
- **Composite Trust Score ($0 - 100\%$)** with automated governance policies (`Auto Approve`, `Requires Human Review`, `Reject Prediction`)

---

## Live Interactive Modes:
1. **Interactive Trust Scanner**: Adjust feature inputs or select pre-configured scenario presets (*In-Distribution*, *High Uncertainty Boundary*, *Extreme OOD Anomaly*) to inspect real-time reliability evaluations.
2. **Real-Time Stream Simulator**: Emulates a production event stream with per-sample trust scoring and anomaly alerting.
3. **Batch Reliability Audit**: Upload any CSV dataset or evaluate synthetic batches to review risk tier breakdowns and export audited datasets.
