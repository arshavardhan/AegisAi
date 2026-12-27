"""
AegisAI - Interactive Production Trust & Reliability Hub
Hugging Face Space Application
"""

import os
import sys
import time
import tempfile
import numpy as np
import pandas as pd
import gradio as gr

# Ensure local aegis package is discoverable
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from aegis import AegisModel

# -----------------------------------------------------------------------------
# 1. Model Initialization
# -----------------------------------------------------------------------------
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "production_sample.aegis")

def get_or_create_model():
    if os.path.exists(MODEL_PATH):
        try:
            return AegisModel.load(MODEL_PATH)
        except Exception as e:
            print(f"Warning: Failed to load existing model bundle: {e}. Rebuilding...")

    # Fallback auto-train in memory if bundle is missing
    from sklearn.ensemble import RandomForestClassifier
    np.random.seed(42)
    X_train = np.random.normal(0.0, 1.0, size=(1000, 5))
    y_train = ((X_train[:, 0] * 1.5 + X_train[:, 1] * 0.8 - X_train[:, 2] * 1.2) > 0).astype(int)

    clf = RandomForestClassifier(n_estimators=50, random_state=42)
    clf.fit(X_train, y_train)

    X_val = np.random.normal(0.0, 1.0, size=(400, 5))
    y_val = ((X_val[:, 0] * 1.5 + X_val[:, 1] * 0.8 - X_val[:, 2] * 1.2) > 0).astype(int)

    shield = AegisModel(clf)
    shield.fit(X_train)
    shield.calibrate(X_val, y_val, method="isotonic")
    try:
        shield.save(MODEL_PATH, metadata={"domain": "generic_multivariate", "features": 5})
    except Exception:
        pass
    return shield

model = get_or_create_model()

# -----------------------------------------------------------------------------
# 2. Logic Functions
# -----------------------------------------------------------------------------

def evaluate_features(f0, f1, f2, f3, f4):
    sample = np.array([[float(f0), float(f1), float(f2), float(f3), float(f4)]])
    t0 = time.perf_counter()
    report = model.predict(sample)
    raw_probs = model.wrapper.predict_proba(sample)[0]
    latency_ms = (time.perf_counter() - t0) * 1000.0

    trust_pct = report.trust_score * 100.0
    rec = report.recommendation.value
    risk = report.risk_level.value

    # Determine badge styling
    badge_colors = {
        "Auto Approve": ("#059669", "#D1FAE5", "AUTO APPROVE - High Reliability"),
        "Requires Human Review": ("#EA580C", "#FFEDD5", "HUMAN REVIEW REQUIRED"),
        "Reject Prediction": ("#DC2626", "#FEE2E2", "REJECT - Low Reliability"),
    }
    text_color, bg_color, label_text = badge_colors.get(rec, ("#4B5563", "#F3F4F6", rec))

    badge_html = f"""
    <div style="background-color: {bg_color}; border: 2px solid {text_color}; border-radius: 12px; padding: 14px 20px; text-align: center; margin-bottom: 12px;">
        <span style="font-size: 1.15rem; font-weight: 800; color: {text_color}; letter-spacing: 0.5px;">{label_text}</span>
        <div style="font-size: 0.85rem; color: #374151; margin-top: 4px;">Risk Assessment: <b>{risk.upper()}</b> | Latency: <b>{latency_ms:.2f} ms</b></div>
    </div>
    """

    # Trust Score Gauge HTML
    gauge_color = "#10B981" if trust_pct >= 80 else ("#F59E0B" if trust_pct >= 50 else "#EF4444")
    gauge_html = f"""
    <div style="background: linear-gradient(135deg, #1E293B 0%, #0F172A 100%); border-radius: 16px; padding: 20px; text-align: center; color: white; box-shadow: 0 4px 6px -1px rgba(0,0,0,0.1);">
        <div style="font-size: 0.85rem; text-transform: uppercase; letter-spacing: 1.5px; opacity: 0.8;">Aegis Composite Trust Score</div>
        <div style="font-size: 3.2rem; font-weight: 900; color: {gauge_color}; margin: 8px 0; line-height: 1;">{trust_pct:.1f}%</div>
        <div style="width: 100%; background: #334155; height: 10px; border-radius: 5px; overflow: hidden; margin: 10px auto;">
            <div style="width: {min(100.0, max(0.0, trust_pct))}%; background: {gauge_color}; height: 100%; transition: width 0.4s ease;"></div>
        </div>
        <div style="font-size: 0.8rem; opacity: 0.7;">Calculated from Isotonic Calibration, Shannon Entropy & Multivariate Z-Score</div>
    </div>
    """

    # Probabilities dict
    prob_dict = {f"Class {i}": float(p) for i, p in enumerate(raw_probs)}

    # Uncertainty & OOD text
    ood_status = "DETECTED ANOMALY" if report.ood else "Clean In-Distribution"
    ood_details = f"{ood_status} (max |Z|: {report.metadata['ood_raw_score']:.2f})"
    uncertainty_details = f"{report.uncertainty:.4f} (Max Confidence: {report.confidence * 100:.1f}%)"

    return gauge_html, badge_html, prob_dict, uncertainty_details, ood_details, f"{latency_ms:.2f} ms"

def load_preset(scenario_name):
    if scenario_name == "normal":
        return 0.3, -0.2, 0.4, 0.1, -0.3
    elif scenario_name == "boundary":
        return -0.05, 0.08, -0.02, 0.05, -0.04
    elif scenario_name == "anomaly":
        return 8.5, -9.2, 7.8, 10.0, -8.0
    return 0.0, 0.0, 0.0, 0.0, 0.0

def run_stream_simulation(num_events=12):
    np.random.seed(int(time.time() % 10000))
    events = []
    
    for i in range(num_events):
        rnd = np.random.rand()
        if rnd < 0.65:
            feats = np.random.normal(0.0, 0.8, size=5)
            origin = "In-Distribution"
        elif rnd < 0.85:
            feats = np.random.normal(0.0, 0.15, size=5)
            origin = "Decision Boundary"
        else:
            feats = np.random.normal(0.0, 1.0, size=5) + np.random.choice([-7.0, 7.5], size=5)
            origin = "Out-of-Distribution Attack"

        t0 = time.perf_counter()
        rep = model.predict(feats.reshape(1, -1))
        lat = (time.perf_counter() - t0) * 1000.0

        rec_badge = rep.recommendation.value

        events.append({
            "ID": f"EVT-{1000 + i}",
            "Origin Type": origin,
            "Pred Class": rep.prediction,
            "Calibrated Conf": f"{rep.confidence * 100:.1f}%",
            "Shannon Entropy": f"{rep.uncertainty:.3f}",
            "OOD Flag": "OOD" if rep.ood else "Normal",
            "Trust Score": f"{rep.trust_score * 100:.1f}%",
            "Risk Tier": rep.risk_level.value.upper(),
            "Governance": rec_badge,
            "Latency": f"{lat:.2f} ms",
        })

    df = pd.DataFrame(events)
    clean_pct = (df["Governance"] == "Auto Approve").mean() * 100.0
    ood_pct = (df["OOD Flag"] == "OOD").mean() * 100.0
    mean_trust = np.mean([float(x.replace("%", "")) for x in df["Trust Score"]])

    kpi_html = f"""
    <div style="display: flex; gap: 15px; margin-bottom: 15px;">
        <div style="flex: 1; background: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 10px; padding: 15px; text-align: center;">
            <div style="font-size: 0.8rem; color: #64748B; font-weight: 600;">STREAM EVENTS</div>
            <div style="font-size: 1.8rem; font-weight: 800; color: #0F172A;">{num_events}</div>
        </div>
        <div style="flex: 1; background: #F0FDF4; border: 1px solid #BBF7D0; border-radius: 10px; padding: 15px; text-align: center;">
            <div style="font-size: 0.8rem; color: #16A34A; font-weight: 600;">ACCEPT RATE</div>
            <div style="font-size: 1.8rem; font-weight: 800; color: #15803D;">{clean_pct:.1f}%</div>
        </div>
        <div style="flex: 1; background: #FEF2F2; border: 1px solid #FECACA; border-radius: 10px; padding: 15px; text-align: center;">
            <div style="font-size: 0.8rem; color: #DC2626; font-weight: 600;">OOD ANOMALY RATE</div>
            <div style="font-size: 1.8rem; font-weight: 800; color: #B91C1C;">{ood_pct:.1f}%</div>
        </div>
        <div style="flex: 1; background: #EFF6FF; border: 1px solid #BFDBFE; border-radius: 10px; padding: 15px; text-align: center;">
            <div style="font-size: 0.8rem; color: #2563EB; font-weight: 600;">AVERAGE TRUST</div>
            <div style="font-size: 1.8rem; font-weight: 800; color: #1D4ED8;">{mean_trust:.1f}%</div>
        </div>
    </div>
    """
    return kpi_html, df

def audit_dataset(file_obj):
    if file_obj is None:
        np.random.seed(123)
        X_test = np.random.normal(0.0, 1.0, size=(40, 5))
        X_outliers = np.random.normal(6.0, 2.0, size=(10, 5))
        X_combined = np.vstack([X_test, X_outliers])
        df_input = pd.DataFrame(X_combined, columns=[f"feat_{i}" for i in range(5)])
    else:
        try:
            df_input = pd.read_csv(file_obj.name)
        except Exception as e:
            print(f"CSV read failed: {e}")
            return "<div style='color: red;'>Failed to read the CSV file.</div>", None, None

    numeric_df = df_input.select_dtypes(include=[np.number])
    if numeric_df.shape[1] < 5:
        return "<div style='color: red;'>CSV must contain at least 5 numeric columns.</div>", None, None

    features = numeric_df.iloc[:, :5].to_numpy()
    res_df = model.predict_to_dataframe(features)

    final_df = pd.concat([numeric_df.iloc[:, :5].reset_index(drop=True), res_df], axis=1)

    total = len(final_df)
    accept_rate = (final_df["recommendation"] == "Auto Approve").mean() * 100.0
    ood_rate = final_df["ood"].mean() * 100.0
    avg_trust = final_df["trust_score"].mean() * 100.0

    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".csv", prefix="aegis_audit_")
    final_df.to_csv(tmp.name, index=False)

    summary_html = f"""
    <div style="background: #F8FAFC; border: 1px solid #CBD5E1; border-radius: 12px; padding: 20px; margin-bottom: 15px;">
        <h3 style="margin-top: 0; color: #0F172A;">Dataset Audit Summary</h3>
        <div style="display: grid; grid-template-columns: repeat(4, 1fr); gap: 15px; text-align: center;">
            <div style="background: white; padding: 12px; border-radius: 8px; border: 1px solid #E2E8F0;">
                <div style="font-size: 0.75rem; color: #64748B;">SAMPLES AUDITED</div>
                <div style="font-size: 1.6rem; font-weight: 800; color: #0F172A;">{total}</div>
            </div>
            <div style="background: white; padding: 12px; border-radius: 8px; border: 1px solid #E2E8F0;">
                <div style="font-size: 0.75rem; color: #16A34A;">CLEAN ACCEPTANCE</div>
                <div style="font-size: 1.6rem; font-weight: 800; color: #16A34A;">{accept_rate:.1f}%</div>
            </div>
            <div style="background: white; padding: 12px; border-radius: 8px; border: 1px solid #E2E8F0;">
                <div style="font-size: 0.75rem; color: #DC2626;">OOD DETECTED</div>
                <div style="font-size: 1.6rem; font-weight: 800; color: #DC2626;">{ood_rate:.1f}%</div>
            </div>
            <div style="background: white; padding: 12px; border-radius: 8px; border: 1px solid #E2E8F0;">
                <div style="font-size: 0.75rem; color: #2563EB;">MEAN TRUST SCORE</div>
                <div style="font-size: 1.6rem; font-weight: 800; color: #2563EB;">{avg_trust:.1f}%</div>
            </div>
        </div>
    </div>
    """
    return summary_html, final_df.head(15), tmp.name

# -----------------------------------------------------------------------------
# 3. Gradio Interface Construction
# -----------------------------------------------------------------------------
custom_css = """
.gradio-container {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif !important;
}
.hero-header {
    background: linear-gradient(135deg, #1E1E2F 0%, #2A2B47 100%);
    color: white;
    padding: 24px 30px;
    border-radius: 16px;
    margin-bottom: 24px;
    box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.1);
}
.hero-header h1 {
    font-size: 2.2rem;
    font-weight: 900;
    margin: 0;
    letter-spacing: -0.5px;
}
.hero-header p {
    font-size: 1.05rem;
    color: #94A3B8;
    margin: 6px 0 0 0;
}
.badge-pill {
    display: inline-block;
    padding: 4px 10px;
    border-radius: 20px;
    font-size: 0.75rem;
    font-weight: 700;
    background: #3B82F6;
    color: white;
    margin-left: 10px;
}
"""

with gr.Blocks(title="AegisAI - AI Reliability & Trust Engine") as demo:
    with gr.Column(elem_classes=["hero-header"]):
        gr.HTML("""
        <div>
            <h1>AegisAI <span class="badge-pill">Production Shield</span></h1>
            <p>Model-Agnostic AI Reliability Engine: Calibration, Shannon Entropy & Out-of-Distribution Anomaly Protection.</p>
        </div>
        """)

    with gr.Tabs():
        # TAB 1: Real-Time Trust Scanner
        with gr.Tab("Real-Time Trust Scanner"):
            with gr.Row():
                with gr.Column(scale=5):
                    gr.Markdown("### Input Feature Vector")
                    gr.Markdown("Adjust values manually or click a preset test scenario below:")

                    with gr.Row():
                        btn_preset_normal = gr.Button("In-Distribution", size="sm", variant="secondary")
                        btn_preset_boundary = gr.Button("Boundary Uncertainty", size="sm", variant="secondary")
                        btn_preset_anomaly = gr.Button("OOD Attack Outlier", size="sm", variant="secondary")

                    f0 = gr.Slider(minimum=-10.0, maximum=10.0, value=0.3, step=0.1, label="Feature 0 (Input X0)")
                    f1 = gr.Slider(minimum=-10.0, maximum=10.0, value=-0.2, step=0.1, label="Feature 1 (Input X1)")
                    f2 = gr.Slider(minimum=-10.0, maximum=10.0, value=0.4, step=0.1, label="Feature 2 (Input X2)")
                    f3 = gr.Slider(minimum=-10.0, maximum=10.0, value=0.1, step=0.1, label="Feature 3 (Input X3)")
                    f4 = gr.Slider(minimum=-10.0, maximum=10.0, value=-0.3, step=0.1, label="Feature 4 (Input X4)")

                    btn_evaluate = gr.Button("Analyze Reliability & Trust", variant="primary", size="lg")

                with gr.Column(scale=7):
                    gr.Markdown("### Live Trust Evaluation & Governance")
                    out_gauge = gr.HTML()
                    out_badge = gr.HTML()

                    with gr.Row():
                        with gr.Column():
                            gr.Markdown("#### Calibrated Class Probabilities")
                            out_probs = gr.Label(num_top_classes=2, label="Probabilities")
                        with gr.Column():
                            gr.Markdown("#### Uncertainty & OOD Diagnostics")
                            out_uncertainty = gr.Textbox(label="Predictive Uncertainty (Shannon Entropy)", interactive=False)
                            out_ood = gr.Textbox(label="OOD Anomaly Detection (Z-Score)", interactive=False)
                            out_latency = gr.Textbox(label="Inference Latency", interactive=False)

            eval_inputs = [f0, f1, f2, f3, f4]
            eval_outputs = [out_gauge, out_badge, out_probs, out_uncertainty, out_ood, out_latency]

            btn_evaluate.click(fn=evaluate_features, inputs=eval_inputs, outputs=eval_outputs)

            def set_normal():
                vals = load_preset("normal")
                return vals + evaluate_features(*vals)

            def set_boundary():
                vals = load_preset("boundary")
                return vals + evaluate_features(*vals)

            def set_anomaly():
                vals = load_preset("anomaly")
                return vals + evaluate_features(*vals)

            btn_preset_normal.click(fn=set_normal, outputs=eval_inputs + eval_outputs)
            btn_preset_boundary.click(fn=set_boundary, outputs=eval_inputs + eval_outputs)
            btn_preset_anomaly.click(fn=set_anomaly, outputs=eval_inputs + eval_outputs)

            demo.load(fn=evaluate_features, inputs=eval_inputs, outputs=eval_outputs)

        # TAB 2: Live Stream Simulator
        with gr.Tab("Real-Time Stream Simulator"):
            gr.Markdown("### Simulated Production Ingestion Pipeline")
            gr.Markdown("Simulates real-time inference requests passing through the Aegis trust shield and reports the measured latency.")
            with gr.Row():
                stream_count = gr.Slider(minimum=5, maximum=30, value=12, step=1, label="Number of Events to Simulate")
                btn_run_stream = gr.Button("Simulate Incoming Event Stream", variant="primary")

            stream_kpi = gr.HTML()
            stream_table = gr.Dataframe(interactive=False, label="Live Stream Governance Log")

            btn_run_stream.click(fn=run_stream_simulation, inputs=[stream_count], outputs=[stream_kpi, stream_table])

        # TAB 3: Batch Reliability Audit
        with gr.Tab("Batch Reliability Audit"):
            gr.Markdown("### Dataset Reliability & Trust Audit")
            gr.Markdown("Upload any CSV dataset with numerical features (or click Audit Synthetic Batch) to evaluate dataset-wide calibration, uncertainty, and OOD anomalies.")

            with gr.Row():
                file_input = gr.File(label="Upload CSV File (Optional)", file_types=[".csv"])
                btn_audit = gr.Button("Run Batch Reliability Audit", variant="primary")

            audit_kpi = gr.HTML()
            audit_table = gr.Dataframe(interactive=False, label="Audited Records (Preview)")
            audit_download = gr.File(label="Download Audited CSV Report")

            btn_audit.click(fn=audit_dataset, inputs=[file_input], outputs=[audit_kpi, audit_table, audit_download])

        # TAB 4: Framework Architecture & API
        with gr.Tab("Architecture & API"):
            gr.Markdown("""
            ### How AegisAI Works

            AegisAI wraps any trained scikit-learn, PyTorch, XGBoost, LightGBM, or Hugging Face classifier with an intelligent reliability layer:

            ```python
            from aegis import AegisModel

            # 1. Wrap your model in 1 line
            shield = AegisModel(your_trained_model)

            # 2. Fit reference components (OOD detection & probability calibration)
            shield.fit(X_train)
            shield.calibrate(X_val, y_val, method="isotonic")

            # 3. Reliable predictions with automated governance
            report = shield.predict(new_sample)
            print(f"Trust Score: {report.trust_score * 100:.1f}%")
            print(f"Governance Action: {report.recommendation.value}")
            # -> 'Auto Approve', 'Requires Human Review' or 'Reject Prediction'
            ```

            ### Mathematical Foundation
            - **Calibrated Confidence ($C$)**: Non-parametric isotonic regression or Platt scaling adjusts predicted probabilities towards empirical frequencies.
            - **Predictive Uncertainty ($U$)**: Normalized Shannon Entropy measures epistemic ambiguity:
              $$H(P) = -\\sum_{i=1}^K p_i \\log_K p_i$$
            - **Out-of-Distribution Penalty ($Z$)**: The largest per-feature Z-score measures shift from reference training distribution:
              $$Z(x) = \\max_j \\left| \\frac{x_j - \\mu_j}{\\sigma_j} \\right|$$
            - **Composite Trust Score ($T$)**:
              $$T(x) = 0.5\\,C(x) + 0.3\\,(1 - H(x)) + 0.2\\,(1 - \\min(1, Z(x) / \\tau))$$
            """)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
