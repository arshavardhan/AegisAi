import sys
import os

# Add hf_space to path
sys.path.insert(0, os.path.abspath("hf_space"))

from app import evaluate_features, run_stream_simulation, audit_dataset, load_preset

print("Testing evaluate_features (normal)...")
f_vals = load_preset("normal")
res = evaluate_features(*f_vals)
print("Normal evaluation success! Latency:", res[5])

print("Testing evaluate_features (anomaly)...")
f_vals_anom = load_preset("anomaly")
res_anom = evaluate_features(*f_vals_anom)
print("Anomaly evaluation success! Diagnostics:", res_anom[4])

print("Testing run_stream_simulation...")
kpi, df_stream = run_stream_simulation(5)
print("Stream simulation success! Rows:", len(df_stream))

print("Testing audit_dataset (synthetic)...")
kpi_aud, df_aud, tmp_path = audit_dataset(None)
print("Audit dataset success! Rows:", len(df_aud), "Saved report:", os.path.exists(tmp_path))

print("\nALL HF SPACE TESTS PASSED PERFECTLY!")
