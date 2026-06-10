import pandas as pd
import numpy as np
import joblib
import time
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

def evaluate_candidate(model_id: str, eval_path: str) -> dict:
    df = pd.read_csv(eval_path)
    FEATURES = ["wind_speed_10m", "hour_sin", "hour_cos", "doy_sin", "doy_cos"]
    TARGET = "co2_ppm_target"
    
    artifact_path = f"server/model_cache/{model_id.replace('/', '_')}.joblib"
    model = joblib.load(artifact_path)
    
    latencies = []
    predictions = []
    for _, row in df[FEATURES].iterrows():
        single_row = row.to_frame().T
        t0 = time.time()
        pred = model.predict(single_row)[0]
        latencies.append((time.time() - t0) * 1000)
        predictions.append(pred)
        
    p95_latency = float(np.percentile(latencies, 95))
    mae = float(mean_absolute_error(df[TARGET], predictions))
    rmse = float(np.sqrt(mean_squared_error(df[TARGET], predictions)))
    r2 = float(r2_score(df[TARGET], predictions))
    
    return {
        "model_id": model_id,
        "mae": round(mae, 2),
        "rmse": round(rmse, 2),
        "r2": round(r2, 3),
        "p95_latency_ms": round(p95_latency, 2)
    }