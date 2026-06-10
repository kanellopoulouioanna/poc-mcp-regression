import pandas as pd
import joblib
import time

def train_candidate(model_id: str, train_path: str, config: dict) -> dict:
    start_time = time.time()
    df = pd.read_csv(train_path)
    
    FEATURES = ["wind_speed_10m", "hour_sin", "hour_cos", "doy_sin", "doy_cos"]
    TARGET = "co2_ppm_target"
    
    X, y = df[FEATURES], df[TARGET]
    
    if "lightgbm" in model_id.lower():
        from lightgbm import LGBMRegressor
        model = LGBMRegressor(n_estimators=300, random_state=42)
    elif "gradient" in model_id.lower():
        from sklearn.ensemble import GradientBoostingRegressor
        model = GradientBoostingRegressor(n_estimators=300, random_state=42)
    else:
        from sklearn.ensemble import RandomForestRegressor
        model = RandomForestRegressor(n_estimators=300, random_state=42)
        
    model.fit(X, y)
    
    artifact_path = f"server/model_cache/{model_id.replace('/', '_')}.joblib"
    joblib.dump(model, artifact_path)
    
    return {
        "model_id": model_id,
        "artifact_path": artifact_path,
        "duration_s": round(time.time() - start_time, 3),
        "data_hash": str(hash(tuple(df.index))),
        "hyperparams": config
    }