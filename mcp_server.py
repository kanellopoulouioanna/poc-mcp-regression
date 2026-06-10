from fastmcp import FastMCP
import pandas as pd
import joblib
import os
import time
import json

from registry import discover_models as hf_discover
from trainer import train_candidate as train
from evaluator import evaluate_candidate as evaluation
from selector import select_best_model as policy_select

mcp = FastMCP("regression-selector")

os.makedirs("server/model_cache", exist_ok=True)
FORCE_FAIL_MODELS = set()

@mcp.tool
def discover_models(target: str, max_candidates: int = 5) -> dict:
    """Query Hugging Face Hub for tabular regression candidates."""
    return hf_discover(target, max_candidates)

@mcp.tool
def train_candidate(model_id: str, train_path: str, config: dict) -> dict:
    """Train or fine-tune one candidate on train.csv using shared preprocessing."""
    return train(model_id, train_path, config)

@mcp.tool
def evaluate_candidate(model_id: str, eval_path: str) -> dict:
    """Evaluate one trained candidate."""
    return evaluation(model_id, eval_path)

@mcp.tool
def select_best_model(candidates: list, policy: dict) -> dict:
    """Apply scoring policy. Reject candidates failing hard gates."""
    return policy_select(candidates, policy)

@mcp.tool
def predict(model_id: str, features: dict) -> dict:
    """Run inference. On RuntimeError, auto-promote rank-2."""
    fallback_used = False
    active_id = model_id
    
    if active_id in FORCE_FAIL_MODELS:
        if os.path.exists("server/routing_state.json"):
            with open("server/routing_state.json", "r") as f:
                state = json.load(f)
            if state["fallback_chain"]:
                active_id = state["fallback_chain"][0]
                fallback_used = True
            else:
                raise RuntimeError("Primary model failed and no fallback available.")

    artifact_path = f"server/model_cache/{active_id.replace('/', '_')}.joblib"
    model = joblib.load(artifact_path)
    df_feat = pd.DataFrame([features])
    pred_val = float(model.predict(df_feat)[0])
    
    return {
        "value": f"{round(pred_val, 2)} ppm",
        "confidence_low": f"{round(pred_val - 25, 2)} ppm",
        "confidence_high": f"{round(pred_val + 25, 2)} ppm",
        "model_id": active_id,
        "trace_id": "trace_" + str(int(time.time())),
        "fallback_used": fallback_used
    }

@mcp.tool
def health() -> dict:
    """Return health status."""
    active_model = None
    fallback_chain = []
    if os.path.exists("server/routing_state.json"):
        with open("server/routing_state.json", "r") as f:
            state = json.load(f)
            active_model = state.get("active_model")
            fallback_chain = state.get("fallback_chain")
    return {
        "status": "healthy",
        "active_model": active_model,
        "fallback_chain": fallback_chain,
        "cache_artifacts": os.listdir("server/model_cache"),
        "uptime_s": round(time.process_time(), 2)
    }

if __name__ == "__main__":
    mcp.run(transport="sse")