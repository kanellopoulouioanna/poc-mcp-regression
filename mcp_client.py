import asyncio
from fastmcp import Client

FEATURES_SAMPLE = {
    "wind_speed_10m": 3.2,
    "hour_sin": 0.5,
    "hour_cos": 0.86,
    "doy_sin": -0.2,
    "doy_cos": 0.98
}

POLICY = {
    "weights": {"mae": 0.6, "rmse": 0.2, "p95_latency_ms": 0.2},
    "hard_gates": {"mae_max": 80.0, "p95_latency_ms_max": 1500}
}

async def run():
    async with Client("http://localhost:8000/sse") as client:

        print("\n--- Step 1: Discovering Models ---")
        result = await client.call_tool("discover_models", {"target": "co2_ppm_target", "max_candidates": 3})
        result = result.data 
        print("Found candidates:", result)


        print("\n--- Step 2: Training Candidates ---")
        trained = []
        for c in result["candidates"]:
            print(f"Training {c['model_id']}...")
            t_res = await client.call_tool("train_candidate", {
                "model_id": c["model_id"],
                "train_path": "data/train.csv",
                "config": {"n_estimators": 50}
            })
            trained.append(t_res.data)


        print("\n--- Step 3: Evaluating Candidates ---")
        evaluated = []
        for t in trained:
            print(f"Evaluating {t['model_id']}...")
            e_res = await client.call_tool("evaluate_candidate", {
                "model_id": t["model_id"],
                "eval_path": "data/validation.csv"
            })
            evaluated.append(e_res.data)
        print("Evaluation results:", evaluated)


        print("\n--- Step 4: Selecting Best Model ---")
        selection = await client.call_tool("select_best_model", {
            "candidates": evaluated, 
            "policy": POLICY
        })
        selection = selection.data 
        print("Winner Selected:", selection["winner_model_id"])
        print("Fallback Chain:", selection["fallback_chain"])


        print("\n--- Step 5: Regular Prediction ---")
        prediction = await client.call_tool("predict", {
            "model_id": selection["winner_model_id"],
            "features": FEATURES_SAMPLE
        })
        prediction = prediction.data
        print("Prediction Response:", prediction)


if __name__ == "__main__":
    asyncio.run(run())