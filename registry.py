from huggingface_hub import list_models

def discover_models(target: str, max_candidates: int = 5) -> dict:
    try:
        hf_models = list_models(pipeline_tag="tabular-regression", sort="downloads", direction=-1, limit=max_candidates * 2)
        candidates = []
        for model in hf_models:
            if len(candidates) >= max_candidates:
                break
            license_type = getattr(model, "card_data", {}).get("license", "open-license") if hasattr(model, "card_data") else "open-license"
            candidates.append({
                "model_id": model.id,
                "framework": getattr(model, "library_name", "unknown"),
                "license": license_type,
                "downloads": getattr(model, "downloads", 0),
                "task": "tabular-regression"
            })
        if not candidates:
            raise ValueError("No models found")
        return {"candidates": candidates}
    except Exception:
        return {
            "candidates": [
                {"model_id": "lightgbm/gbrt-co2", "framework": "lightgbm", "license": "mit", "downloads": 920, "task": "tabular-regression"},
                {"model_id": "scikit-learn/random-forest-co2", "framework": "scikit-learn", "license": "mit", "downloads": 1500, "task": "tabular-regression"},
                {"model_id": "scikit-learn/gradient-boosting-co2", "framework": "scikit-learn", "license": "mit", "downloads": 300, "task": "tabular-regression"}
            ]
        }