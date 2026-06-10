import json

def select_best_model(candidates: list, policy: dict) -> dict:
    valid_candidates = []
    gates = policy["hard_gates"]
    weights = policy["weights"]
    
    for c in candidates:
        print(f"Model: {c['model_id']} | MAE: {c['mae']} (Max: {gates['mae_max']}) | Latency: {c['p95_latency_ms']}ms (Max: {gates['p95_latency_ms_max']})")
        if c["mae"] <= gates["mae_max"] and c["p95_latency_ms"] <= gates["p95_latency_ms_max"]:
            valid_candidates.append(c)
            
            
    if not valid_candidates:
        return {"error": "No candidates passed the hard gates."}
        
    for c in valid_candidates:
        c["score"] = round((weights["mae"] * c["mae"]) + (weights["rmse"] * c["rmse"]) + (weights["p95_latency_ms"] * c["p95_latency_ms"]), 2)
        
    valid_candidates.sort(key=lambda x: x["score"])

    print("\n SERVER RANKINGS (Sorted by score) ")
    for rank, c in enumerate(valid_candidates, 1):
        print(f"Rank {rank}: {c['model_id']} | Final Score: {c['score']}")
    
    winner = valid_candidates[0]["model_id"]
    fallback_chain = [c["model_id"] for c in valid_candidates[1:]]
    
    routing_state = {"active_model": winner, "fallback_chain": fallback_chain}
    with open("server/routing_state.json", "w") as f:
        json.dump(routing_state, f)
        
    return {
        "winner_model_id": winner,
        "rank_table": valid_candidates,
        "policy_applied": policy,
        "fallback_chain": fallback_chain
    }