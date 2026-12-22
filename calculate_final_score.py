"""
Calculate weighted linear combination score (0-1) for each model
Formula: Score = w1*quality + w2*speed + w3*cost (all normalized to 0-1)
"""

import json

# Load results
with open("all_models_comparison_with_opus.json", 'r') as f:
    results = json.load(f)

# Extract raw metrics
models = []
for result in results:
    models.append({
        "name": result["model_name"],
        "quality_raw": result["avg_quality_score"],  # 0-10 scale
        "speed_raw": result["avg_response_time"],    # seconds (lower = better)
        "cost_raw": result["total_cost"],            # dollars (lower = better)
    })

print("="*80)
print("RAW METRICS")
print("="*80)
print(f"{'Model':<25} {'Quality':<12} {'Speed':<12} {'Cost'}")
print("-"*80)
for m in models:
    print(f"{m['name']:<25} {m['quality_raw']:.1f}/10{'':<6} {m['speed_raw']:.2f}s{'':<6} ${m['cost_raw']:.4f}")

# STEP 1: Normalize all metrics to 0-1 scale
print("\n" + "="*80)
print("STEP 1: NORMALIZE METRICS TO 0-1 SCALE")
print("="*80)

# Quality: already 0-10, divide by 10
for m in models:
    m["quality_norm"] = m["quality_raw"] / 10.0

print("\nQuality (higher = better, divide by 10):")
for m in models:
    print(f"  {m['name']:<25} {m['quality_raw']:.1f}/10 → {m['quality_norm']:.3f}")

# Speed: normalize to 0-1, invert so faster = higher score
speeds = [m["speed_raw"] for m in models]
max_speed = max(speeds)
min_speed = min(speeds)
speed_range = max_speed - min_speed

for m in models:
    # Invert: (max - value) / range gives higher score to faster models
    m["speed_norm"] = (max_speed - m["speed_raw"]) / speed_range if speed_range > 0 else 0.5

print("\nSpeed (faster = better, normalize 0-1):")
for m in models:
    print(f"  {m['name']:<25} {m['speed_raw']:.2f}s → {m['speed_norm']:.3f}")

# Cost: normalize to 0-1, invert so cheaper = higher score
costs = [m["cost_raw"] for m in models]
max_cost = max(costs)
min_cost = min(costs)
cost_range = max_cost - min_cost

for m in models:
    # Invert: (max - value) / range gives higher score to cheaper models
    m["cost_norm"] = (max_cost - m["cost_raw"]) / cost_range if cost_range > 0 else 0.5

print("\nCost (cheaper = better, normalize 0-1):")
for m in models:
    print(f"  {m['name']:<25} ${m['cost_raw']:.4f} → {m['cost_norm']:.3f}")

# STEP 2: Define weights
print("\n" + "="*80)
print("STEP 2: ASSIGN WEIGHTS")
print("="*80)

# You can adjust these weights based on what's most important
weights = {
    "quality": 0.40,   # 40% - Quality matters most for PM advice
    "speed": 0.30,     # 30% - Speed is important for user experience
    "cost": 0.30,      # 30% - Cost matters for sustainability
}

print(f"\nWeights (must sum to 1.0):")
print(f"  Quality: {weights['quality']*100:.0f}%")
print(f"  Speed:   {weights['speed']*100:.0f}%")
print(f"  Cost:    {weights['cost']*100:.0f}%")
print(f"  Total:   {sum(weights.values())*100:.0f}%")

# STEP 3: Calculate weighted scores
print("\n" + "="*80)
print("STEP 3: CALCULATE WEIGHTED LINEAR COMBINATION SCORE")
print("="*80)
print("\nFormula: Score = (w_q × quality) + (w_s × speed) + (w_c × cost)")
print(f"Score = ({weights['quality']} × quality) + ({weights['speed']} × speed) + ({weights['cost']} × cost)\n")

for m in models:
    score = (
        weights["quality"] * m["quality_norm"] +
        weights["speed"] * m["speed_norm"] +
        weights["cost"] * m["cost_norm"]
    )
    m["final_score"] = score

# Sort by final score
models_sorted = sorted(models, key=lambda x: x["final_score"], reverse=True)

print("BREAKDOWN:")
print("-"*80)
print(f"{'Model':<25} {'Q×w':<10} {'S×w':<10} {'C×w':<10} {'Final Score'}")
print("-"*80)
for m in models_sorted:
    q_contrib = weights["quality"] * m["quality_norm"]
    s_contrib = weights["speed"] * m["speed_norm"]
    c_contrib = weights["cost"] * m["cost_norm"]
    print(f"{m['name']:<25} {q_contrib:.3f}{'':<5} {s_contrib:.3f}{'':<5} {c_contrib:.3f}{'':<5} {m['final_score']:.3f}")

# FINAL RESULTS
print("\n" + "="*80)
print("FINAL RESULTS (0-1 SCALE)")
print("="*80)
print(f"{'Rank':<6} {'Model':<25} {'Weighted Score':<20} {'Grade'}")
print("-"*80)

for rank, m in enumerate(models_sorted, 1):
    score = m["final_score"]

    # Assign grade
    if score >= 0.9:
        grade = "A+ (Excellent)"
    elif score >= 0.8:
        grade = "A (Very Good)"
    elif score >= 0.7:
        grade = "B (Good)"
    elif score >= 0.6:
        grade = "C (Acceptable)"
    else:
        grade = "D (Poor)"

    medal = "🥇" if rank == 1 else "🥈" if rank == 2 else "🥉" if rank == 3 else ""
    print(f"{rank}. {medal:<3} {m['name']:<25} {score:.3f} ({score*100:.1f}%){'':<5} {grade}")

# Save results
output = {
    "weights": weights,
    "models": models_sorted,
}

with open("final_weighted_scores.json", 'w') as f:
    json.dump(output, f, indent=2)

print("\n✓ Results saved to: final_weighted_scores.json")
