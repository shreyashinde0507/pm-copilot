"""
Calculate weighted scores for model comparison
"""

import json

# Load results
with open("all_models_comparison_with_opus.json", 'r') as f:
    results = json.load(f)

# Extract metrics
models = []
for result in results:
    models.append({
        "name": result["model_name"],
        "quality": result["avg_quality_score"],
        "speed": result["avg_response_time"],
        "cost": result["total_cost"],
    })

print("Raw Metrics:")
print("="*80)
for m in models:
    print(f"{m['name']:<25} Quality: {m['quality']}/10  Speed: {m['speed']:.2f}s  Cost: ${m['cost']:.4f}")

# Normalize metrics to 0-10 scale
# Quality: already 0-10
# Speed: invert and normalize (faster = higher score)
# Cost: invert and normalize (cheaper = higher score)

max_speed = max(m["speed"] for m in models)
min_speed = min(m["speed"] for m in models)
speed_range = max_speed - min_speed if max_speed != min_speed else 1

max_cost = max(m["cost"] for m in models)
min_cost = min(m["cost"] for m in models)
cost_range = max_cost - min_cost if max_cost != min_cost else 1

for m in models:
    # Normalize speed (invert: faster = better)
    m["speed_score"] = 10 * (max_speed - m["speed"]) / speed_range if speed_range > 0 else 5

    # Normalize cost (invert: cheaper = better)
    m["cost_score"] = 10 * (max_cost - m["cost"]) / cost_range if cost_range > 0 else 5

print("\n\nNormalized Scores (0-10 scale, higher is better):")
print("="*80)
for m in models:
    print(f"{m['name']:<25} Quality: {m['quality']:.1f}  Speed: {m['speed_score']:.1f}  Cost: {m['cost_score']:.1f}")

# Define weighting scenarios
scenarios = {
    "Balanced": {
        "quality": 0.40,
        "speed": 0.30,
        "cost": 0.30,
        "description": "Equal importance to all factors"
    },
    "Quality-Focused": {
        "quality": 0.60,
        "speed": 0.20,
        "cost": 0.20,
        "description": "Prioritize answer quality over speed/cost"
    },
    "Student/Hobbyist": {
        "quality": 0.35,
        "speed": 0.15,
        "cost": 0.50,
        "description": "Budget-conscious, cost matters most"
    },
    "Production": {
        "quality": 0.30,
        "speed": 0.50,
        "cost": 0.20,
        "description": "Speed-critical applications"
    },
}

print("\n\nWeighted Scores by Use Case:")
print("="*80)

for scenario_name, weights in scenarios.items():
    print(f"\n{scenario_name} ({weights['description']})")
    print(f"Weights: Quality={weights['quality']*100:.0f}%, Speed={weights['speed']*100:.0f}%, Cost={weights['cost']*100:.0f}%")
    print("-"*80)

    # Calculate weighted scores
    for m in models:
        weighted_score = (
            m["quality"] * weights["quality"] +
            m["speed_score"] * weights["speed"] +
            m["cost_score"] * weights["cost"]
        )
        m[f"{scenario_name}_score"] = weighted_score

    # Sort by weighted score
    sorted_models = sorted(models, key=lambda x: x[f"{scenario_name}_score"], reverse=True)

    for rank, m in enumerate(sorted_models, 1):
        score = m[f"{scenario_name}_score"]
        print(f"  {rank}. {m['name']:<25} Score: {score:.2f}/10")

# Determine overall winner
print("\n\n" + "="*80)
print("RECOMMENDATIONS BY USE CASE:")
print("="*80)

for scenario_name in scenarios.keys():
    sorted_models = sorted(models, key=lambda x: x[f"{scenario_name}_score"], reverse=True)
    winner = sorted_models[0]
    print(f"\n{scenario_name}: {winner['name']} (Score: {winner[f'{scenario_name}_score']:.2f}/10)")

# Save detailed results
output = {
    "scenarios": scenarios,
    "models": models,
}

with open("weighted_scores.json", 'w') as f:
    json.dump(output, f, indent=2)

print("\n✓ Detailed results saved to: weighted_scores.json")
