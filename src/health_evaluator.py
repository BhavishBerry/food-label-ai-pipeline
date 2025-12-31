
def evaluate_health(nutrients: dict) -> dict:
    """
    Evaluates healthiness based on nutrient thresholds (approximate traffic light system).
    Assumes values are per 100g.
    """
    verdict = "Unknown"
    warnings = []
    positive_notes = []
    
    # Thresholds (Red / High) per 100g
    # These are rough approximations of 'High' in UK Traffic Light system
    HIGH_SUGAR = 22.5
    HIGH_FAT = 17.5
    HIGH_SAT_FAT = 5.0
    HIGH_SODIUM_MG = 600 # 1.5g salt
    
    # Check checks
    is_unhealthy = False
    
    # Sugar
    sugar = nutrients.get('sugar_g')
    if sugar is not None:
        if sugar > HIGH_SUGAR:
            warnings.append(f"High Sugar ({sugar}g > {HIGH_SUGAR}g)")
            is_unhealthy = True
        elif sugar < 5.0:
            positive_notes.append("Low Sugar")
            
    # Saturated Fat
    sat_fat = nutrients.get('saturated_fat_g')
    if sat_fat is not None:
        if sat_fat > HIGH_SAT_FAT:
            warnings.append(f"High Sat. Fat ({sat_fat}g > {HIGH_SAT_FAT}g)")
            is_unhealthy = True
            
    # Sodium
    sodium = nutrients.get('sodium_mg')
    if sodium is not None:
        if sodium > HIGH_SODIUM_MG:
            warnings.append(f"High Sodium ({sodium}mg > {HIGH_SODIUM_MG}mg)")
            is_unhealthy = True
            
    # Verdict Logic
    if is_unhealthy:
        verdict = "Unhealthy"
    elif not warnings and (nutrients.get('energy_kcal') is not None):
        # If we have data and no warnings
        verdict = "Healthy" # Simplification
    elif not any(nutrients.values()):
        verdict = "No Data Detected"
    else:
        verdict = "Moderate"

    return {
        "verdict": verdict,
        "warnings": warnings,
        "positives": positive_notes
    }
