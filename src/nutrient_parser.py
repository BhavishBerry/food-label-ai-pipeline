
import re

def parse_nutrients(text: str) -> dict:
    """
    Parses unstructured text to extract nutrition information.
    Uses flexible regex patterns to handle OCR errors and varied formats.
    
    Args:
        text (str): Cleaned text string.
        
    Returns:
        dict: Structured data containing nutrient values (per 100g if detected, else raw).
    """
    data = {
        "energy_kcal": None,
        "fat_g": None,
        "saturated_fat_g": None,
        "sugar_g": None,
        "sodium_mg": None,
        "protein_g": None,
        "carbohydrate_g": None
    }
    
    # --- Helper to extract first float match after a key ---
    def extract_val(patterns, text_block):
        """Try multiple patterns and return first match."""
        for pattern in patterns:
            regex = pattern + r'[:\s]*(\d+(?:[.,]\d+)?)\s*(?:g|gm|gms|gram)?'
            match = re.search(regex, text_block, re.IGNORECASE)
            if match:
                try:
                    # Handle both . and , as decimal separator
                    val = match.group(1).replace(',', '.')
                    return float(val)
                except ValueError:
                    continue
        return None

    # --- Energy (most variable) ---
    energy_patterns = [
        r'energy[:\s]*(\d+(?:[.,]\d+)?)\s*k?cal',
        r'calories?[:\s]*(\d+(?:[.,]\d+)?)',
        r'kcal[:\s]*(\d+(?:[.,]\d+)?)',
        r'cal[:\s]*(\d+(?:[.,]\d+)?)',
        r'(\d+(?:[.,]\d+)?)\s*k?cal',  # Just number followed by kcal
    ]
    for pattern in energy_patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            try:
                val = match.group(1).replace(',', '.')
                data['energy_kcal'] = float(val)
                break
            except (ValueError, IndexError):
                continue

    # --- Fat ---
    data['fat_g'] = extract_val([
        r'total[\s_]?fat',
        r'fat[\s_]?total',
        r'\bfat\b',
    ], text)
    
    # --- Saturated Fat ---
    data['saturated_fat_g'] = extract_val([
        r'saturated[\s_]?fat',
        r'sat[\s_\.]*fat',
        r'of which saturates',
    ], text)
    
    # --- Sugar ---
    data['sugar_g'] = extract_val([
        r'sugar[s]?',
        r'of which sugars?',
        r'total[\s_]?sugar',
    ], text)
    
    # --- Carbohydrates ---
    data['carbohydrate_g'] = extract_val([
        r'carbohydrate[s]?',
        r'carbs?',
        r'total[\s_]?carb',
    ], text)
    
    # --- Sodium ---
    # Sodium can be in mg or g
    sodium_match = re.search(r'sodium[:\s]*(\d+(?:[.,]\d+)?)\s*(mg|g|mg/g)?', text, re.IGNORECASE)
    if sodium_match:
        try:
            val = float(sodium_match.group(1).replace(',', '.'))
            unit = sodium_match.group(2) or 'mg'
            if unit.lower() == 'g':
                val *= 1000  # convert to mg
            data['sodium_mg'] = val
        except (ValueError, IndexError):
            pass
    
    # If 'salt' is present and 'sodium' is not, convert salt (g) to sodium (mg)
    if data['sodium_mg'] is None:
        salt_val = extract_val([r'\bsalt\b'], text)
        if salt_val is not None:
            # Sodium = Salt / 2.5 * 1000 (salt is NaCl, we want Na)
            data['sodium_mg'] = (salt_val / 2.5) * 1000

    # --- Protein ---
    data['protein_g'] = extract_val([
        r'protein[s]?',
        r'prot[\s\.]*',
    ], text)

    return data
