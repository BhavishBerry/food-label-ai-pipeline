
import re

def clean_ocr_output(raw_text_list: list[str]) -> str:
    """
    Cleans and normalizes OCR text output.
    
    Args:
        raw_text_list (list[str]): List of strings from OCR.
        
    Returns:
        str: cleaned, lowercased, single string of text.
    """
    if not raw_text_list:
        return ""

    # Join lines with space
    full_text = " ".join(raw_text_list)
    
    # Lowercase
    full_text = full_text.lower()
    
    # Normalize whitespace
    full_text = re.sub(r'\s+', ' ', full_text).strip()
    
    # Common OCR Typos for Nutrition Labels (expanded)
    corrections = {
        # Sodium variations
        r'sodlum': 'sodium',
        r'sodlurn': 'sodium',
        r'sodiurn': 'sodium',
        r's0dium': 'sodium',
        
        # Calories/Energy variations
        r'calorles': 'calories',
        r'calodes': 'calories',
        r'cal0ries': 'calories',
        r'eneroy': 'energy',
        r'energ[yi]': 'energy',
        r'enerqy': 'energy',
        
        # Key normalization
        r'total fat': 'total_fat',
        r'totalfat': 'total_fat',
        r'saturated fat': 'saturated_fat',
        r'sat\.?\s*fat': 'saturated_fat',
        r'trans fat': 'trans_fat',
        
        # Sugar variations
        r'sugars': 'sugar',
        r'suqar': 'sugar',
        r'su9ar': 'sugar',
        
        # Protein variations
        r'prote[i1]n': 'protein',
        r'protem': 'protein',
        r'g protein': 'protein',
        
        # Carbohydrate variations
        r'carbohydrates?': 'carbohydrate',
        r'carbs?': 'carbohydrate',
        
        # Common character confusions
        r'q ': 'g ',  # 'q' often mistaken for 'g'
        r'(\d+)\s*9\b': r'\1g',  # '9' often mistaken for 'g' after number
        r'(\d+)\s*0\s*g\b': r'\1.0g',  # '10 0 g' -> '10.0g'
        r'(\d+)\s*[oO]\s*g\b': r'\1.0g',  # 'o' mistaken for '0'
        r'l(\d)': r'1\1',  # 'l' before digit -> '1'
        r'(\d)l': r'\11',  # 'l' after digit -> '1'
        
        # Kcal variations
        r'kcal': 'kcal',
        r'k cal': 'kcal',
        r'k\.cal': 'kcal',
    }
    
    for bad, good in corrections.items():
        full_text = re.sub(bad, good, full_text, flags=re.IGNORECASE)
        
    return full_text
