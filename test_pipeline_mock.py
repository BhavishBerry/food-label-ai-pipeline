
import unittest
from unittest.mock import MagicMock, patch
import numpy as np
import sys
import os

# Add current dir to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.pipeline import FoodLabelPipeline

class TestPipeline(unittest.TestCase):
    def setUp(self):
        # Mock OCR to avoid loading heavy model
        self.pipeline = FoodLabelPipeline()
        self.pipeline.ocr = MagicMock()
        
    def test_high_sugar_unhealthy(self):
        # Mock OCR output
        # "Sugar 30g" -> should be Unhealthy
        self.pipeline.ocr.extract_text.return_value = [
            "Nutrition Facts",
            "Energy 200 kcal",
            "Total Fat 10g",
            "Sugars 30g", # High (>22.5)
            "Protein 5g"
        ]
        
        dummy_image = np.zeros((100, 100, 3), dtype=np.uint8)
        result = self.pipeline.process(dummy_image)
        
        self.assertEqual(result['nutrients']['energy_kcal'], 200)
        self.assertEqual(result['nutrients']['sugar_g'], 30)
        self.assertEqual(result['health']['verdict'], "Unhealthy")
        self.assertTrue(any("High Sugar" in w for w in result['health']['warnings']))

    def test_healthy_product(self):
        # Mock OCR output
        self.pipeline.ocr.extract_text.return_value = [
            "Energy 50 kcal",
            "Fat 1.0g",
            "Saturated Fat 0.1g",
            "Sugar 2g",
            "Salt 0.5g"
        ]
        
        dummy_image = np.zeros((100, 100, 3), dtype=np.uint8)
        result = self.pipeline.process(dummy_image)
        
        print(f"DEBUG RESULTS: {result}") # Debug print
        self.assertEqual(result['nutrients']['sugar_g'], 2)
        # Salt 0.5g -> Sodium 200mg
        self.assertAlmostEqual(result['nutrients']['sodium_mg'], 200.0, delta=1.0)
        self.assertEqual(result['health']['verdict'], "Healthy")

    def test_ocr_typo_fixing(self):
        # Mock OCR output with typos
        self.pipeline.ocr.extract_text.return_value = [
            "Sodlum 500mg", # Sodium
            "Calorles 100" # Calories
        ]
        
        dummy_image = np.zeros((100, 100, 3), dtype=np.uint8)
        result = self.pipeline.process(dummy_image)
        
        self.assertEqual(result['nutrients']['sodium_mg'], 500)
        self.assertEqual(result['nutrients']['energy_kcal'], 100)

if __name__ == '__main__':
    unittest.main()
