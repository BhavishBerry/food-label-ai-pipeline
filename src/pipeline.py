
import logging
from .ocr import OCRProcessor
from .text_cleaner import clean_ocr_output
from .nutrient_parser import parse_nutrients
from .health_evaluator import evaluate_health
import numpy as np

# Configure logger
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class FoodLabelPipeline:
    def __init__(self):
        logger.info("Initializing Post-OCR Pipeline...")
        self.ocr = OCRProcessor(languages=['en'])
        logger.info("Pipeline initialized.")

    def process(self, image_crop: np.ndarray):
        """
        Run the full pipeline on a cropped label image.
        """
        # 1. OCR
        logger.info("Running OCR...")
        raw_text_list = self.ocr.extract_text(image_crop)
        logger.info(f"Raw OCR output: {raw_text_list}")
        
        # 2. Text Cleaning
        clean_text = clean_ocr_output(raw_text_list)
        logger.info(f"Cleaned Text: {clean_text}")
        
        # 3. Nutrient Parsing
        nutrients = parse_nutrients(clean_text)
        logger.info(f"Parsed Nutrients: {nutrients}")
        
        # 4. Health Evaluation
        health_report = evaluate_health(nutrients)
        logger.info(f"Health Report: {health_report}")
        
        return {
            "raw_text": raw_text_list,
            "clean_text": clean_text,
            "nutrients": nutrients,
            "health": health_report
        }
