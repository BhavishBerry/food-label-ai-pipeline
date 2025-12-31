
import easyocr
import numpy as np
import cv2
import logging

# Configure logger
logger = logging.getLogger(__name__)

class OCRProcessor:
    def __init__(self, languages=['en'], gpu=True):
        """
        Initialize EasyOCR reader.
        Args:
            languages (list): List of language codes.
            gpu (bool): Use GPU if available.
        """
        logger.info(f"Loading EasyOCR model for languages: {languages}")
        try:
            self.reader = easyocr.Reader(languages, gpu=gpu)
            logger.info("EasyOCR model loaded successfully.")
        except Exception as e:
            logger.error(f"Failed to initialize EasyOCR: {e}")
            raise

    def preprocess_image(self, image: np.ndarray) -> np.ndarray:
        """
        Preprocess image for better OCR accuracy.
        Handles low light, colored backgrounds, and small text.
        """
        # Convert to grayscale if needed
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        # Resize if too small (OCR works better on larger images)
        h, w = gray.shape[:2]
        if w < 300:
            scale = 300 / w
            gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        
        # Apply CLAHE (Contrast Limited Adaptive Histogram Equalization)
        # This helps with uneven lighting and low contrast
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
        
        # Denoise
        denoised = cv2.fastNlMeansDenoising(enhanced, None, h=10, templateWindowSize=7, searchWindowSize=21)
        
        # Adaptive thresholding for better text separation
        # Use both and pick best result
        thresh_adaptive = cv2.adaptiveThreshold(
            denoised, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2
        )
        
        # Also try Otsu's method
        _, thresh_otsu = cv2.threshold(denoised, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        # Return the enhanced grayscale (often works better than binary for EasyOCR)
        return denoised

    def extract_text(self, image: np.ndarray) -> list[str]:
        """
        Extract text from an image with preprocessing.
        Args:
            image (np.ndarray): Image array (RGB or BGR).
        Returns:
            list[str]: List of detected text lines.
        """
        try:
            # Preprocess the image
            processed = self.preprocess_image(image)
            logger.info(f"Image preprocessed: {processed.shape}")
            
            # Try OCR on preprocessed image first
            results = self.reader.readtext(processed, detail=0, paragraph=False)
            
            # If poor results, try original image too
            if len(results) < 3 or all(len(r) < 3 for r in results):
                logger.info("Trying OCR on original image as fallback...")
                results_orig = self.reader.readtext(image, detail=0, paragraph=False)
                if len(results_orig) > len(results):
                    results = results_orig
            
            logger.info(f"OCR extracted {len(results)} text segments")
            return results
        except Exception as e:
            logger.error(f"OCR extraction failed: {e}")
            return []
