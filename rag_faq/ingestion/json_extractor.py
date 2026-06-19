import json
import os
from typing import List
from loguru import logger

class JSONExtractor:
    def __init__(self, json_path: str):
        self.json_path = json_path
        logger.info(f"Initialized JSONExtractor with path: {self.json_path}")

    def fetch_all(self) -> List[dict]:
        """Loads and parses the FAQ records from the JSON file."""
        if not os.path.exists(self.json_path):
            error_msg = f"JSON source file not found at: {self.json_path}"
            logger.error(error_msg)
            raise FileNotFoundError(error_msg)
        
        try:
            with open(self.json_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            if not isinstance(data, list):
                logger.warning(f"JSON data is not a list. Converting to list of 1 element.")
                data = [data]
                
            logger.info(f"Successfully loaded {len(data)} documents from JSON file.")
            return data
        except Exception as e:
            logger.error(f"Failed to read/parse JSON file: {e}")
            raise

    def close(self):
        """No persistent connection to close for JSON file."""
        logger.debug("Closing JSONExtractor (noop).")
