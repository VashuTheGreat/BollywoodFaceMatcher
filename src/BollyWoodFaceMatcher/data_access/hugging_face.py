

import logging
from src.BollyWoodFaceMatcher.constants import HUGGING_FACE_BASE_URL
from utils.asyncHandler import asyncHandler
import os
class HuggingFace:
    def __init__(self):
        logging.info("Initializing HuggingFace data access")
        self.base_url=HUGGING_FACE_BASE_URL
        def completeUrl(url_to_add:str):
            return os.path.join(self.base_url,url_to_add)

        self.completeUrl=completeUrl    

    @asyncHandler
    async def get_image(self,url_to_add:str):
        complete_url = self.completeUrl(url_to_add=url_to_add)
        logging.info(f"Generated complete URL: {complete_url}")
        return complete_url