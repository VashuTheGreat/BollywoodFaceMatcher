from src.BollyWoodFaceMatcher.components.match_face import FaceMatcher
from utils.asyncHandler import asyncHandler
from src.BollyWoodFaceMatcher.entity.config_entity import FaceMatcherConfig
from src.BollyWoodFaceMatcher.data_access.hugging_face import HuggingFace
import logging
class RunPipeline:
    def __init__(self,config_entity:FaceMatcherConfig):
        logging.info("Initializing RunPipeline")
        self.face_matcher=FaceMatcher(config_entity=config_entity)
        self.hugging_face=HuggingFace()

        

    @asyncHandler
    async def initiate_pipeline(self,image_path:str)->list:
        logging.info(f"Pipeline initiated for image: {image_path}")
        results = await self.face_matcher.initiate_face_match(image_path)
        
        final_results = []
        for res in results:
            full_url = await self.hugging_face.get_image(res["match_path"])
            res["result_url"] = full_url
            final_results.append(res)
            
        logging.info(f"Pipeline completed with {len(final_results)} results.")
        return final_results
        
