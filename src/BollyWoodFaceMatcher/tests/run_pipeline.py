from dotenv import load_dotenv
load_dotenv()


import os
import sys

sys.path.append(os.getcwd())


from src.BollyWoodFaceMatcher.pipelines.run_pipeline import RunPipeline

from src.BollyWoodFaceMatcher.entity.config_entity import FaceMatcherConfig
import asyncio
from logger import *


face_config=FaceMatcherConfig()
pipeline=RunPipeline(config_entity=face_config)
print(asyncio.run(pipeline.initiate_pipeline(image_path="test.jpg")))