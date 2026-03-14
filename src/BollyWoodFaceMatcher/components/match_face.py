
from utils.asyncHandler import asyncHandler
from src.BollyWoodFaceMatcher.entity.config_entity import FaceMatcherConfig
from src.BollyWoodFaceMatcher.constants import SHAPE
from torchvision import transforms
from exception import MyException
from sklearn.metrics.pairwise import cosine_similarity
import sys
import cv2
from PIL import Image
import torch
import torchvision.models as models
import torch.nn as nn
from src.BollyWoodFaceMatcher.constants import DEVICE
import numpy as np
from tqdm import tqdm
import pickle
from pathlib import Path
import io

import logging

import numpy as np


# gpu trained tensors stored h isilye unpacking
class CPU_Unpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module == 'torch.storage' and name == '_load_from_bytes':
            return lambda b: torch.load(io.BytesIO(b), map_location='cpu')
        else: return super().find_class(module, name)
class FaceMatcher:
    def __init__(self,config_entity:FaceMatcherConfig):
        logging.info("Initializing FaceMatcher component")
        self.face_matcher_config=config_entity
        logging.info(f"Loading ResNet50 model for feature extraction on {DEVICE}")
        model=models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
        self.feature_extractor=nn.Sequential(*list(model.children())[:-1]).to(DEVICE)

        
    
    @asyncHandler
    async def transpose_image(self,image_path:str):
        logging.info(f"Preprocessing image with OpenCV: {image_path}")
        
        img = cv2.imread(image_path)
        if img is None:
            logging.error(f"Could not read image: {image_path}")
            raise MyException(f"Could not read image: {image_path}", sys)
            
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
        
        if len(faces) > 0:
            logging.info(f"Face found at locations: {faces}")
            (x, y, w, h) = faces[0]
            face = img[y:y+h, x:x+w]
            face_rgb = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
            face_pil = Image.fromarray(face_rgb)

            preprocess=transforms.Compose([
                transforms.Resize((256,256)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std =[0.229, 0.224, 0.225]
                )
            ])

            return preprocess(face_pil).unsqueeze(0)
        
        logging.error("No face found in the image")
        raise MyException("Face Not Found in the image",sys)  

    @asyncHandler
    async def find_most_similar_relation(self, image_feature, top_n=5) -> list:
        logging.info(f"Finding top {top_n} similar faces from {self.face_matcher_config.feature_model_path}")
        
        try:
            with open(self.face_matcher_config.feature_model_path, "rb") as f:
                feature_dict = CPU_Unpickler(f).load()
            
            image_paths = list(feature_dict.keys())
            values = list(feature_dict.values())
            
            def to_numpy(v):
                if isinstance(v, torch.Tensor):
                    return v.cpu().numpy()
                return v

            all_features = np.array([to_numpy(v[0]).flatten() for v in values])
            all_names = [v[1] for v in values]
            
            input_feat = image_feature.reshape(1, -1)
            
            # Calculate cosine similarity
            sim = cosine_similarity(input_feat, all_features)[0]
            
            # Get top N indices sorted by similarity score (descending)
            top_indices = sim.argsort()[-top_n:][::-1]
            
            results = []
            for idx in top_indices:
                results.append({
                    "match_name": all_names[idx].replace("_", " "),
                    "match_path": image_paths[idx],
                    "similarity": float(sim[idx])
                })
                logging.info(f"Match: {all_names[idx]} (Similarity: {sim[idx]:.4f})")
            
            return results
            
        except Exception as e:
            logging.error(f"Error during similarity search: {e}")
            raise MyException(f"Failed to find similar face: {e}", sys)
        



    @asyncHandler
    async def extract_feature(self,preprocessed_image):
        logging.info("Extracting features from preprocessed image")
        self.feature_extractor.eval()

        with torch.no_grad():
            x=preprocessed_image.to(DEVICE)
            feat = self.feature_extractor(x)
            feat = feat.view(-1).cpu().numpy()

            return feat

    @asyncHandler
    async def initiate_face_match(self,image_path:str):
        logging.info(f"Initiating face match for {image_path}")
        transposed_image=await self.transpose_image(image_path=image_path)

        image_features=await self.extract_feature(preprocessed_image=transposed_image)
        logging.info("Features extracted successfully, performing similarity search")
        return await self.find_most_similar_relation(image_feature=image_features)



        