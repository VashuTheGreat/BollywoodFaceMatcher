from utils.asyncHandler import asyncHandler
from src.BollyWoodFaceMatcher.entity.config_entity import FaceMatcherConfig
from src.BollyWoodFaceMatcher.constants import DEVICE
from exception import MyException
from facenet_pytorch import InceptionResnetV1
from torchvision import transforms
from PIL import Image
from pathlib import Path
import logging
import torch
import numpy as np
import cv2
import pickle
import sys


def _cosine_distance(query_vector: np.ndarray, feature_matrix: np.ndarray) -> np.ndarray:
    query_vector = query_vector.reshape(-1)
    query_norm = np.linalg.norm(query_vector)

    if query_norm == 0:
        query_norm = np.finfo(np.float32).eps

    feature_norms = np.linalg.norm(feature_matrix, axis=1)
    feature_norms = np.where(feature_norms == 0, np.finfo(np.float32).eps, feature_norms)

    dot_products = feature_matrix @ query_vector
    cosine_sim = dot_products / (feature_norms * query_norm)

    return 1 - cosine_sim


class FaceMatcher:
    def __init__(self, config_entity: FaceMatcherConfig):
        logging.info("Initializing FaceMatcher component")
        self.face_matcher_config = config_entity

        self.feature_extractor = InceptionResnetV1(pretrained='vggface2').eval().to(DEVICE)

        self.preprocess = transforms.Compose([
            transforms.Resize((160, 160)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5],
                                 std=[0.5, 0.5, 0.5])
        ])

    @asyncHandler
    async def transpose_image(self, image_path: str):
        img = cv2.imread(image_path)

        if img is None:
            raise MyException(f"Could not read image: {image_path}", sys)

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )

        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30)
        )

        if len(faces) == 0:
            raise MyException("Face Not Found in the image", sys)

        (x, y, w, h) = faces[0]
        face = img[y:y + h, x:x + w]

        face_rgb = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
        face_pil = Image.fromarray(face_rgb)

        return self.preprocess(face_pil).unsqueeze(0)

    @asyncHandler
    async def extract_feature(self, preprocessed_image):
        self.feature_extractor.eval()

        with torch.no_grad():
            x = preprocessed_image.to(DEVICE)
            feat = self.feature_extractor(x)
            return feat.view(-1).cpu().numpy()

    @asyncHandler
    async def find_most_similar_relation(self, image_feature, top_n=5):
        try:
            feature_path = Path(self.face_matcher_config.feature_model_path)

            if not feature_path.exists():
                raise FileNotFoundError(f"Feature file not found at {feature_path}")

            with feature_path.open("rb") as f:
                feature_dict = pickle.load(f)

            stored_paths = []
            stored_names = []
            stored_arrays = []

            for path, (feat_tensor, celeb_name) in feature_dict.items():
                if isinstance(feat_tensor, torch.Tensor):
                    array = feat_tensor.cpu().numpy().reshape(-1)
                else:
                    array = np.asarray(feat_tensor).reshape(-1)

                stored_paths.append(path)
                stored_names.append(celeb_name)
                stored_arrays.append(array)

            if not stored_arrays:
                return []

            all_features = np.stack(stored_arrays)
            input_feat = image_feature.reshape(-1)

            dist = _cosine_distance(input_feat, all_features)
            top_indices = np.argsort(dist)[:top_n]

            results = []
            for idx in top_indices:
                results.append({
                    "match_name": stored_names[idx].replace("_", " "),
                    "match_path": stored_paths[idx],
                    "distance": float(dist[idx])
                })

            return results

        except Exception as e:
            raise MyException(f"Failed to find similar face: {e}", sys)

    @asyncHandler
    async def initiate_face_match(self, image_path: str):
        transposed_image = await self.transpose_image(image_path=image_path)
        image_features = await self.extract_feature(preprocessed_image=transposed_image)
        return await self.find_most_similar_relation(image_feature=image_features)