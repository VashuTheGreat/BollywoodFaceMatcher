from dataclasses import dataclass
import os

@dataclass
class FaceMatcherConfig:
    feature_model_path:str=os.path.join("artifacts","models","feature.pkl")
