import torch
HUGGING_FACE_BASE_URL="https://huggingface.co/datasets/VashuTheGreat2/bollywood_celeb_faces/resolve/main/bollywood_celeb_faces/"

DEVICE="cuda" if torch.cuda.is_available() else "cpu"
LOGS_DIR = "logs"
SHAPE=(8664,2048)