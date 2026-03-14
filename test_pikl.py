import pickle

with open("artifacts/models/feature.pkl", "rb") as f:
    data = pickle.load(f)

print(data)