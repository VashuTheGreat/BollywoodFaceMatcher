from model import Model1
model = Model1()
model.load_model('model1.h5')
import pickle
with open("filenames.pkl", "rb") as f:
    filenames = pickle.load(f)


features1=[]
v=0
for filename in filenames:
    v+=1
    print(f"{v}/{len(filenames)}")
    features1.append([filename,model.get_features(filename)])

with open("features.pkl", "wb") as f:
    pickle.dump(features1, f)