import pickle
import numpy as np
import cv2
# from keras.applications.vgg16 import VGG16,preprocess_input


from keras_vggface.utils import preprocess_input as preprocess_input1
from tensorflow.keras.models import load_model as load_model1
# class Model:
#     def load_model(self, path):
#         with open(path, 'rb') as f:
#             self.model = pickle.load(f)

#     def get_features(self, img_path):
#         img = cv2.imread(img_path)
#         img = cv2.resize(img, (224, 224))
#         img = np.expand_dims(img, axis=0)
#         img = preprocess_input(img)

#         return self.model.predict(img).flatten()
#     def get_features_by_img(self, img):
#         img = cv2.resize(img, (224, 224))
#         img = np.expand_dims(img, axis=0)
#         img = preprocess_input(img)

#         return self.model.predict(img).flatten()

#     def summary(self):
#         print(self.model.summary())


class Model1:
    def load_model(self, path):
        if path.endswith('.h5'):
            self.model = load_model1(path)
        elif path.endswith('.pkl'):
            with open(path, 'rb') as f:
                self.model = pickle.load(f)
        else:
            raise ValueError("Unsupported model file format. Use .h5 or .pkl")

    def get_features(self, img_path):
        img = cv2.imread(img_path)
        img = cv2.resize(img, (224, 224))
        img = np.expand_dims(img, axis=0)
        img = img.astype('float32') 
        img = preprocess_input1(img)

        return self.model.predict(img).flatten()
    def get_features_by_img(self, img):
        img = cv2.resize(img, (224, 224))
        img = np.expand_dims(img, axis=0)
        img = img.astype('float32')  
        img = preprocess_input1(img)

        return self.model.predict(img).flatten()
    def summary(self):
        print(self.model.summary())

