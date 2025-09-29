from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import numpy as np
import os

# Load trained model
model = load_model("animal_classifier.h5")

# Load class mapping from training data
train_datagen = ImageDataGenerator(rescale=1./255)
train_data = train_datagen.flow_from_directory("datasets/train",
                                               target_size=(224,224),
                                               batch_size=32,
                                               class_mode='categorical')

class_labels = {v: k for k, v in train_data.class_indices.items()}

# Test images folder
test_folder = "test_images"

if not os.path.exists(test_folder):
    os.makedirs(test_folder)
    print(f"Folder '{test_folder}' created. Put images inside to test.")
elif len(os.listdir(test_folder)) == 0:
    print(f"No images found in '{test_folder}'. Put images inside to test.")
else:
    for img_name in os.listdir(test_folder):
        img_path = os.path.join(test_folder, img_name)
        img = image.load_img(img_path, target_size=(224,224))
        img_array = image.img_to_array(img)/255.0
        img_array = np.expand_dims(img_array, axis=0)

        pred = model.predict(img_array)
        pred_class_index = np.argmax(pred, axis=1)[0]
        pred_class_label = class_labels[pred_class_index]

        print(f"{img_name} → Predicted class: {pred_class_label}")
