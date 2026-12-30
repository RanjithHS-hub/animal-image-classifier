# AI-Based Animal Image Classifier (Dog vs Horse)

## 1. Project Description

The AI-Based Animal Image Classifier is a Python-based mini project that uses Deep Learning and Computer Vision to identify animals from uploaded images.

The application classifies an uploaded image into one of two categories:
- Dog
- Horse

It also displays the predicted animal's species and biological family.

## 2. Technologies Used

- Python
- TensorFlow and Keras
- Streamlit
- MobileNetV2 (Pre-trained Deep Learning Model)
- NumPy
- Pillow (PIL)
- ImageDataGenerator

## 3. Features

- Upload animal images in JPG, JPEG, and PNG formats.
- Automatically classify the uploaded image.
- Identify whether the image contains a dog or a horse.
- Display the predicted species.
- Display the biological family of the animal.
- Simple and user-friendly web interface.

## 4. Animal Classification Details

| Animal | Species | Biological Family |
|---|---|---|
| Dog | Canis lupus familiaris | Canidae |
| Horse | Equus caballus | Equidae |

## 5. Project Folder Structure

```text
mini project image classifier/
│
├── dataset/
│   ├── train/
│   │   ├── dog/
│   │   └── horse/
│   │
│   └── validation/
│       ├── dog/
│       └── horse/
│
├── train.py
├── stream.py
├── dog_horse_model.h5
└── README.md
```

## 6. Installation

Install the required Python libraries using:

```bash
pip install tensorflow streamlit numpy pillow
```

## 7. Model Training

Run the training Python file:

```bash
python train.py
```

The model is trained using dog and horse images and saved as:

```text
dog_horse_model.h5
```

## 8. Running the Application

Run the following command in the terminal:

```bash
python -m streamlit run stream.py
```

The application will open in your web browser.

If it does not open automatically, visit:

```text
http://localhost:8501
```

## 9. How to Use the Application

1. Open the Streamlit application.
2. Click the Browse Files button.
3. Select an image of a dog or horse from your computer.
4. The application displays the uploaded image.
5. The AI model predicts the animal.
6. The application displays the predicted species and biological family.

## 10. Expected Output

**Example 1: Dog Image**

- Predicted Animal: Dog
- Species: Canis lupus familiaris
- Family: Canidae

**Example 2: Horse Image**

- Predicted Animal: Horse
- Species: Equus caballus
- Family: Equidae

## 11. Future Enhancements

- Add more animal categories.
- Improve classification accuracy using larger datasets.
- Display prediction confidence.
- Add more biological information about animals.
- Support real-time animal detection using a webcam.

## 12. Conclusion

The AI-Based Animal Image Classifier demonstrates how Artificial Intelligence and Deep Learning can be used for animal image recognition.

By using the MobileNetV2 pre-trained model and Streamlit, the project provides a simple interface for classifying dog and horse images and displaying their species and biological families.

---

**Project Type:** Mini Project

**Domain:** Artificial Intelligence and Machine Learning

**Programming Language:** Python
