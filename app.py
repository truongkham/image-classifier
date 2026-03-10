import streamlit as st
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from PIL import Image
import numpy as np
import pickle

# ---- Define same CNN class ----
class CNN(nn.Module):
    def __init__(self):
        super(CNN, self).__init__()
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(128 * 4 * 4, 512)
        self.fc2 = nn.Linear(512, 10)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.5)

    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))
        x = self.pool(self.relu(self.conv3(x)))
        x = x.view(-1, 128 * 4 * 4)
        x = self.dropout(self.relu(self.fc1(x)))
        x = self.fc2(x)
        return x

# Load model
model = CNN()
model.load_state_dict(torch.load('src/model.pth',
                      map_location=torch.device('cpu')))
model.eval()

# Load classes
with open('src/classes.pkl', 'rb') as f:
    classes = pickle.load(f)

# Class emojis
emojis = {
    'airplane': '✈️',
    'automobile': '🚗',
    'bird': '🐦',
    'cat': '🐱',
    'deer': '🦌',
    'dog': '🐶',
    'frog': '🐸',
    'horse': '🐴',
    'ship': '🚢',
    'truck': '🚚'
}

# Transform for input image
transform = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

# App UI
st.title("🖼️ Image Classifier")
st.write("Upload an image to classify it into one of 10 categories!")

# Show categories
st.subheader("Categories:")
cols = st.columns(5)
for i, cls in enumerate(classes):
    with cols[i % 5]:
        st.write(f"{emojis[cls]} {cls}")

st.markdown("---")

# Upload image
uploaded_file = st.file_uploader(
    "Upload an image...", type=['jpg', 'jpeg', 'png'])

if uploaded_file is not None:
    # Show uploaded image
    image = Image.open(uploaded_file).convert('RGB')
    st.image(image, caption='Uploaded Image', width=300)

    # Predict button
    if st.button("🔮 Classify Image"):
        # Preprocess
        img_tensor = transform(image).unsqueeze(0)

        # Predict
        with torch.no_grad():
            outputs = model(img_tensor)
            probabilities = torch.softmax(outputs, dim=1)[0]
            predicted_idx = torch.argmax(probabilities).item()
            predicted_class = classes[predicted_idx]
            confidence = probabilities[predicted_idx].item() * 100

        # Show result
        st.markdown("---")
        st.subheader("Prediction Result:")
        st.success(f"{emojis[predicted_class]} **{predicted_class.upper()}** "
                   f"(Confidence: {confidence:.1f}%)")

        # Show all probabilities
        st.subheader("All Probabilities:")
        for i, cls in enumerate(classes):
            prob = probabilities[i].item() * 100
            st.progress(int(prob),
                text=f"{emojis[cls]} {cls}: {prob:.1f}%")