import json
import torch
import torch.nn as nn
import streamlit as st

from PIL import Image
from torchvision import transforms, models


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_PATH = "models/resnet18_finetune.pth"


with open("class_names.json", "r") as f:
    class_names = json.load(f)

num_classes = len(class_names)


def load_model():
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.to(DEVICE)
    model.eval()
    return model


def predict_top5(image, model):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    input_tensor = transform(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        outputs = model(input_tensor)
        probabilities = torch.softmax(outputs, dim=1)
        top_probs, top_indices = torch.topk(probabilities, 5)

    results = []

    for i in range(5):
        index = top_indices[0][i].item()
        prob = top_probs[0][i].item() * 100
        results.append((class_names[index], prob))

    return results


st.title("Pokemon Classification with Transfer Learning")

st.write("Upload a Pokemon image and the model will predict the Top-5 possible names.")

uploaded_file = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png"])

model = load_model()

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")

    st.image(image, caption="Uploaded Image", use_container_width=True)

    results = predict_top5(image, model)

    st.subheader("Top-5 Predictions")

    for i, (name, prob) in enumerate(results, start=1):
        st.write(f"{i}. {name} ({prob:.2f}%)")