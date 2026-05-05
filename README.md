# Pokemon Image Classification (Transfer Learning)

## 1. Overview

This project classifies Pokémon images using transfer learning (CNN models).
It also includes a Streamlit GUI that shows **Top-5 predictions** for an uploaded image.

---

## 2. Dataset

* Pokémon image dataset (~7000 images, ~150 classes)
* Source: Kaggle

Download from: https://www.kaggle.com/datasets/lantian773030/pokemonclassification

---

## 3. Models (Experiments)

| Experiment | Model           | Strategy  |
| ---------- | --------------- | --------- |
| Exp 1      | ResNet18        | Freeze    |
| Exp 2      | ResNet18        | Fine-tune |
| Exp 3      | MobileNetV2     | Freeze    |
| Exp 4      | EfficientNet-B0 | Fine-tune |

---

## 4. Results

| Model                       | Accuracy | Precision | Recall | F1-score |
| --------------------------- | -------- | --------- | ------ | -------- |
| ResNet18 (freeze)           | 0.76     | 0.79      | 0.77   | 0.75     |
| ResNet18 (fine-tune)        | 0.94     | 0.94      | 0.94   | 0.95     |
| MobileNetV2 (freeze)        | 0.75     | 0.78      | 0.77   | 0.75     |
| EfficientNet-B0 (fine-tune) | 0.94     | 0.9       | 0.94   | 0,94     |

---

## 5. Example Output



---

## 6. Run

### Install

```
pip install -r requirements.txt
```

### Train

Run notebook:

```
pokemon_training.ipynb
```

### GUI

```
streamlit run app.py
```

---
