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

### ResNet18 (freeze)
Stable baseline. Fast to train since only the classifier is updated. Lower accuracy because feature extractor is not adapted to Pokémon images.

![ResNet18 (freeze)](resnet18_freeze.png)
### ResNet18 (fine-tune)
Higher accuracy than freeze. Full model learns dataset-specific features. Slower training and needs smaller learning rate.

![ResNet18 (fine-tune)](resnet18_finetune.png)
### MobileNetV2 (freeze)
Lightweight and fastest. Good for efficiency and low compute. Slightly lower accuracy compared to ResNet due to smaller capacity.

![MobileNetV2 (freeze)](mobilenet.png)
### EfficientNet-B0 (fine-tune)
Best overall performance in most cases. Strong feature extraction improves accuracy. Slower than MobileNet but more efficient than larger models.

![EfficientNet-B0 (fine-tune)](efficientnet.png)

---

## 5. Example Output

![Result](result.png)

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
