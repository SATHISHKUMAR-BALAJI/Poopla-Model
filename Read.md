# Infant Stool Analysis AI

This project uses OpenAI's CLIP model (via OpenCLIP) to extract features from medical images and a Support Vector Machine (SVM) to classify them as **Normal** or **Abnormal**. 

It is designed with a high-sensitivity threshold to minimize false negatives (missing an abnormal case).

## 📂 Folder Structure
```text
project/
│
├── dataset/                     # (Optional: Source images)
├── stool_classifier.pkl         # Saved SVM Model
├── classifier_threshold.npy     # Saved Safety Threshold
├── app.py                       # Training Script
├── inference.py                 # Testing Script
└── requirements.txt             # Dependencies

pip install -r requirements.txt

python app.py

python test.py     ## alter the test image address before running this command