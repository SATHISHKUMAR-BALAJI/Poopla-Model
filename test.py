import torch
import open_clip
import joblib
import numpy as np
from PIL import Image
import os

def predict_single_image(image_path):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Load Model
    model, _, preprocess = open_clip.create_model_and_transforms('ViT-B-32', pretrained='openai', device=device)
    
    try:
        classifier = joblib.load('stool_classifier.pkl')
        threshold = np.load('classifier_threshold.npy').item()
    except FileNotFoundError:
        print("Model files missing. Run app.py first.")
        return

    if not os.path.exists(image_path):
        print("Image not found.")
        return

    # Predict
    image = preprocess(Image.open(image_path)).unsqueeze(0).to(device)
    with torch.no_grad():
        features = model.encode_image(image).cpu().numpy().flatten().reshape(1, -1)

    probability = classifier.predict_proba(features)[0, 1]
    is_abnormal = probability >= threshold

    print("\n" + "="*30)
    print(f"Analyzing:   {os.path.basename(image_path)}")
    print(f"Probability: {probability:.4f}")
    print(f"Threshold:   {threshold:.4f}")
    print("-" * 30)
    
    if is_abnormal:
        print("🔴 RESULT: ABNORMAL")
    else:
        print("🟢 RESULT: NORMAL")
    print("="*30 + "\n")

if __name__ == "__main__":
    # Change this path to test different images
    path = r"C:\Users\SATHISHKUMAR B\Downloads\IMG-20251205-WA0002 (1).jpg"
    predict_single_image(path)