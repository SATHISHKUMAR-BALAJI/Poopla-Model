import os
import torch
import open_clip
import numpy as np
import joblib
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import recall_score, accuracy_score, roc_auc_score, confusion_matrix, precision_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

def load_data(root_dir, model, preprocess, device):
    features = []
    labels = []
    
    # 0 = Normal, 1 = Abnormal
    folder_map = {
        'Normal Poopla Image Dataset': 0,
        'Abnormal Poopla Images': 1
    }
    
    print(f"Scanning {root_dir}...")
    
    for folder_name, label in folder_map.items():
        class_dir = os.path.join(root_dir, folder_name)
        if not os.path.exists(class_dir):
            print(f"Warning: Folder '{folder_name}' not found")
            continue
            
        print(f"Processing {folder_name}...")
        valid_ext = ('.jpg', '.jpeg', '.png', '.bmp', '.webp')
        
        for img_name in os.listdir(class_dir):
            if img_name.lower().endswith(valid_ext):
                img_path = os.path.join(class_dir, img_name)
                try:
                    image = preprocess(Image.open(img_path)).unsqueeze(0).to(device)
                    with torch.no_grad():
                        emb = model.encode_image(image)
                        features.append(emb.cpu().numpy().flatten())
                        labels.append(label)
                except Exception:
                    continue
                    
    return np.array(features), np.array(labels)

def get_balanced_threshold(y_true, y_probs):
    """
    Finds the best threshold using Youden's J statistic.
    J = Sensitivity + Specificity - 1
    This maximizes correct classification for BOTH classes.
    """
    thresholds = np.sort(np.unique(y_probs))
    best_thresh = 0.5
    best_j = -1
    
    for thresh in thresholds:
        y_pred = (y_probs >= thresh).astype(int)
        
        # Calculate Sensitivity (Recall) and Specificity
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        
        j_score = sensitivity + specificity - 1
        
        if j_score > best_j:
            best_j = j_score
            best_thresh = thresh
            
    return best_thresh

def main():
    # SET YOUR PATH HERE
    dataset_root = r"D:\AI IMPACT"
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    # Load OpenCLIP
    model, _, preprocess = open_clip.create_model_and_transforms('ViT-B-32', pretrained='openai', device=device)
    
    X, y = load_data(dataset_root, model, preprocess, device)
    
    if len(X) == 0:
        print("No images found.")
        return

    # Split data
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Define models
    classifiers = {
        'SVM': make_pipeline(
            StandardScaler(), 
            SVC(probability=True, class_weight='balanced', kernel='rbf')
        )
    }
    
    print("\nTraining SVM...")
    clf = classifiers['SVM']
    clf.fit(X_train, y_train)
    
    # Get probabilities for validation set
    probs = clf.predict_proba(X_val)[:, 1]
    
    # Calculate NEW Balanced Threshold
    balanced_threshold = get_balanced_threshold(y_val, probs)
    
    # Generate predictions using the new threshold
    final_preds = (probs >= balanced_threshold).astype(int)
    
    # Metrics
    acc = accuracy_score(y_val, final_preds)
    rec = recall_score(y_val, final_preds)
    prec = precision_score(y_val, final_preds)
    conf_matrix = confusion_matrix(y_val, final_preds)
    
    print("\n" + "="*40)
    print(f"RESULTS WITH BALANCED THRESHOLD: {balanced_threshold:.4f}")
    print("="*40)
    print(f"Accuracy:  {acc:.2%}")
    print(f"Precision: {prec:.2%}")
    print(f"Recall:    {rec:.2%}")
    print("-" * 20)
    print("Confusion Matrix:")
    print(f"True Normal:    {conf_matrix[0][0]} (Should be high)")
    print(f"False Abnormal: {conf_matrix[0][1]} (Should be low)")
    print(f"False Normal:   {conf_matrix[1][0]}")
    print(f"True Abnormal:  {conf_matrix[1][1]}")
    print("="*40)
    
    # Save
    joblib.dump(clf, 'stool_classifier.pkl')
    np.save('classifier_threshold.npy', balanced_threshold)
    print("Model and balanced threshold saved.")

if __name__ == "__main__":
    main()