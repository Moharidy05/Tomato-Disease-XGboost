import os
import cv2
import numpy as np
import xgboost as xgb
from sklearn import model_selection, preprocessing, metrics

data_dir = r"g:\projects\depi\task tomatoes"
diseases = [
    "bacterial_spot", "early_blight", "healthy", "late_blight",
    "leaf_mold", "mosaic_virus", "septoria_leaf_spot",
    "target_spot", "twospotted_spider_mite", "yellow_leaf_curl_virus"
]

features = []
labels = []

channels = [0, 1, 2]
bins = [8, 8, 8]
ranges = [0, 256, 0, 256, 0, 256]

for disease in diseases:
    disease_dir = os.path.join(data_dir, disease)
    if not os.path.exists(disease_dir):
        continue
    for img_name in os.listdir(disease_dir):
        img_path = os.path.join(disease_dir, img_name)
        img = cv2.imread(img_path)
        if img is not None:
            rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            hist = cv2.calcHist([rgb_img], channels, None, bins, ranges)
            cv2.normalize(hist, hist)
            flat_feat = hist.flatten()
            features.append(flat_feat)
            labels.append(disease)

x_data = np.array(features)
y_data = np.array(labels)

encoder = preprocessing.LabelEncoder()
enc_labels = encoder.fit_transform(y_data)

x_train, x_test, y_train, y_test = model_selection.train_test_split(
    x_data, enc_labels, test_size=0.2, random_state=42
)

xgb_model = xgb.XGBClassifier(objective='multi:softprob', tree_method='hist')
xgb_model.fit(x_train, y_train)

test_preds = xgb_model.predict(x_test)
acc = metrics.accuracy_score(y_test, test_preds)
report = metrics.classification_report(y_test, test_preds, target_names=encoder.classes_)

print("accuracy:", acc)
print("report:\n", report)

def predict_leaf(img_path, model, enc):
    img = cv2.imread(img_path)
    if img is None:
        return "error loading image"
    
    rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    hist = cv2.calcHist([rgb_img], channels, None, bins, ranges)
    cv2.normalize(hist, hist)
    flat_feat = hist.flatten().reshape(1, -1)
    
    pred_idx = model.predict(flat_feat)
    pred_disease = enc.inverse_transform(pred_idx)[0]
    
    if pred_disease == "healthy":
        return "healthy leaf"
    else:
        return f"disease detected: {pred_disease}"

sample_img = r"g:\projects\depi\task tomatoes\healthy\img_h_373.jpg"
print("prediction:", predict_leaf(sample_img, xgb_model, encoder))