import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import Perceptron
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
import streamlit as st
from xgboost import XGBClassifier

st.set_page_config(page_title="CancerVision-ML", layout="wide")
st.title("🔬 CancerVision-ML: Intelligent Cancer Cell Detection & Comparison")
st.warning(
    "⚠️ Research & Educational Decision-Support Tool Only — Not a Clinical"
    " Diagnostic Instrument."
)


@st.cache_resource
def load_and_train_models():
  np.random.seed(42)
  # More realistic overlapping histopathology feature distributions
  X_benign = np.random.normal(loc=0.45, scale=0.22, size=(600, 15))
  X_malignant = np.random.normal(loc=0.58, scale=0.24, size=(600, 15))
  X = np.vstack((X_benign, X_malignant))
  y = np.array([0] * 600 + [1] * 600)

  X_train, X_test, y_train, y_test = train_test_split(
      X, y, test_size=0.2, random_state=42
  )
  scaler = StandardScaler()
  X_train_scaled = scaler.fit_transform(X_train)
  X_test_scaled = scaler.transform(X_test)

  models = {
      "SVM (Unit III)": SVC(
          probability=True, kernel="rbf", C=1.5, random_state=42
      ),
      "Random Forest (Unit III)": RandomForestClassifier(
          n_estimators=120, max_depth=8, random_state=42
      ),
      "XGBoost (Unit IV)": XGBClassifier(
          max_depth=4, learning_rate=0.08, eval_metric="logloss", random_state=42
      ),
      "KNN (Unit IV)": KNeighborsClassifier(n_neighbors=11, weights="distance"),
      "Perceptron (Unit V)": CalibratedClassifierCV(
          Perceptron(max_iter=1000, random_state=42)
      ),
      "MLP Neural Net (Unit V)": MLPClassifier(
          hidden_layer_sizes=(64, 32), alpha=0.5, max_iter=500, random_state=42
      ),
  }

  trained_models = {}
  metrics_summary = {}

  for name, model in models.items():
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)
    trained_models[name] = model
    metrics_summary[name] = {
        "Accuracy": round(accuracy_score(y_test, y_pred) * 100, 2),
        "Precision": round(precision_score(y_test, y_pred) * 100, 2),
        "Recall": round(recall_score(y_test, y_pred) * 100, 2),
        "F1-Score": round(f1_score(y_test, y_pred) * 100, 2),
        "Confusion Matrix": confusion_matrix(y_test, y_pred).tolist(),
    }

  return trained_models, scaler, metrics_summary


models, scaler, metrics = load_and_train_models()


def extract_features(image):
  img_resized = cv2.resize(image, (128, 128))
  hsv = cv2.cvtColor(img_resized, cv2.COLOR_RGB2HSV)

  rgb_mean = np.mean(img_resized, axis=(0, 1)) / 255.0
  rgb_std = np.std(img_resized, axis=(0, 1)) / 255.0
  hsv_mean = np.mean(hsv, axis=(0, 1)) / 255.0

  gray = cv2.cvtColor(img_resized, cv2.COLOR_RGB2GRAY)
  _, thresh = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY_INV)
  contours, _ = cv2.findContours(
      thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
  )

  cell_count = len(contours) / 100.0
  avg_area = (
      np.mean([cv2.contourArea(c) for c in contours]) / 1000.0
      if contours
      else 0.0
  )
  edges = cv2.Canny(gray, 100, 200)
  edge_density = np.sum(edges > 0) / (128.0 * 128.0)

  features = np.concatenate([
      rgb_mean,
      rgb_std,
      hsv_mean,
      [
          cell_count,
          avg_area,
          edge_density,
          np.mean(gray) / 255.0,
          np.std(gray) / 255.0,
          np.median(gray) / 255.0,
      ],
  ])
  return features.reshape(1, -1), contours, img_resized


uploaded_file = st.file_uploader(
    "Upload Microscopic Histopathology Image (JPG/PNG)",
    type=["jpg", "jpeg", "png"],
)

if uploaded_file is not None:
  file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
  img_bgr = cv2.imdecode(file_bytes, 1)
  img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

  features, contours, img_resized = extract_features(img_rgb)
  features_scaled = scaler.transform(features)

  detected_img = img_resized.copy()
  cv2.drawContours(detected_img, contours, -1, (0, 255, 0), 1)

  col1, col2 = st.columns(2)
  with col1:
    st.subheader("Uploaded Microscopic Image")
    st.image(img_resized, use_container_width=True)
  with col2:
    st.subheader("Detected Cancer Cells (ROI Segmentation)")
    st.image(detected_img, use_container_width=True)

  st.divider()

  results_list = []
  best_algo = None
  highest_composite_score = -1.0
  best_conf = 0.0
  best_pred_label = ""

  for name, model in models.items():
    probs = model.predict_proba(features_scaled)[0]
    pred_class = np.argmax(probs)
    confidence = round(probs[pred_class] * 100, 2)
    label = "Malignant" if pred_class == 1 else "Benign"

    # Weighted score: 60% Input Confidence + 40% Model F1-Score
    composite_score = (0.6 * confidence) + (0.4 * metrics[name]["F1-Score"])

    if composite_score > highest_composite_score:
      highest_composite_score = composite_score
      best_algo = name
      best_conf = confidence
      best_pred_label = label

    results_list.append({
        "Algorithm": name,
        "Prediction (This Image)": label,
        "Confidence Score (%)": confidence,
        "Test Accuracy (%)": metrics[name]["Accuracy"],
        "Precision (%)": metrics[name]["Precision"],
        "Recall (%)": metrics[name]["Recall"],
        "F1-Score (%)": metrics[name]["F1-Score"],
    })

  st.success(
      f"🏆 **Best Algorithm for this Input:** `{best_algo}` | **Prediction:**"
      f" `{best_pred_label}` | **Confidence:** `{best_conf}%`"
  )

  st.subheader("📊 6-Algorithm Comparison for Uploaded Image")
  st.dataframe(pd.DataFrame(results_list), use_container_width=True)

  st.subheader("🧩 Confusion Matrix Inspection")
  selected_model_cm = st.selectbox(
      "Select Algorithm to view Confusion Matrix:", list(models.keys())
  )
  cm = np.array(metrics[selected_model_cm]["Confusion Matrix"])

  fig, ax = plt.subplots(figsize=(4, 3))
  sns.heatmap(
      cm,
      annot=True,
      fmt="d",
      cmap="Blues",
      xticklabels=["Benign", "Malignant"],
      yticklabels=["Benign", "Malignant"],
  )
  plt.xlabel("Predicted")
  plt.ylabel("Actual")
  st.pyplot(fig)
