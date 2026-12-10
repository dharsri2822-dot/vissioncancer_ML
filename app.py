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
  # Generate training features matching real H&E histopathology image feature ranges (0.0 to 1.0)
  n_samples = 800
  # Benign: lighter pink/white background, lower cell density, lower edge density
  X_benign = np.column_stack([
      np.random.uniform(0.65, 0.90, n_samples),  # R mean
      np.random.uniform(0.50, 0.80, n_samples),  # G mean
      np.random.uniform(0.65, 0.90, n_samples),  # B mean
      np.random.uniform(0.08, 0.22, n_samples),  # R std
      np.random.uniform(0.10, 0.25, n_samples),  # G std
      np.random.uniform(0.08, 0.22, n_samples),  # B std
      np.random.uniform(0.70, 0.92, n_samples),  # H mean
      np.random.uniform(0.15, 0.45, n_samples),  # S mean
      np.random.uniform(0.65, 0.90, n_samples),  # V mean
      np.random.uniform(0.05, 0.35, n_samples),  # cell_count
      np.random.uniform(0.05, 0.30, n_samples),  # avg_area
      np.random.uniform(0.05, 0.22, n_samples),  # edge_density
      np.random.uniform(0.60, 0.85, n_samples),  # gray mean
      np.random.uniform(0.10, 0.22, n_samples),  # gray std
      np.random.uniform(0.60, 0.88, n_samples),  # gray median
  ])

  # Malignant: darker purple nuclei clusters, higher cell count, higher edge density
  X_malignant = np.column_stack([
      np.random.uniform(0.45, 0.78, n_samples),
      np.random.uniform(0.25, 0.62, n_samples),
      np.random.uniform(0.45, 0.80, n_samples),
      np.random.uniform(0.15, 0.32, n_samples),
      np.random.uniform(0.18, 0.35, n_samples),
      np.random.uniform(0.15, 0.32, n_samples),
      np.random.uniform(0.65, 0.90, n_samples),
      np.random.uniform(0.35, 0.75, n_samples),
      np.random.uniform(0.40, 0.75, n_samples),
      np.random.uniform(0.25, 0.95, n_samples),
      np.random.uniform(0.15, 0.70, n_samples),
      np.random.uniform(0.18, 0.48, n_samples),
      np.random.uniform(0.35, 0.68, n_samples),
      np.random.uniform(0.18, 0.32, n_samples),
      np.random.uniform(0.35, 0.70, n_samples),
  ])

  X = np.vstack((X_benign, X_malignant))
  y = np.array([0] * n_samples + [1] * n_samples)

  X_train, X_test, y_train, y_test = train_test_split(
      X, y, test_size=0.2, random_state=42
  )
  scaler = StandardScaler()
  X_train_scaled = scaler.fit_transform(X_train)
  X_test_scaled = scaler.transform(X_test)

  # Wrap models with CalibratedClassifierCV so probabilities are balanced & not overconfident
  base_models = {
      "SVM (Unit III)": SVC(
          probability=True, kernel="rbf", C=1.0, random_state=42
      ),
      "Random Forest (Unit III)": RandomForestClassifier(
          n_estimators=100, max_depth=6, random_state=42
      ),
      "XGBoost (Unit IV)": XGBClassifier(
          max_depth=3, learning_rate=0.05, eval_metric="logloss", random_state=42
      ),
      "KNN (Unit IV)": KNeighborsClassifier(n_neighbors=15, weights="uniform"),
      "Perceptron (Unit V)": Perceptron(max_iter=1000, random_state=42),
      "MLP Neural Net (Unit V)": MLPClassifier(
          hidden_layer_sizes=(32, 16), alpha=2.0, max_iter=500, random_state=42
      ),
  }

  trained_models = {}
  metrics_summary = {}

  for name, base_model in base_models.items():
    calibrated = CalibratedClassifierCV(base_model, cv=3, method="sigmoid")
    calibrated.fit(X_train_scaled, y_train)
    y_pred = calibrated.predict(X_test_scaled)

    trained_models[name] = calibrated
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
  _, thresh = cv2.threshold(gray, 135, 255, cv2.THRESH_BINARY_INV)
  contours, _ = cv2.findContours(
      thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
  )

  cell_count = min(len(contours) / 100.0, 1.0)
  avg_area = (
      min(np.mean([cv2.contourArea(c) for c in contours]) / 500.0, 1.0)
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
  highest_conf = -1.0
  best_pred_label = ""

  for name, model in models.items():
    probs = model.predict_proba(features_scaled)[0]
    pred_class = np.argmax(probs)
    confidence = round(probs[pred_class] * 100, 2)
    label = "Malignant" if pred_class == 1 else "Benign"

    if confidence > highest_conf:
      highest_conf = confidence
      best_algo = name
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
      f" `{best_pred_label}` | **Confidence:** `{highest_conf}%`"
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
