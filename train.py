import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler, label_binarize
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, StackingClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix, roc_curve, auc
import lime
import lime.lime_tabular
from itertools import cycle
import time
import warnings

# Filter warnings to keep output clean
warnings.filterwarnings('ignore')

# Set style for plots
plt.style.use('ggplot')

# ==========================================
# 1. Load and Preprocess Data
# ==========================================
filename = 'ObesityDataSet_raw_and_data_sinthetic.csv'
try:
    df = pd.read_csv(filename)
    print("Dataset loaded successfully.")
except FileNotFoundError:
    print(f"Error: {filename} not found.")
    exit()

# Identify feature types
categorical_cols = ['Gender', 'family_history_with_overweight', 'FAVC', 'CAEC', 'SMOKE', 'SCC', 'CALC', 'MTRANS']
numerical_cols = ['Age', 'Height', 'Weight', 'FCVC', 'NCP', 'CH2O', 'FAF', 'TUE']
target_col = 'NObeyesdad'

# LIME requires categorical features to be label encoded (integers), not one-hot encoded.
categorical_names = {}
encoders = {}

for feature in categorical_cols:
    le = LabelEncoder()
    df[feature] = le.fit_transform(df[feature])
    encoders[feature] = le
    categorical_names[df.columns.get_loc(feature)] = le.classes_

# Encode Target
target_le = LabelEncoder()
df[target_col] = target_le.fit_transform(df[target_col])
target_names = target_le.classes_

# Separate X and y
X = df.drop(target_col, axis=1)
y = df[target_col]

# Split Data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Scale Numerical Features
scaler = StandardScaler()
X_train[numerical_cols] = scaler.fit_transform(X_train[numerical_cols])
X_test[numerical_cols] = scaler.transform(X_test[numerical_cols])

# ==========================================
# 2. Build Stacking Ensemble Model
# ==========================================
print("\nBuilding Stacking Classifier...")

base_learners = [
    ('rf', RandomForestClassifier(n_estimators=100, random_state=42)),
    ('gb', GradientBoostingClassifier(n_estimators=100, random_state=42)),
    ('svm', SVC(probability=True, kernel='linear', random_state=42))
]

meta_learner = LogisticRegression()

stacking_model = StackingClassifier(
    estimators=base_learners,
    final_estimator=meta_learner,
    cv=5,
    n_jobs=-1
)

print("Training Stacking Model (this may take a moment)...")
start_train = time.time()
stacking_model.fit(X_train, y_train)
end_train = time.time()
print(f"Training completed in {end_train - start_train:.2f} seconds.")

# ==========================================
# 3. Evaluation & Metrics
# ==========================================
y_pred = stacking_model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print(f"\nStacking Model Accuracy: {accuracy * 100:.2f}%")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=target_names))

# ==========================================
# 4. Graphs Generation
# ==========================================
print("\nGenerating Graphs...")

# --- Graph A: Confusion Matrix ---
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=target_names, yticklabels=target_names)
plt.title('Confusion Matrix - Stacking Model')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.savefig('confusion_matrix.png')
print("Saved 'confusion_matrix.png'")
plt.close()

# --- Graph B: Feature Importance (from Random Forest Base Learner) ---
# Stacking models don't have direct feature importance, so we verify the Random Forest base learner
rf_model = stacking_model.estimators_[0] 
importances = rf_model.feature_importances_
indices = np.argsort(importances)[::-1]
feature_names = X.columns

plt.figure(figsize=(12, 6))
plt.title("Feature Importance (Random Forest Base Learner)")
plt.bar(range(X.shape[1]), importances[indices], align="center")
plt.xticks(range(X.shape[1]), [feature_names[i] for i in indices], rotation=45, ha='right')
plt.xlim([-1, X.shape[1]])
plt.tight_layout()
plt.savefig('feature_importance.png')
print("Saved 'feature_importance.png'")
plt.close()

# --- Graph C: ROC Curve (Multiclass) ---
y_test_bin = label_binarize(y_test, classes=range(len(target_names)))
y_score = stacking_model.predict_proba(X_test)
n_classes = y_test_bin.shape[1]

fpr = dict()
tpr = dict()
roc_auc = dict()

for i in range(n_classes):
    fpr[i], tpr[i], _ = roc_curve(y_test_bin[:, i], y_score[:, i])
    roc_auc[i] = auc(fpr[i], tpr[i])

plt.figure(figsize=(10, 8))
colors = cycle(['blue', 'red', 'green', 'orange', 'purple', 'brown', 'pink'])
for i, color in zip(range(n_classes), colors):
    plt.plot(fpr[i], tpr[i], color=color, lw=2,
             label='ROC curve of class {0} (area = {1:0.2f})'
             ''.format(target_names[i], roc_auc[i]))

plt.plot([0, 1], [0, 1], 'k--', lw=2)
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Multiclass ROC Curve')
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig('roc_curve.png')
print("Saved 'roc_curve.png'")
plt.close()

# ==========================================
# 5. LIME Explanation
# ==========================================
print("\nGenerating LIME Explanation...")
start_lime = time.time()

categorical_features_indices = [X.columns.get_loc(c) for c in categorical_cols]

explainer = lime.lime_tabular.LimeTabularExplainer(
    training_data=np.array(X_train),
    feature_names=X.columns.tolist(),
    class_names=target_names,
    categorical_features=categorical_features_indices,
    categorical_names=categorical_names,
    mode='classification'
)

# Pick a random instance
idx = np.random.randint(0, X_test.shape[0])
instance = X_test.iloc[idx]

exp = explainer.explain_instance(
    data_row=instance, 
    predict_fn=stacking_model.predict_proba, 
    num_features=10, 
    top_labels=1
)

end_lime = time.time()
print(f"LIME Explanation generated in {end_lime - start_lime:.2f} seconds.")

# Save LIME as HTML
exp.save_to_file('lime_explanation.html')

# Save LIME as Image
plt.figure(figsize=(10, 6))
# FIX: Explicitly tell pyplot to use the top predicted label
# This prevents KeyError if the predicted class is not class '1'
exp.as_pyplot_figure(label=exp.top_labels[0])
plt.tight_layout()
plt.savefig('lime_explanation.png')
print("Saved 'lime_explanation.html' and 'lime_explanation.png'")
plt.close()

# ==========================================
# 6. Save Artifacts
# ==========================================
print("Saving model and artifacts...")
joblib.dump(stacking_model, 'stacking_obesity_model.pkl')
joblib.dump(scaler, 'scaler.pkl')
joblib.dump(target_le, 'target_encoder.pkl')
joblib.dump(encoders, 'feature_encoders.pkl')

print("All files saved successfully.")
