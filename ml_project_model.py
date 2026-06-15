import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc

# ==========================================
# STEP 1: GENERATE & SPLIT THE DATASET
# ==========================================
# Creating a realistic synthetic binary classification dataset
X, y = make_classification(
    n_samples=1200, 
    n_features=10, 
    n_informative=7, 
    n_redundant=3, 
    random_state=42
)

# Allocating 80% for model training and 20% for testing evaluation
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# ==========================================
# STEP 2: MODEL TRAINING
# ==========================================
# Initialize the models
dt_model = DecisionTreeClassifier(max_depth=5, random_state=42)
rf_model = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)

# Fit models on training variables
dt_model.fit(X_train, y_train)
rf_model.fit(X_train, y_train)

# Generate baseline classification predictions
dt_preds = dt_model.predict(X_test)
rf_preds = rf_model.predict(X_test)

# Extract continuous probability scores required for the ROC curve
dt_probs = dt_model.predict_proba(X_test)[:, 1]
rf_probs = rf_model.predict_proba(X_test)[:, 1]

# Calculate definitive baseline performance metrics
dt_acc = accuracy_score(y_test, dt_preds)
rf_acc = accuracy_score(y_test, rf_preds)

print(f"--- Production Baseline Model Performance ---")
print(f"Single Decision Tree Classifier Accuracy: {dt_acc:.4f}")
print(f"Ensemble Random Forest Classifier Accuracy: {rf_acc:.4f}\n")

# ==========================================
# STEP 3: PERFORMANCE VISUALIZATION PLOTS
# ==========================================
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Plot Component A: Confusion Matrix for the Top Performer (Random Forest)
cm = confusion_matrix(y_test, rf_preds)
cm_display = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Class 0", "Class 1"])
cm_display.plot(ax=axes[0], cmap="Blues", values_format="d")
axes[0].set_title("Random Forest Confusion Matrix", fontsize=12, fontweight="bold")

# Plot Component B: Multi-Model ROC Curves Comparison
for probs, label in zip([dt_probs, rf_probs], ["Decision Tree", "Random Forest"]):
    fpr, tpr, _ = roc_curve(y_test, probs)
    roc_auc = auc(fpr, tpr)
    axes[1].plot(fpr, tpr, lw=2, label=f"{label} (AUC = {roc_auc:.3f})")

axes[1].plot([0, 1], [0, 1], color="darkgray", lw=1.5, linestyle="--")
axes[1].set_xlim([0.0, 1.0])
axes[1].set_ylim([0.0, 1.05])
axes[1].set_xlabel("False Positive Rate (FPR)", fontsize=10)
axes[1].set_ylabel("True Positive Rate (TPR)", fontsize=10)
axes[1].set_title("Receiver Operating Characteristic (ROC) Curve", fontsize=12, fontweight="bold")
axes[1].legend(loc="lower right")
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()
