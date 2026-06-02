# Cell 1: Imports
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn import metrics
from sklearn.model_selection import StratifiedKFold, cross_val_score
from pathlib import Path

# Cell 2: Load data
base = Path(__file__).resolve().parent
train_path = base / "dataset12.csv"
test_path = base / "testdata12.csv"

# Fallback: if datasets not present here, try original lab9 location
if not train_path.exists() or not test_path.exists():
    alt = Path(__file__).resolve().parents[1] / "ml" / "lab9"
    train_path = alt / "dataset12.csv"
    test_path = alt / "testdata12.csv"

training_data = pd.read_csv(train_path)
testing_data = pd.read_csv(test_path)

# Print a small preview
print("Training head:\n", training_data.head().to_string(), "\n")

# Cell 3: Separate features and target
y_trn = training_data.pop('Class')
X_trn = training_data

y_tst = testing_data.pop('Class')
X_tst = testing_data

# Cell 4: Scaling
z_scaler = StandardScaler()
X_trn_scaled = z_scaler.fit_transform(X_trn)
X_tst_scaled = z_scaler.transform(X_tst)

# Cell 5: Train and evaluate SVM
support_vm = SVC(kernel='linear', max_iter=7000, random_state=42)
support_vm.fit(X_trn_scaled, y_trn)

svm_predictions = support_vm.predict(X_tst_scaled)

acc_svm = metrics.accuracy_score(y_tst, svm_predictions)
print(f"[*] SVM Model Accuracy: {acc_svm:.4f}\n")
print("========== SVM Classification Metrics ==========")
print(metrics.classification_report(y_tst, svm_predictions))

# Save confusion matrix plot
plt.figure(figsize=(5, 3))
sns.heatmap(metrics.confusion_matrix(y_tst, svm_predictions), annot=True, fmt='d', cmap='Reds', cbar=False)
plt.title('SVM Matrix')
plt.tight_layout()
plt.savefig(base / 'svm_confusion.png', dpi=150)
plt.close()
print(f"SVM confusion matrix saved to {base / 'svm_confusion.png'}")

# Cell 6: Train and evaluate Neural Network (sklearn MLP)
multi_layer_perceptron = MLPClassifier(
    hidden_layer_sizes=[12, 12],
    activation='relu',
    max_iter=1500,
    random_state=100
)

multi_layer_perceptron.fit(X_trn_scaled, y_trn)
mlp_predictions = multi_layer_perceptron.predict(X_tst_scaled)

acc_mlp = metrics.accuracy_score(y_tst, mlp_predictions)
print(f"[*] Neural Network Accuracy: {acc_mlp:.4f}\n")
print("========== NN Classification Metrics ==========")
print(metrics.classification_report(y_tst, mlp_predictions))

# Save NN confusion matrix plot
plt.figure(figsize=(5, 3))
sns.heatmap(metrics.confusion_matrix(y_tst, mlp_predictions), annot=True, fmt='d', cmap='Greens', cbar=False)
plt.title('NN Matrix')
plt.tight_layout()
plt.savefig(base / 'nn_confusion.png', dpi=150)
plt.close()
print(f"NN confusion matrix saved to {base / 'nn_confusion.png'}")

# Cell 7: Cross-validation comparison
X_scaled_all = np.vstack((X_trn_scaled, X_tst_scaled))
y_all = pd.concat([y_trn, y_tst])

svm_res = cross_val_score(SVC(kernel='linear'), X_scaled_all, y_all, cv=5)
mlp_res = cross_val_score(MLPClassifier(hidden_layer_sizes=[12, 12], max_iter=1500), X_scaled_all, y_all, cv=5)

# Plot comparison bar chart
plt.figure(figsize=(6, 5))
sns.set_theme(style="whitegrid")
plt.bar(['SVM', 'Neural Net'], [svm_res.mean(), mlp_res.mean()], yerr=[svm_res.std(), mlp_res.std()], color=['#7eb0d5', '#fd7f6f'], capsize=8, width=0.5)
plt.title('CV Accuracy (5 Fold)')
plt.ylim(0, 1.1)
for i, v in enumerate([svm_res.mean(), mlp_res.mean()]):
    plt.text(i, v + mlp_res.std() + 0.05, f"{v:.4f}", ha='center')
plt.tight_layout()
plt.savefig(base / 'cv_comparison.png', dpi=150)
plt.close()
print(f"Cross-validation comparison saved to {base / 'cv_comparison.png'}")

# Summarize
print("\nSummary:")
print(f"SVM accuracy: {acc_svm:.4f}")
print(f"NN accuracy:  {acc_mlp:.4f}")
print(f"SVM CV mean: {svm_res.mean():.4f} (std {svm_res.std():.4f})")
print(f"NN CV mean:  {mlp_res.mean():.4f} (std {mlp_res.std():.4f})")
