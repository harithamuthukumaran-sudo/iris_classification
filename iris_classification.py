"""
Task 1: Iris Flower Classification
Train ML models to classify iris species (setosa, versicolor, virginica)
from sepal/petal measurements, and evaluate them on held-out test data.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                             ConfusionMatrixDisplay, confusion_matrix)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 42

# 1. Load data -----------------------------------------------------------
iris = load_iris(as_frame=True)
X, y = iris.data, iris.target
target_names = iris.target_names
df = iris.frame.copy()
df["species"] = df["target"].map(dict(enumerate(target_names)))
print("Dataset shape:", df.shape)
print(df.head(), "\n")
print("Missing values:", int(df.isna().sum().sum()))
print(df["species"].value_counts(), "\n")

# 2. Exploratory plot ----------------------------------------------------
pair = sns.pairplot(df.drop(columns="target"), hue="species", corner=True)
pair.savefig("pairplot.png", dpi=120)
plt.close("all")

# 3. Train / test split --------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
)

# 4. Models --------------------------------------------------------------
models = {
    "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=200)),
    "KNN (k=5)": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE),
}

results = []
for name, model in models.items():
    cv = cross_val_score(model, X_train, y_train, cv=5).mean()
    model.fit(X_train, y_train)
    acc = accuracy_score(y_test, model.predict(X_test))
    results.append({"Model": name, "CV accuracy (train)": round(cv, 4), "Test accuracy": round(acc, 4)})

results_df = pd.DataFrame(results)
print(results_df.to_string(index=False), "\n")

# 5. Detailed evaluation of best model ----------------------------------
best_name = results_df.sort_values(["Test accuracy", "CV accuracy (train)"], ascending=False).iloc[0]["Model"]
best = models[best_name]
y_pred = best.predict(X_test)
print(f"Best model: {best_name}\n")
print(classification_report(y_test, y_pred, target_names=target_names))

cm = confusion_matrix(y_test, y_pred)
ConfusionMatrixDisplay(cm, display_labels=target_names).plot(cmap="Blues")
plt.title(f"Confusion Matrix - {best_name}")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=120)
plt.close()

# 6. Feature importance (Random Forest) ---------------------------------
rf = models["Random Forest"]
imp = pd.Series(rf.feature_importances_, index=X.columns).sort_values()
imp.plot.barh(title="Random Forest Feature Importance")
plt.tight_layout()
plt.savefig("feature_importance.png", dpi=120)
plt.close()

results_df.to_csv("results.csv", index=False)
