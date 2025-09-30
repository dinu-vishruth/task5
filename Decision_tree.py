
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.tree import DecisionTreeClassifier, plot_tree, export_graphviz
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, roc_auc_score, roc_curve
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os

# 1) Load dataset (change path to your CSV)
df = pd.read_csv('heart.csv')  # example filename
df.head()

# 2) Quick EDA
print(df.shape)
print(df.info())
print(df.isnull().sum())
print(df['target'].value_counts())  # assuming 'target' is label

# 3) Simple preprocessing: (example)
# - Fill missing, encode categorical if present
# For demonstration assume numeric features only:
X = df.drop(columns=['target'])
y = df['target']

# 4) Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 5) Baseline Decision Tree
dt = DecisionTreeClassifier(random_state=42)
dt.fit(X_train, y_train)
yhat_dt = dt.predict(X_test)
print('Decision Tree test accuracy:', accuracy_score(y_test, yhat_dt))
print(classification_report(y_test, yhat_dt))

# 6) Visualize the tree (simple matplotlib)
plt.figure(figsize=(14,8))
plot_tree(dt, feature_names=X.columns, class_names=['no','yes'], filled=True, max_depth=3)
plt.title("Decision Tree (truncated to depth=3)")
plt.show()

# Optional: Export to PNG using graphviz
export_graphviz(dt, out_file="tree.dot", feature_names=X.columns, class_names=['no','yes'], filled=True)
# convert dot->png externally: dot -Tpng tree.dot -o tree.png

# 7) Overfitting analysis: vary max_depth
depths = list(range(1, 21))
train_scores = []
test_scores = []
for d in depths:
    dt_tmp = DecisionTreeClassifier(max_depth=d, random_state=42)
    dt_tmp.fit(X_train, y_train)
    train_scores.append(dt_tmp.score(X_train, y_train))
    test_scores.append(dt_tmp.score(X_test, y_test))

plt.plot(depths, train_scores, label='train')
plt.plot(depths, test_scores, label='test')
plt.xlabel('max_depth'); plt.ylabel('accuracy'); plt.legend(); plt.title('Overfitting analysis — depth')
plt.show()

# 8) Cross-validation of best shallow tree
best_depth = depths[np.argmax(test_scores)]
print("best depth by test set:", best_depth)

dt_cv = DecisionTreeClassifier(max_depth=best_depth, random_state=42)
cv_scores = cross_val_score(dt_cv, X, y, cv=5)
print('CV accuracy (tree):', cv_scores.mean(), cv_scores.std())

# 9) Random Forest baseline
rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)
yhat_rf = rf.predict(X_test)
print('Random Forest test accuracy:', accuracy_score(y_test, yhat_rf))
print(classification_report(y_test, yhat_rf))

# 10) Cross-validate RF
cv_rf = cross_val_score(rf, X, y, cv=5, n_jobs=-1)
print('CV accuracy (rf):', cv_rf.mean(), cv_rf.std())

# 11) Feature importances
fi = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)
print(fi.head(10))
fi.plot(kind='bar', figsize=(10,5)); plt.title('Feature importances (RF)'); plt.show()

# 12) Hyperparameter tuning example for RF
param_grid = {
    'n_estimators': [100, 200],
    'max_depth': [None, 6, 10],
    'min_samples_leaf': [1, 3, 5],
    'max_features': ['sqrt','log2']
}
gs = GridSearchCV(RandomForestClassifier(random_state=42, n_jobs=-1),
                  param_grid, cv=4, scoring='accuracy', n_jobs=-1, verbose=1)
gs.fit(X_train, y_train)
print("Best params:", gs.best_params_)
best_rf = gs.best_estimator_

# Evaluate best model
yhat_best = best_rf.predict(X_test)
print('Best RF test acc:', accuracy_score(y_test, yhat_best))
print(classification_report(y_test, yhat_best))

# 13) Save model
joblib.dump(best_rf, 'best_random_forest.joblib')
