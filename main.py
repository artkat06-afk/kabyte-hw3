import warnings
warnings.filterwarnings('ignore')
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import randint, uniform
import joblib
import os

os.makedirs('output', exist_ok=True)

from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif, SelectFromModel
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix
from sklearn.pipeline import Pipeline


print("ШАГ 1: Создание датасета")
try:
    df = pd.read_csv('binary_classification_dataset.csv')
    print("Загружен существующий датасет")
except FileNotFoundError:
    print("Генерация синтетического датасета...")
    X, y = make_classification(
        n_samples=1000, n_features=20, n_informative=10, n_redundant=5,
        n_clusters_per_class=1, weights=[0.5, 0.5], flip_y=0.01, random_state=42
    )
    df = pd.DataFrame(X, columns=[f'feature_{i}' for i in range(20)])
    df['target'] = y
    df.to_csv('binary_classification_dataset.csv', index=False)
    print("Датасет сохранен")

X = df.drop('target', axis=1)
y = df['target']
print(f"Размер: {X.shape[0]} строк, {X.shape[1]} признаков")
print(f"Классы: {np.bincount(y)} (0/1)")

# TRAIN/TEST SPLIT (80/20, стратифицировано)
print("ШАГ 2: Разделение train/test...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"Train: {X_train.shape} ({np.bincount(y_train)})")
print(f"Test:  {X_test.shape} ({np.bincount(y_test)})")

print("ШАГ 3: Создание базового pipeline...")
pipe_base = Pipeline([
    ('scaler', StandardScaler()),
    ('kbest', SelectKBest(score_func=f_classif, k=10)),  # Univariate топ-10
    ('tree_selector', SelectFromModel( # Tree-based отбор
        RandomForestClassifier(n_estimators=50, random_state=42)
    )),
    ('rf', RandomForestClassifier(random_state=42))
])
print("Pipeline steps:", [step[0] for step in pipe_base.steps])

# HYPERPARAMETER OPTIMIZATION (RandomForest)
print("ШАГ 4: Гиперпараметрическая оптимизация...")
param_dist_rf = {
    'kbest__k': [8, 10, 12, 15],
    'rf__n_estimators': randint(50, 250),
    'rf__max_depth': [None, 10, 20, 30],
    'rf__min_samples_split': randint(2, 20),
    'rf__min_samples_leaf': randint(1, 10),
    'rf__class_weight': ['balanced', None]
}

search_rf = RandomizedSearchCV(
    pipe_base, param_dist_rf, n_iter=50, cv=5,
    scoring='roc_auc',  # Лучше accuracy
    random_state=42, n_jobs=-1, verbose=1
)
search_rf.fit(X_train, y_train)  # Время выполнения
print(f"RF Лучшие параметры: {search_rf.best_params_}")
print(f"CV ROC-AUC: {search_rf.best_score_:.4f}")

#FEATURE IMPORTANCE
print("ШАГ 5: Важность признаков...")
best_rf_pipe = search_rf.best_estimator_
tree_selector = best_rf_pipe.named_steps['tree_selector']
rf_model = best_rf_pipe.named_steps['rf']

# Только selected features
selected_mask = tree_selector.get_support()
selected_idx = np.where(selected_mask)[0]
selected_features = X.columns[selected_idx].tolist()
importances = rf_model.feature_importances_

feat_importance = pd.DataFrame({
    'feature': selected_features,
    'importance': importances
}).sort_values('importance', ascending=False).head(10)

print("Топ-5 признаков:")
print(feat_importance.head())

# График
plt.figure(figsize=(12, 8))
sns.barplot(data=feat_importance, y='feature', x='importance', palette='viridis')
plt.title('🔝 Top-10 Feature Importance (после двойного отбора)', fontsize=16)
plt.xlabel('Importance')
plt.tight_layout()
plt.savefig('output/feature_importance.png', dpi=300, bbox_inches='tight')
print("График: output/feature_importance.png")
plt.show()

print("ШАГ 6: Model Selection (Voting Ensemble)...")
lr_clf = LogisticRegression(random_state=42, max_iter=2000)
rf_clf = RandomForestClassifier(random_state=42)
svc_clf = SVC(probability=True, random_state=42)

voting_clf = VotingClassifier([
    ('lr', lr_clf),
    ('rf', rf_clf),
    ('svc', svc_clf)
], voting='soft')  # soft: по вероятностям

pipe_voting = Pipeline([
    ('scaler', StandardScaler()),
    ('kbest', SelectKBest(f_classif, k=10)),
    ('voting', voting_clf)
])

param_dist_voting = {
    'kbest__k': [10, 15],
    'voting__lr__C': uniform(0.1, 20),
    'voting__rf__n_estimators': randint(50, 150),
    'voting__rf__max_depth': [None, 15],
    'voting__svc__C': uniform(0.1, 20),
    'voting__weights': [[1,1,1], [1,1.5,1], [1,1,1.5], [0.8,1.2,1]]
}

search_voting = RandomizedSearchCV(
    pipe_voting, param_dist_voting, n_iter=30, cv=5,
    scoring='roc_auc', random_state=42, n_jobs=-1, verbose=1
)
search_voting.fit(X_train, y_train)
print(f"Voting Лучшие параметры: {search_voting.best_params_}")
print(f"CV ROC-AUC: {search_voting.best_score_:.4f}")

# ФИНАЛЬНАЯ ОЦЕНКА НА TEST
print("ШАГ 7: Оценка на тестовой выборке...")
best_model = search_voting.best_estimator_
y_pred = best_model.predict(X_test)
y_proba = best_model.predict_proba(X_test)[:, 1]

print("Classification Report:")
print(classification_report(y_test, y_pred))
print(f"Test ROC-AUC: {roc_auc_score(y_test, y_proba):.4f}")

cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(8,6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title('Confusion Matrix (Test Set)')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.savefig('output/confusion_matrix.png', dpi=300)
plt.show()

joblib.dump(best_model, 'output/final_voting_pipeline.pkl')
joblib.dump(search_voting, 'output/full_search_voting.pkl')
print("МОДЕЛИ СОХРАНЕНЫ:")
print("final_voting_pipeline.pkl - готовая к предикту")
print("full_search_voting.pkl - с поиском параметров")

print("PIPELINE ЗАВЕРШЕН! Проверьте папку output/")
print("- binary_classification_dataset.csv")
print("- feature_importance.png")
print("- confusion_matrix.png")
print("- *.pkl модели")