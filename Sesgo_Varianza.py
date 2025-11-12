from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, classification_report
from imblearn.over_sampling import SMOTE
import pandas as pd

#===============
# Cargar dataset
#===============

# Cargar el dataset filtrado (solo víctimas válidas)
df = pd.read_csv("df_victimas.csv")

features = ['rph_edad', 'rph_nivel', 'PRESENCIA_TRAFICO', 'SCREEN_PROP_VEHICULO',
            'enc_region', 'MEDIDAS_CAMARAS_VIGILANCIA', 'MEDIDAS_FOCO', 'MEDIDAS_REJAS']

X = df[features]
y = df['victima']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

#===============
# Balanceo de clases
#===============

smote = SMOTE(random_state=42)
X_train_bal, y_train_bal = smote.fit_resample(X_train, y_train)

print("Distribución después de SMOTE:")
print(y_train_bal.value_counts(normalize=True))

#===============
# Búsqueda de hiperparámetros
#===============

rf = RandomForestClassifier(random_state=42)
param_rf = {
    'n_estimators': [100, 200],
    'max_depth': [5, 10, 15],
    'min_samples_split': [2, 5],
    'min_samples_leaf': [1, 2],
    'class_weight': ['balanced']
}

grid_rf = GridSearchCV(rf, param_rf, cv=5, scoring='f1', n_jobs=-1)
grid_rf.fit(X_train_bal, y_train_bal)

best_rf = grid_rf.best_estimator_
print("Mejores hiperparámetros Random Forest:", grid_rf.best_params_)


xgb = XGBClassifier(random_state=42, eval_metric='logloss')
param_xgb = {
    'n_estimators': [100, 200],
    'max_depth': [3, 6, 10],
    'learning_rate': [0.01, 0.1, 0.2],
    'subsample': [0.8, 1.0],
    'colsample_bytree': [0.8, 1.0]
}

grid_xgb = GridSearchCV(xgb, param_xgb, cv=5, scoring='f1', n_jobs=-1)
grid_xgb.fit(X_train_bal, y_train_bal)

best_xgb = grid_xgb.best_estimator_
print("Mejores hiperparámetros XGBoost:", grid_xgb.best_params_)

#===============
# Evaluaciones
#===============

modelos = {'Random Forest': best_rf, 'XGBoost': best_xgb}
resultados = []

for nombre, modelo in modelos.items():
    modelo.fit(X_train_bal, y_train_bal)
    y_pred = modelo.predict(X_test)
    y_proba = modelo.predict_proba(X_test)[:, 1]

    resultados.append({
        'Modelo': nombre,
        'Accuracy': accuracy_score(y_test, y_pred),
        'Precision': precision_score(y_test, y_pred),
        'Recall': recall_score(y_test, y_pred),
        'F1': f1_score(y_test, y_pred),
        'ROC_AUC': roc_auc_score(y_test, y_proba)
    })

#===============
# Comparativa
#===============

df_resultados = pd.DataFrame(resultados)
print("\nResultados comparativos:")
print(df_resultados)

for nombre, modelo in modelos.items():
    print(f"\n==== {nombre} ====")
    y_pred = modelo.predict(X_test)
    print(classification_report(y_test, y_pred))
    print("Matriz de confusión:")
    print(confusion_matrix(y_test, y_pred))
