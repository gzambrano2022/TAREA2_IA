from sklearn.feature_selection import SelectKBest, chi2
from sklearn.feature_selection import mutual_info_classif
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report


#===============
# Cargar dataset
#===============

# Cargar el dataset filtrado (solo víctimas válidas)
df = pd.read_csv("df_victimas.csv")

variables_predictoras = [
    # Demográficas
    'rph_edad', 'rph_sexo', 'rph_nacionalidad', 'rph_estadocivil',
    'rph_nse', 'rph_nivel', 'rph_situacion_laboral_a', 'rph_situacion_laboral_b',
    'enc_region',

    # Contexto
    'ANTIG_SECTOR', 'PRESENCIA_TRAFICO', 'PRESENCIA_ARMAS',
    'POSESION_ARMA', 'SCREEN_PROP_VEHICULO',

    # Medidas de seguridad
    'MEDIDAS_PERRO', 'MEDIDAS_ALARMA_PRIVADA', 'MEDIDAS_CAMARAS_VIGILANCIA',
    'MEDIDAS_REJAS', 'MEDIDAS_CERCO', 'MEDIDAS_PROTECCION',
    'MEDIDAS_SEGURO', 'MEDIDAS_FOCO',

    # Comunidad
    'VECINOS_MEDIDAS_WHATSAPP', 'VECINOS_MEDIDAS_VIGILANCIA',
    'VECINOS_MEDIDAS_AL_COMUNIT', 'VECINOS_MEDIDAS_COORD_POL',
    'VECINOS_MEDIDAS_COORD_MUN', 'VECINOS_MEDIDAS_TELEVIG',
    'VECINOS_MEDIDAS_PRIVAD'
]

#===============
# Método chi2
#===============

X = df[variables_predictoras]
y = df['victima']

# Asegurar que no haya NaN y los valores sean no negativos
X = X.fillna(0)

selector = SelectKBest(score_func=chi2, k='all')
selector.fit(X, y)

chi2_scores = pd.DataFrame({
    'Variable': variables_predictoras,
    'Chi2': selector.scores_,
    'p-value': selector.pvalues_
}).sort_values('Chi2', ascending=False)

print("Ranking de variables según Chi-cuadrado:\n")
print(chi2_scores)

#===============
# Método MI
#===============

data = df.copy()

data = data.replace({88: np.nan, 99: np.nan, 96: np.nan})

# Reemplaza los valores nulos con la moda de cada columna.
data = data.apply(lambda col: col.fillna(col.mode()[0]) if col.isnull().any() else col)

X = data[variables_predictoras]
y = data['victima']

mi_scores = mutual_info_classif(X, y, discrete_features=True, random_state=42)

nuevo_df = pd.DataFrame({
    'Variable': X.columns,
    'MI_Score': mi_scores
}).sort_values(by='MI_Score', ascending=False)

print("\nTop 15 variables más relacionadas con 'victima' según Información Mutua:\n")
print(nuevo_df)

#===============
# Modelos supervisados - RF y GXBOOST
#===============

mejores_features = [
    'rph_edad',
    'rph_nivel',
    'ANTIG_SECTOR',
    'SCREEN_PROP_VEHICULO',
    'PRESENCIA_TRAFICO',
    'rph_nse',
    'MEDIDAS_CAMARAS_VIGILANCIA',
    'MEDIDAS_FOCO',
    'VECINOS_MEDIDAS_TELEVIG',
    'MEDIDAS_REJAS'
]

# Variables predictoras y objetivo
X = df[mejores_features]
y = df['victima']

# Dividir en entrenamiento y prueba (80/20)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report

# Modelo 1: Regresión Logística
log_reg = LogisticRegression(max_iter=1000, random_state=42)
log_reg.fit(X_train, y_train)
y_pred_lr = log_reg.predict(X_test)

# Modelo 2: Random Forest
rf = RandomForestClassifier(n_estimators=200, random_state=42)
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)

# Evaluación
def evaluar_modelo(y_true, y_pred, nombre):
    print(f"\n🔹 Resultados de {nombre}:")
    print(f"Accuracy:  {accuracy_score(y_true, y_pred):.3f}")
    print(f"Precision: {precision_score(y_true, y_pred):.3f}")
    print(f"Recall:    {recall_score(y_true, y_pred):.3f}")
    print(f"F1-Score:  {f1_score(y_true, y_pred):.3f}")
    print("\nMatriz de confusión:")
    print(confusion_matrix(y_true, y_pred))
    print("\n", classification_report(y_true, y_pred))

evaluar_modelo(y_test, y_pred_lr, "Regresión Logística")
evaluar_modelo(y_test, y_pred_rf, "Random Forest")
