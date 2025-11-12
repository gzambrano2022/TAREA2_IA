import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import scipy.stats as ss
import pandas as pd

#=======================
#  Cargar dataset y las variables predictoras
#=======================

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
#=======================
#  Función cramer's v
#=======================

def cramers_v(x, y):
    confusion_matrix = pd.crosstab(x, y)
    chi2 = ss.chi2_contingency(confusion_matrix)[0]
    n = confusion_matrix.sum().sum()
    phi2 = chi2 / n
    r, k = confusion_matrix.shape
    phi2corr = max(0, phi2 - ((k - 1) * (r - 1)) / (n - 1))
    rcorr = r - ((r - 1) ** 2) / (n - 1)
    kcorr = k - ((k - 1) ** 2) / (n - 1)
    return np.sqrt(phi2corr / min((kcorr - 1), (rcorr - 1)))

#=======================
#  obtener resultados de correlaciones con binaria, ordinales y nominales
#=======================

corr_results = {}

for col in variables_predictoras:
    try:
        if df[col].nunique() == 2:
            # Binaria vs Binaria = Phi (equivalente a Pearson)
            corr = df[[col, 'victima']].corr().iloc[0, 1]
        elif col == 'rph_edad':
            # Ordinal = Spearman
            corr = df[[col, 'victima']].corr(method='spearman').iloc[0, 1]
        else:
            # Nominal = Cramér's V
            corr = cramers_v(df[col], df['victima'])
        corr_results[col] = corr
    except Exception as e:
        corr_results[col] = np.nan
        print(f"Error en {col}: {e}")

#=======================
#  Convertir a DataFRame y prdenar
#=======================

corr_df = pd.DataFrame.from_dict(corr_results, orient='index', columns=['Correlación con victima'])
corr_df = corr_df.sort_values('Correlación con victima', ascending=False)

print("\nTop 10 variables más asociadas con ser víctima:\n")
print(corr_df.head(10))

#=======================
#  grafico de correlacion con victima
#=======================

plt.figure(figsize=(8, 10))
sns.heatmap(
    corr_df,
    cmap="vlag",
    center=0,
    annot=True,
    fmt=".3f"
)
plt.title("Matriz de correlación con 'victima'")
plt.ylabel("Variable predictora")
plt.xlabel("Correlación")
plt.tight_layout()
plt.show()

#=======================
#  mapa de calor para correlaciones binarias
#=======================

binary_cols = [v for v in variables_predictoras if df[v].nunique() == 2]
if len(binary_cols) > 1:
    binary_corr = df[binary_cols].corr()
    plt.figure(figsize=(12, 10))
    sns.heatmap(binary_corr, cmap="coolwarm", center=0)
    plt.title("Mapa de calor")
    plt.tight_layout()
    plt.show()
else:
    print("No se encontraron suficientes variables binarias para el heatmap.")

#=======================
# Boxplot para victima y edad
#=======================

plt.figure(figsize=(6, 4))
sns.boxplot(x='victima', y='rph_edad', data=df, palette="Set2")
plt.title("Distribución de la edad según ser víctima o no")
plt.xlabel("Víctima (0: No, 1: Sí)")
plt.ylabel("Edad")

# Etiquetas personalizadas para cada código de edad
etiquetas_edad = [
    '0 a 14 años',
    '15 a 19 años',
    '20 a 29 años',
    '30 a 39 años',
    '40 a 49 años',
    '50 a 59 años',
    '60 a 69 años',
    '70 o más'
]

plt.yticks(ticks=range(len(etiquetas_edad)), labels=etiquetas_edad)
plt.show()


#=======================
# Gráfico de barras para victimas y sexo
#=======================

plt.figure(figsize=(6, 5))
sns.countplot(x='rph_sexo', hue='victima', data=df, palette='Set1')
plt.title("Distribución de víctimas por sexo")
plt.xlabel("Sexo")
plt.ylabel("Frecuencia")
plt.legend(title="Víctima", labels=["No", "Sí"])
plt.xticks([0, 1], ['Hombre', 'Mujer'])
plt.tight_layout()
plt.show()
