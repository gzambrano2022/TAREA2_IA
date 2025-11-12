import pandas as pd
import numpy as np

#=======================
#  Cargar dataset
#=======================
df = pd.read_csv("df_filtrado.csv")
df = df.drop(columns=['Unnamed: 0'], errors='ignore')

print("Dimensiones del dataset", df.shape)

data_type = df.dtypes.value_counts()
print(data_type)

#=======================
# Agrupar variables de tipo "delito"
# para crear variable objetivo
#=======================

delitos_cols = [c for c in df.columns if any(
    c.startswith(prefix) for prefix in [
        'RDV', 'RDDV', 'RFV', 'RVI', 'RPS', 'HUR', 'FRB', 'EST',
        'AGR', 'AMEN', 'EXT', 'SOB', 'HACK', 'VIRUS', 'BULLY',
        'SUPLANT', 'VH_', 'VP_', 'COSC_DC', 'DEN_VHDC', 'RVH_DC',
        'RVI_INTENTO', 'RVI_AGREG', 'RDV_INTENTO', 'RFV_INTENTO'
    ])
]

def clasificar_victima(row):
    valores = row[delitos_cols]
    if (valores == 1).any():
        return 1
    elif (valores == 0).any():
        return 0
    else:
        return np.nan

df['victima'] = df.apply(clasificar_victima, axis=1)

victima_counts = df['victima'].value_counts(dropna=False)
num_victimas = victima_counts.get(1.0, 0)
num_no_victimas = victima_counts.get(0.0, 0)
num_nan = df['victima'].isna().sum()

print(f"Total victimas (1): {num_victimas}")
print(f"Total no victimas (0): {num_no_victimas}")
print(f"Total NaN (sin información): {num_nan}")
print(f"Total registros: {len(df)}")

#=======================
# Copiar dataframe filtrado al df_victimas
#=======================

df_victimas = df[df['victima'].isin([0, 1])].copy()
print(f"Registros con información válida: {len(df_victimas)}")
df_victimas

#=======================
# Variables predictorias
#=======================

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

df_victimas.to_csv('df_victimas.csv', index=False)
