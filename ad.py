import pandas as pd

dataset = pd.read_csv("dataset.csv", sep=';', quotechar='"')
df = pd.DataFrame(dataset)
print(df.head())

df_validas = df.loc[:, df.isnull().mean() < 0.9]
print(df_validas.shape)

columnas_a_eliminar = [
     'EV_CONFIA_FMP',
 'EV_CONOCE_FMP',
 'EV_CONFIA_PDI',
 'EV_CONOCE_PDI',
 'EV_CONFIA_CCH',
 'EV_CONOCE_CCH',
 'CONOCE_PAV_1',
 'CONOCE_DS',
 'PRESENCIA_CARABINEROS',
 'EVAL_CARAB_COMUNA_6',
 'EVAL_CARAB_COMUNA_5',
 'EVAL_CARAB_COMUNA_4',
 'EVAL_CARAB_COMUNA_3',
 'EVAL_CARAB_COMUNA_2',
 'EVAL_CARAB_COMUNA_1',
 'EVAL_MEDIACION',
 'EVAL_ACCIONES',
 'EVAL_BARRIOS',
 'EVAL_PATRULLAJE',
 'EVAL_ACUDE',
'Fact_Pers_Regional_102',
 'Fact_Hog_Regional_102',
 'com102',
 'Conglomerado',
 'VarStrat',
 'Fact_Hog_Reg',
 'Fact_Pers_Reg',
  'rph_proveedor',
  'enc_idr',
 'idhogar',
 'rph_ID',
'rph_parentesco',
 'rph_numHogar',
 'rph_numeroLinea',
 'IH_cantidad_hogar',
 'IH_comparte_gastos',
 'IH_residencia_habitual',
 'rph_lugar_nacimiento',
 'rph_pertenencia_indigena',
 'rph_disc_f',
 'rph_disc_e',
 'rph_disc_d',
 'rph_disc_c',
 'rph_disc_b',
 'rph_disc_a',
 'rph_idgen',
 'Hogar_Kish',
 'Kish',
'rph_categoria_ocupacional'
]

df_filtrado = df_validas.drop(columns=columnas_a_eliminar)
print(df_filtrado.head())

df_filtrado.to_csv('df_filtrado.csv', index=False)


