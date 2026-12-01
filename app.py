import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title='Inflación en Colombia | EDA', page_icon='📊', layout='wide')

@st.cache_data
def generar_datos(semilla: int) -> pd.DataFrame:
    rng = np.random.default_rng(semilla)
    fechas = pd.date_range('2019-01-01', '2026-11-01', freq='MS')
    ciudades = ['Bogotá', 'Medellín', 'Cali', 'Barranquilla', 'Bucaramanga']
    grupos = ['Alimentos', 'Alojamiento y servicios', 'Transporte', 'Salud', 'Educación', 'Otros']
    # Cada fila es una observación sintética ciudad-grupo-mes, con posibles repeticiones.
    n = 1000
    mes = rng.choice(fechas.to_numpy(), n)
    ciudad = rng.choice(ciudades, n)
    grupo = rng.choice(grupos, n)
    # Trayectorias mensuales ficticias comunes a todas las observaciones.
    base = pd.DataFrame({'fecha': fechas})
    t = np.arange(len(fechas))
    base['tasa_politica_pct'] = np.clip(5 + 4*np.sin((t-25)/13) + rng.normal(0,.4,len(t)), 1, 14)
    base['trm_cop_usd'] = np.clip(3500 + 9*t + 250*np.sin(t/8) + rng.normal(0,100,len(t)), 2800, 5200)
    base['desempleo_pct'] = np.clip(10 + 2*np.sin(t/9) + rng.normal(0,.7,len(t)), 5, 20)
    base['expectativas_12m_pct'] = np.clip(4 + 1.5*np.sin((t-20)/12) + rng.normal(0,.4,len(t)), 0, 15)
    df = pd.DataFrame({'fecha': mes, 'ciudad': ciudad, 'grupo_gasto': grupo}).merge(base,on='fecha',how='left')
    efecto = df['grupo_gasto'].map(dict(zip(grupos,[1.4,.3,.8,-.2,-.4,0])))
    df['inflacion_anual_pct'] = np.clip(df['expectativas_12m_pct'] + efecto + rng.normal(0,1.6,n), -4, 20)
    df['inflacion_mensual_pct'] = np.clip(100*np.expm1(np.log1p(df['inflacion_anual_pct']/100)/12) + rng.normal(0,.35,n), -3, 5)
    df['ipc_simulado'] = 100*np.exp((df['fecha'].dt.year-2019 + (df['fecha'].dt.month-1)/12)*.045 + efecto*.01 + rng.normal(0,.015,n))
    columnas = ['fecha','ciudad','grupo_gasto','ipc_simulado','inflacion_mensual_pct','inflacion_anual_pct','tasa_politica_pct','trm_cop_usd','desempleo_pct','expectativas_12m_pct']
    df = df[columnas].sort_values('fecha').reset_index(drop=True)
    numericas = df.select_dtypes(include='number').columns
    df[numericas] = df[numericas].round(2)
    return df

st.title('Dashboard de inflación en Colombia')
st.caption('Laboratorio de análisis exploratorio de datos (EDA)')
st.warning('Datos completamente sintéticos. No corresponden a cifras del DANE ni del Banco de la República. El IPC y las tasas se simulan por separado: no constituyen una serie contablemente consistente. No utilizar para pronósticos ni inferencia causal.')
with st.sidebar:
    st.header('Configuración')
    semilla = st.number_input('Semilla aleatoria', min_value=0, max_value=2147483647, value=42, step=1)
    df = generar_datos(int(semilla))
    st.caption(f'Base original: {df.shape[0]:,} filas × {df.shape[1]} columnas')
    fechas = st.date_input('Periodo', value=(df.fecha.min().date(),df.fecha.max().date()), min_value=df.fecha.min().date(),max_value=df.fecha.max().date())
    ciudades = st.multiselect('Ciudades', sorted(df.ciudad.unique()), default=sorted(df.ciudad.unique()))
    grupos = st.multiselect('Grupos de gasto', sorted(df.grupo_gasto.unique()), default=sorted(df.grupo_gasto.unique()))
    st.download_button('Descargar base completa (CSV)', df.to_csv(index=False).encode('utf-8-sig'), 'inflacion_simulada.csv','text/csv')
if len(fechas) != 2:
    st.info('Selecciona las dos fechas del intervalo.'); st.stop()
filtrado = df.loc[df.fecha.between(pd.Timestamp(fechas[0]),pd.Timestamp(fechas[1])) & df.ciudad.isin(ciudades) & df.grupo_gasto.isin(grupos)].copy()
if filtrado.empty:
    st.info('No hay observaciones para estos filtros.'); st.stop()
num = filtrado.select_dtypes(include='number').columns.tolist()
a,b,c,d = st.columns(4)
a.metric('Observaciones',f'{len(filtrado):,}')
b.metric('Inflación anual media',f'{filtrado.inflacion_anual_pct.mean():.2f}%')
c.metric('Inflación mensual media',f'{filtrado.inflacion_mensual_pct.mean():.2f}%')
d.metric('Desviación estándar anual',f'{filtrado.inflacion_anual_pct.std():.2f} pp' if len(filtrado)>1 else 'N/D')
st.caption('Promedios simples de observaciones sintéticas; no equivalen al IPC nacional ponderado.')
t1,t2,t3,t4 = st.tabs(['Evolución','Distribuciones','Relaciones','Datos y calidad'])
with t1:
    mensual = filtrado.groupby('fecha',as_index=False)[['inflacion_anual_pct','expectativas_12m_pct','tasa_politica_pct']].mean()
    st.plotly_chart(px.line(mensual,x='fecha',y=['inflacion_anual_pct','expectativas_12m_pct','tasa_politica_pct'],markers=True,title='Promedios mensuales de las observaciones filtradas',labels={'value':'Porcentaje','variable':'Indicador','fecha':'Fecha'}),use_container_width=True)
    por_grupo = filtrado.groupby('grupo_gasto',as_index=False).inflacion_anual_pct.mean().sort_values('inflacion_anual_pct')
    st.plotly_chart(px.bar(por_grupo,x='inflacion_anual_pct',y='grupo_gasto',orientation='h',title='Inflación anual media por grupo de gasto'),use_container_width=True)
with t2:
    variable = st.selectbox('Variable numérica',num,index=num.index('inflacion_anual_pct'))
    st.plotly_chart(px.histogram(filtrado,x=variable,nbins=30,marginal='box',title='Histograma y diagrama de caja'),use_container_width=True)
    st.plotly_chart(px.box(filtrado,x='ciudad',y=variable,color='ciudad',points='outliers',title='Distribución por ciudad'),use_container_width=True)
    st.subheader('Estadísticas descriptivas')
    st.dataframe(filtrado[num].describe().T.round(2),use_container_width=True)
with t3:
    corr = filtrado[num].corr()
    st.plotly_chart(px.imshow(corr,text_auto='.2f',color_continuous_scale='RdBu_r',zmin=-1,zmax=1,title='Matriz de correlaciones de Pearson',aspect='auto'),use_container_width=True)
    x = st.selectbox('Eje X',num,index=num.index('tasa_politica_pct'))
    y = st.selectbox('Eje Y',num,index=num.index('inflacion_anual_pct'))
    st.plotly_chart(px.scatter(filtrado,x=x,y=y,color='grupo_gasto',hover_data=['fecha','ciudad'],title='Relación entre variables'),use_container_width=True)
    st.caption('La correlación no implica causalidad. Los indicadores macroeconómicos se repiten por mes; las filas no son observaciones independientes.')
with t4:
    st.subheader('Base de datos filtrada')
    st.dataframe(filtrado,use_container_width=True,hide_index=True)
    st.download_button('Descargar datos filtrados (CSV)',filtrado.to_csv(index=False).encode('utf-8-sig'),'inflacion_filtrada.csv','text/csv')
    calidad = pd.DataFrame({'tipo':filtrado.dtypes.astype(str),'faltantes':filtrado.isna().sum(),'valores_unicos':filtrado.nunique()})
    st.subheader('Diagnóstico de calidad')
    st.dataframe(calidad,use_container_width=True)
    st.write(f'Duplicados exactos: {filtrado.duplicated().sum()}')
    st.write('**Unidad de observación:** registro simulado de ciudad, grupo de gasto y mes. Puede haber varias muestras para una misma combinación.')
    st.markdown('''**Diccionario de variables**

| Variable | Definición |
|---|---|
| fecha | Mes de referencia |
| ciudad | Ciudad colombiana |
| grupo_gasto | Categoría ilustrativa de gasto |
| ipc_simulado | Índice de precios ficticio, escala de referencia 100 |
| inflacion_mensual_pct | Variación mensual simulada (%) |
| inflacion_anual_pct | Variación anual simulada (%) |
| tasa_politica_pct | Tasa nominal de política monetaria ficticia (%) |
| trm_cop_usd | Pesos colombianos por dólar ficticios |
| desempleo_pct | Tasa de desempleo simulada (%) |
| expectativas_12m_pct | Expectativas de inflación a 12 meses simuladas (%) |
''')
