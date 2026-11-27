import io
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st


# ---------------------------------------------------------
# CONFIGURACIÓN GENERAL
# ---------------------------------------------------------
st.set_page_config(
    page_title="Análisis de Flores Iris",
    page_icon="🌸",
    layout="wide",
)

COLUMNAS = [
    "largo_sepalo",
    "ancho_sepalo",
    "largo_petalo",
    "ancho_petalo",
    "especies",
]
CARACTERISTICAS = COLUMNAS[:4]
NOMBRES = {
    "largo_sepalo": "Largo del sépalo",
    "ancho_sepalo": "Ancho del sépalo",
    "largo_petalo": "Largo del pétalo",
    "ancho_petalo": "Ancho del pétalo",
}
COLORES = {
    "Setosa": "#2A9D8F",
    "Versicolor": "#E9C46A",
    "Virginica": "#E76F51",
}


# ---------------------------------------------------------
# CARGA Y VALIDACIÓN DE DATOS
# ---------------------------------------------------------
@st.cache_data
def cargar_csv(contenido):
    """Lee el CSV, asigna nombres de columnas y valida sus datos."""
    df = pd.read_csv(io.BytesIO(contenido), header=None)

    # Si el archivo ya incluye encabezados, los reconoce y los normaliza.
    encabezados = [str(c).strip().lower() for c in df.iloc[0].tolist()]
    posibles = {"largo_sepalo", "ancho_sepalo", "largo_petalo", "ancho_petalo", "especies"}
    if posibles.issubset(set(encabezados)):
        df.columns = encabezados
        df = df.iloc[1:].reset_index(drop=True)
    else:
        if df.shape[1] != 5:
            raise ValueError(
                f"El archivo debe contener 5 columnas; se encontraron {df.shape[1]}."
            )
        df.columns = COLUMNAS

    faltantes = [c for c in COLUMNAS if c not in df.columns]
    if faltantes:
        raise ValueError(f"Faltan columnas requeridas: {', '.join(faltantes)}.")

    df = df[COLUMNAS].copy()
    for columna in CARACTERISTICAS:
        df[columna] = pd.to_numeric(df[columna], errors="coerce")
    df["especies"] = df["especies"].astype("string").str.strip().str.capitalize()

    if df[CARACTERISTICAS].isna().any().any():
        raise ValueError("Hay valores no numéricos o vacíos en las características.")
    if df["especies"].isna().any() or (df["especies"] == "").any():
        raise ValueError("Hay especies vacías o sin identificar.")

    df["area_petalo"] = df["largo_petalo"] * df["ancho_petalo"]
    return df


st.title("🌸 Análisis interactivo del conjunto de datos Iris")
st.caption(
    "Exploración, análisis estadístico y visualización de las características "
    "de las flores mediante Pandas, NumPy, Matplotlib y Streamlit."
)

with st.sidebar:
    st.header("Datos de entrada")
    archivo = st.file_uploader(
        "Cargar otro archivo CSV (opcional)",
        type=["csv"],
        help="Si no cargas otro archivo, la aplicación utilizará iris.csv ubicado junto a app.py.",
    )

    if archivo is not None:
        contenido = archivo.getvalue()
        nombre_archivo = archivo.name
    else:
        ruta_csv = Path(__file__).resolve().parent / "iris.csv"
        if not ruta_csv.exists():
            st.error("No se encontró iris.csv junto a app.py. Cárgalo desde aquí.")
            st.stop()
        contenido = ruta_csv.read_bytes()
        nombre_archivo = "iris.csv"

    try:
        df = cargar_csv(contenido)
    except Exception as error:
        st.error(f"No fue posible cargar los datos: {error}")
        st.stop()

    st.success(f"Archivo cargado: {nombre_archivo}")
    st.caption(f"{len(df)} registros válidos")

    especies_disponibles = sorted(df["especies"].dropna().unique().tolist())
    seleccion_especies = st.multiselect(
        "Filtrar por especie en las vistas de análisis",
        especies_disponibles,
        default=especies_disponibles,
    )

# El conjunto completo se conserva para la exploración general.
# El filtro permite revisar análisis y gráficos por especie.
datos = df[df["especies"].isin(seleccion_especies)].copy()
if datos.empty:
    st.warning("Selecciona al menos una especie en el panel lateral.")
    st.stop()

# Cálculos comunes
conteo_especies = df["especies"].value_counts().sort_index()
media_largo_petalo = datos.groupby("especies")["largo_petalo"].mean()
correlacion = np.corrcoef(datos["largo_petalo"], datos["ancho_petalo"])[0, 1]
area_promedio = datos.groupby("especies")["area_petalo"].mean().sort_values(ascending=False)
promedios = datos.groupby("especies")[CARACTERISTICAS].mean()
rangos = promedios.max() - promedios.min()
caracteristica_mas_util = rangos.idxmax()
flor_sepalo_ancho = datos[datos["ancho_sepalo"] == datos["ancho_sepalo"].max()]
setosa_filtrada = df[
    (df["especies"] == "Setosa") & (df["largo_sepalo"] > 5.0)
]

# Indicadores principales
c1, c2, c3, c4 = st.columns(4)
c1.metric("Flores en el archivo", f"{len(df):,}".replace(",", "."))
c2.metric("Especies identificadas", df["especies"].nunique())
c3.metric("Características numéricas", len(CARACTERISTICAS))
c4.metric("Correlación de pétalos", f"{correlacion:.3f}")

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    [
        "1. Exploración",
        "2. Análisis",
        "3. Visualizaciones",
        "4. Reflexiones",
        "5. Datos completos",
    ]
)


# ---------------------------------------------------------
# PESTAÑA 1: EXPLORACIÓN
# ---------------------------------------------------------
with tab1:
    st.header("1. Carga y exploración de datos")

    st.subheader("Primeras 10 filas")
    st.dataframe(df.head(10), use_container_width=True, hide_index=True)

    st.subheader("Información general del DataFrame")
    info = pd.DataFrame(
        {
            "Tipo de dato": df.dtypes.astype(str),
            "Valores no nulos": df.notna().sum(),
            "Valores nulos": df.isna().sum(),
        }
    )
    st.dataframe(info, use_container_width=True)

    st.write(
        f"**Dimensiones:** {df.shape[0]} filas × {df.shape[1]} columnas."
    )

    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Valores nulos por columna")
        nulos = df.isna().sum().rename("Conteo de nulos").to_frame()
        st.dataframe(nulos, use_container_width=True)
    with col_b:
        st.subheader("Cantidad de flores por especie")
        st.dataframe(
            conteo_especies.rename("Frecuencia").to_frame(),
            use_container_width=True,
        )

    st.subheader("Estadísticas descriptivas")
    st.dataframe(df.describe().T, use_container_width=True)


# ---------------------------------------------------------
# PESTAÑA 2: ANÁLISIS PANDAS Y NUMPY
# ---------------------------------------------------------
with tab2:
    st.header("2. Análisis con Pandas y NumPy")
    st.caption(
        "Los resultados de esta sección consideran las especies seleccionadas "
        "en el panel lateral."
    )

    st.subheader("2.1. Media del largo del pétalo por especie")
    st.dataframe(
        media_largo_petalo.rename("Media del largo del pétalo (cm)").to_frame(),
        use_container_width=True,
    )

    st.subheader("2.2. Flor con el sépalo más ancho")
    st.write(
        f"El mayor ancho de sépalo encontrado es **{datos['ancho_sepalo'].max():.2f} cm**."
    )
    st.dataframe(flor_sepalo_ancho, use_container_width=True, hide_index=True)

    st.subheader("2.3. Correlación entre largo y ancho del pétalo")
    st.metric("Coeficiente de correlación de Pearson (NumPy)", f"{correlacion:.4f}")
    if correlacion >= 0.7:
        st.info("La relación observada es positiva y fuerte: ambas medidas tienden a aumentar juntas.")
    elif correlacion >= 0.3:
        st.info("La relación observada es positiva y moderada.")
    elif correlacion > 0:
        st.info("La relación observada es positiva, pero débil.")
    elif correlacion <= -0.7:
        st.info("La relación observada es negativa y fuerte.")
    else:
        st.info("La relación lineal observada es débil o cercana a cero.")

    st.subheader("2.4. Columna calculada: área del pétalo")
    st.write("Se calcula multiplicando el largo del pétalo por su ancho.")
    st.dataframe(
        datos[["largo_petalo", "ancho_petalo", "area_petalo"]].head(10),
        use_container_width=True,
        hide_index=True,
    )

    st.subheader("2.5. Flores Setosa con largo de sépalo mayor que 5,0 cm")
    st.dataframe(setosa_filtrada, use_container_width=True, hide_index=True)
    st.metric("Total encontrado en el conjunto completo", len(setosa_filtrada))


# ---------------------------------------------------------
# PESTAÑA 3: VISUALIZACIONES
# ---------------------------------------------------------
with tab3:
    st.header("3. Visualización con Matplotlib")
    st.caption("Los gráficos se actualizan según las especies seleccionadas.")

    st.subheader("3.1. Histograma del largo del sépalo")
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.hist(datos["largo_sepalo"], bins=20, color="#6BAED6", edgecolor="white")
    ax.set_xlabel("Largo del sépalo (cm)")
    ax.set_ylabel("Frecuencia")
    ax.set_title("Distribución del largo del sépalo")
    ax.grid(axis="y", alpha=0.25)
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("3.2. Dispersión: largo versus ancho del pétalo")
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for especie in sorted(datos["especies"].unique()):
        parte = datos[datos["especies"] == especie]
        ax.scatter(
            parte["largo_petalo"],
            parte["ancho_petalo"],
            label=especie,
            color=COLORES.get(especie, None),
            alpha=0.75,
            edgecolors="white",
            linewidths=0.4,
        )
    ax.set_xlabel("Largo del pétalo (cm)")
    ax.set_ylabel("Ancho del pétalo (cm)")
    ax.set_title("Relación entre largo y ancho del pétalo por especie")
    ax.legend(title="Especie")
    ax.grid(alpha=0.25)
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("3.3. Barras: media del ancho del sépalo por especie")
    media_ancho = datos.groupby("especies")["ancho_sepalo"].mean()
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.bar(
        media_ancho.index,
        media_ancho.values,
        color=[COLORES.get(x, "#6BAED6") for x in media_ancho.index],
        edgecolor="white",
    )
    ax.set_xlabel("Especie")
    ax.set_ylabel("Ancho promedio del sépalo (cm)")
    ax.set_title("Media del ancho del sépalo por especie")
    ax.grid(axis="y", alpha=0.25)
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("3.4. Histogramas de las cuatro características")
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    colores_hist = ["#6BAED6", "#74C476", "#FDAE6B", "#9E9AC8"]
    for ax, caracteristica, color in zip(axes.flat, CARACTERISTICAS, colores_hist):
        ax.hist(datos[caracteristica], bins=15, color=color, edgecolor="white")
        ax.set_title(NOMBRES[caracteristica])
        ax.set_xlabel("Medida (cm)")
        ax.set_ylabel("Frecuencia")
        ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


# ---------------------------------------------------------
# PESTAÑA 4: PREGUNTAS DE REFLEXIÓN
# ---------------------------------------------------------
with tab4:
    st.header("4. Preguntas de reflexión")

    st.subheader("4.1. ¿Qué especie tiene, en promedio, los pétalos más grandes?")
    st.write("Se compara el área promedio del pétalo, calculada como largo × ancho.")
    st.dataframe(
        area_promedio.rename("Área promedio del pétalo (cm²)").to_frame(),
        use_container_width=True,
    )
    especie_mayor = area_promedio.idxmax()
    st.success(
        f"{especie_mayor} presenta la mayor área promedio de pétalo "
        f"({area_promedio.max():.2f} cm²) dentro de la selección actual."
    )

    st.subheader("4.2. ¿Existe una relación lineal entre el largo y ancho del pétalo?")
    st.metric("Correlación de Pearson", f"{correlacion:.4f}")
    if correlacion >= 0.7:
        interpretacion = (
            "Sí. Los datos muestran una correlación positiva fuerte: en general, "
            "cuando aumenta el largo del pétalo también aumenta su ancho."
        )
    elif correlacion >= 0.3:
        interpretacion = "Se observa una relación positiva moderada entre ambas medidas."
    elif correlacion > 0:
        interpretacion = "Se observa una relación positiva débil entre ambas medidas."
    else:
        interpretacion = "No se observa una relación positiva entre ambas medidas."
    st.info(interpretacion)
    st.caption("La correlación describe una asociación lineal y no demuestra causalidad.")

    st.subheader("4.3. ¿Qué característica parece más útil para diferenciar especies?")
    st.write("Promedios de las características por especie:")
    st.dataframe(promedios.rename(columns=NOMBRES), use_container_width=True)

    st.write("Rango entre los promedios de las especies para cada característica:")
    st.dataframe(
        rangos.rename(index=NOMBRES)
        .sort_values(ascending=False)
        .rename("Rango de promedios (cm)")
        .to_frame(),
        use_container_width=True,
    )
    st.success(
        f"Según este criterio, **{NOMBRES[caracteristica_mas_util].lower()}** "
        f"es la característica que presenta el mayor rango entre los promedios "
        f"({rangos[caracteristica_mas_util]:.2f} cm)."
    )
    st.caption(
        "Este criterio compara la separación de los promedios; por sí solo no "
        "constituye una evaluación completa de clasificación."
    )


# ---------------------------------------------------------
# PESTAÑA 5: EXPLORADOR Y DESCARGA
# ---------------------------------------------------------
with tab5:
    st.header("5. Explorador de datos")
    st.write("Consulta el conjunto de datos completo, incluida la columna calculada.")

    busqueda = st.text_input("Buscar dentro de la tabla (especie o valor)")
    tabla = df.copy()
    if busqueda.strip():
        mascara = tabla.astype(str).apply(
            lambda columna: columna.str.contains(busqueda, case=False, na=False)
        ).any(axis=1)
        tabla = tabla[mascara]

    st.dataframe(tabla, use_container_width=True, hide_index=True)
    csv_salida = df.to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        "Descargar datos con área del pétalo (CSV)",
        data=csv_salida,
        file_name="iris_con_area_petalo.csv",
        mime="text/csv",
    )

st.divider()
st.caption(
    "Aplicación desarrollada con Streamlit, Pandas, NumPy y Matplotlib. "
    "Los cálculos se realizan directamente a partir del archivo CSV cargado."
)
