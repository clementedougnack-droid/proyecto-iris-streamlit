ENTREGA - ANÁLISIS DE FLORES IRIS CON STREAMLIT

ARCHIVOS
- app.py: aplicación principal.
- iris.csv: base de datos.
- requirements.txt: bibliotecas necesarias.

EJECUCIÓN
1. Guarda app.py e iris.csv en la misma carpeta.
2. Abre una terminal en esa carpeta.
3. Instala las dependencias:
   pip install -r requirements.txt
4. Ejecuta:
   streamlit run app.py
5. Streamlit abrirá la aplicación en el navegador.

NOTA
La aplicación utiliza iris.csv automáticamente si está en la misma carpeta.
También permite cargar otro CSV desde el panel lateral. El CSV debe contener
las cinco columnas del conjunto Iris, sin encabezado o con los encabezados
largo_sepalo, ancho_sepalo, largo_petalo, ancho_petalo y especies.
