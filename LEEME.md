Pasos:

Crear entorno virtual:
python -m venv venv

Activar entorno virtual:
venv\Scripts\Activate.ps1

Instalar dependencias:
pip install -r requirements.txt

Uso:
Ejecutar el Mini-RAG:
python app.py

Ejemplos de Preguntas
Preguntas que SÍ responde:
¿Qué son los macronutrientes?
¿Qué riesgos tienen los alimentos ultraprocesados?
¿Cuánta agua debo beber al día?

Preguntas que NO responde:

¿Quién ganó el Mundial 2022?
¿Cuál es la capital de Guatemala?

El sistema solo responde con información contenida en los documentos de la carpeta data/.