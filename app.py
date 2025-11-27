import os
from pathlib import Path
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableParallel, RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_community.vectorstores.faiss import DistanceStrategy
import unicodedata

# ======= Configuración =======
GROQ_API_KEY = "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"
GROQ_MODEL = "llama-3.3-70b-versatile"  # Modelo potente de Groq
EMB_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

K_TOP = 3
MAX_ALLOWED_DISTANCE = 0.7
DEBUG = False

# ======= Utilidades =======
def normalize_text(s: str) -> str:
    """Normaliza texto: lowercase, sin acentos"""
    s = s.lower().strip()
    s = unicodedata.normalize("NFD", s)
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn")
    return unicodedata.normalize("NFC", s)

def load_corpus(folder="data"):
    """Carga todos los archivos .txt del folder"""
    base = Path(folder)
    base.mkdir(parents=True, exist_ok=True)
    texts = []
    for f in base.glob("*.txt"):
        try:
            content = f.read_text(encoding="utf-8")
            texts.append(content)
            print(f"[OK] Cargado: {f.name}")
        except Exception as e:
            print(f"[ERROR] Error en {f.name}: {e}")
    return "\n\n".join(texts)

def format_docs(docs):
    """Formatea documentos recuperados"""
    if not docs:
        return ""
    return "\n\n".join([d.page_content for d in docs])

# ======= Recuperador con filtro de distancia =======
def retrieve_with_gate(db, query, k=K_TOP, max_dist=MAX_ALLOWED_DISTANCE):
    """
    Recupera documentos y filtra por distancia.
    Si ninguno cumple el umbral, devuelve lista vacía.
    """
    pairs = db.similarity_search_with_score(query, k=k)
    if not pairs:
        return [], None
    
    pairs.sort(key=lambda x: x[1] if x[1] is not None else 1e9)
    best_doc, best_distance = pairs[0]
    
    if best_distance is None or best_distance > max_dist:
        return [], best_distance
    
    return [d for d, _ in pairs], best_distance

# ======= Construcción del Mini-RAG =======
def build_chain():
    print("\n" + "="*60)
    print("INICIALIZANDO MINI-RAG")
    print("="*60)
    
    # 1. Cargar corpus de la carpeta data/
    raw_text = load_corpus("data")
    
    if not raw_text.strip():
        print("\n[ADVERTENCIA] No hay documentos en /data/*.txt")
        print("   Agrega los 3 archivos de texto y vuelve a ejecutar.")
        return None
    
    print(f"\n[OK] Corpus cargado: {len(raw_text)} caracteres")
    
    # 2. Dividir en chunks
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=200,
        chunk_overlap=50,
        separators=["\n\n", "\n", ". ", " "]
    )
    chunks = splitter.split_text(raw_text)
    print(f"[OK] Generados {len(chunks)} fragmentos")
    
    # 3. Crear embeddings (Transformer)
    print(f"[OK] Cargando modelo de embeddings: {EMB_MODEL}")
    emb = HuggingFaceEmbeddings(
        model_name=EMB_MODEL,
        encode_kwargs={"normalize_embeddings": True}
    )
    
    # 4. Crear base de datos vectorial FAISS
    print("[OK] Creando base de datos vectorial FAISS...")
    db = FAISS.from_texts(
        chunks,
        embedding=emb,
        distance_strategy=DistanceStrategy.COSINE
    )
    
    # 5. Configurar LLM de Groq (Modelo Fundacional)
    print(f"[OK] Conectando con Groq API - Modelo: {GROQ_MODEL}")
    llm = ChatGroq(
        groq_api_key=GROQ_API_KEY,
        model_name=GROQ_MODEL,
        temperature=0.0,
        max_tokens=500
    )
    
    # 6. Crear prompt template
    TEMPLATE = """Eres un asistente especializado en alimentación saludable.

INSTRUCCIONES:
- Responde SOLO usando la información del CONTEXTO.
- Si el CONTEXTO no tiene la respuesta, di: "No tengo información sobre eso en mis documentos."
- Sé claro, preciso y directo.
- No inventes información.

Pregunta: {question}

CONTEXTO:
{context}

Respuesta:"""
    
    prompt = ChatPromptTemplate.from_template(TEMPLATE)
    
    # 7. Función RAG con control de relevancia
    def rag_fn(question: str):
        print(f"\n{'='*60}")
        print(f"Pregunta: {question}")
        print(f"{'='*60}\n")
        
        # Recuperar documentos relevantes
        docs, best_distance = retrieve_with_gate(db, question, k=K_TOP, max_dist=MAX_ALLOWED_DISTANCE)
        
        if not docs:
            return "Lo siento, no tengo información sobre eso en mis documentos de alimentación saludable."
        
        # Construir cadena RAG
        chain = (
            RunnableParallel(
                context=lambda _: format_docs(docs),
                question=RunnablePassthrough()
            )
            | prompt
            | llm
            | StrOutputParser()
        )
        
        response = chain.invoke(question)
        return response
    
    print("\n[OK] Mini-RAG construido exitosamente\n")
    return rag_fn

# ======= Interfaz CLI =======
if __name__ == "__main__":
    rag = build_chain()
    
    if rag is None:
        print("\n[ERROR] No se pudo construir el RAG. Verifica la carpeta data/")
        exit(1)
    
    print("="*60)
    print("MINI-RAG LISTO")
    print("="*60)
    print("Escribe tu pregunta o 'salir' para terminar\n")
    
    while True:
        try:
            pregunta = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n\nHasta luego!")
            break
        
        if not pregunta or pregunta.lower() in ['salir', 'exit', 'quit']:
            print("\nHasta luego!")
            break
        
        respuesta = rag(pregunta)
        
        print(f"\nRespuesta:\n{respuesta}")
        print(f"\n{'='*60}\n")