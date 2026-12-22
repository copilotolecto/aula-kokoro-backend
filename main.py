from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from groq import Groq
import fitz, spacy, pyphen, requests, base64, json, os, re, random

app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

cliente_ia = Groq(api_key=os.environ.get("GROQ_API_KEY"))
HF_TOKEN = os.environ.get("HF_TOKEN")
nlp = spacy.load("es_core_news_sm")
dic_silabas = pyphen.Pyphen(lang="es")


class SolicitudEntrenamiento(BaseModel):
    verbos: list[str]
    cantidad: int = 5


def generar_imagen_ia(prompt_en: str) -> str:
    url = "https://router.huggingface.co/hf-inference/models/black-forest-labs/FLUX.1-schnell"
    headers = {"Authorization": f"Bearer {HF_TOKEN}"}
    try:
        res = requests.post(url, headers=headers, json={"inputs": prompt_en}, timeout=45)
        if res.status_code == 200:
            return "data:image/jpeg;base64," + base64.b64encode(res.content).decode("utf-8")
        print("Error de imagen:", res.status_code, res.text[:200])
    except Exception as e:
        print("Error de imagen:", e)
    return ""


@app.post("/procesar-pdf/")
async def procesar_pdf(file: UploadFile = File(...)):
    contenido = await file.read()
    doc = fitz.open(stream=contenido, filetype="pdf")
    texto = re.sub(r"\s+", " ", " ".join([p.get_text() for p in doc])).strip()
    prompt = (
        "Resume este texto en 3 escenas cortas y muy expresivas para un estudiante. "
        "Devuelve SOLO un JSON con una lista llamada escenas. Cada objeto tendra: "
        "frase (con signos de exclamacion para entonacion expresiva), "
        "prompt_imagen (descripcion en ingles estilo ilustracion infantil colorida de la escena), y "
        "svg_animado (codigo svg completo de 220x90px con animaciones suaves acordes a la escena). "
        f"Texto: {texto[:3500]}"
    )
    chat = cliente_ia.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_object"}
    )
    datos_ia = json.loads(chat.choices[0].message.content)
    escenas = datos_ia.get("escenas", [])

    for esc in escenas:
        esc["imagen_ia"] = generar_imagen_ia(esc.get("prompt_imagen", "colorful educational illustration"))

    doc_nlp = nlp(texto[:15000])
    verbos = sorted(list({
        t.lemma_.lower() for t in doc_nlp
        if t.pos_ == "VERB" and t.lemma_.lower().endswith(("ar", "er", "ir")) and len(t.lemma_) > 3
    }))
    return {"escenas": escenas, "verbos_disponibles": verbos}


@app.post("/generar-entrenamiento/")
async def generar_entrenamiento(datos: SolicitudEntrenamiento):
    seleccion = random.sample(datos.verbos, min(datos.cantidad, len(datos.verbos)))
    entrenamiento = []

    for verbo in seleccion:
        silabas = dic_silabas.inserted(verbo).split("-")
        prompt_picto = (
            f"Simple clean educational pictogram icon representing the action verb '{verbo}', "
            "high contrast flat vector illustration on pure white background, minimalist, no text"
        )
        img_picto = generar_imagen_ia(prompt_picto)
        entrenamiento.append({
            "palabra": verbo,
            "silabas": silabas,
            "pictograma_ia": img_picto
        })
    return {"entrenamiento": entrenamiento}                                                  
