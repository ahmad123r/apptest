from fastapi import FastAPI, HTTPException, UploadFile, File, Form, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import List, Optional, Literal, Any
from contextlib import asynccontextmanager
import httpx
import base64
import json
import os
import shutil
import tempfile
import torch

from OCR import (
    send_to_qwenvl, clean_markdown_json_block, document_type_check_prompt, ocr_prompt_map
)

# ============== MODEL PATHS ==============
XHOSA_MODEL_PATH = os.getenv("XHOSA_MODEL_PATH", r"D:\Translator\xhosa\xhosa_trained_model")
SWAHILI_MODEL_PATH = os.getenv("SWAHILI_MODEL_PATH", r"D:\Translator\swahili\Swahili_model")

# ============== GLOBAL MODEL VARIABLES ==============
# Xhosa Translation Model
xhosa_model = None
xhosa_tokenizer = None

# Swahili Translation Model
swahili_model = None
swahili_tokenizer = None

# Emotion Detection Model
emotion_model = None


# ============== MODEL LOADING FUNCTIONS ==============
def load_xhosa_model():
    global xhosa_model, xhosa_tokenizer
    from unsloth import FastLanguageModel
    
    print(f"Loading Xhosa model from: {XHOSA_MODEL_PATH}")
    xhosa_model, xhosa_tokenizer = FastLanguageModel.from_pretrained(
        model_name=XHOSA_MODEL_PATH,
        max_seq_length=2048,
        load_in_4bit=True,
        dtype=None,
    )
    FastLanguageModel.for_inference(xhosa_model)
    print("Xhosa model loaded successfully!")


def load_swahili_model():
    global swahili_model, swahili_tokenizer
    from unsloth import FastLanguageModel
    
    print(f"Loading Swahili model from: {SWAHILI_MODEL_PATH}")
    swahili_model, swahili_tokenizer = FastLanguageModel.from_pretrained(
        model_name=SWAHILI_MODEL_PATH,
        max_seq_length=2048,
        load_in_4bit=True,
        dtype=None,
    )
    FastLanguageModel.for_inference(swahili_model)
    print("Swahili model loaded successfully!")


def load_emotion_model():
    global emotion_model
    from funasr import AutoModel
    
    print("Loading emotion2vec model...")
    emotion_model = AutoModel(
        model="iic/emotion2vec_plus_large",
        hub="hf",
    )
    print("Emotion model loaded successfully!")


# ============== LIFESPAN (STARTUP/SHUTDOWN) ==============
@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load all models on startup
    print("=" * 50)
    print("LOADING ALL MODELS...")
    print("=" * 50)
    
    load_xhosa_model()
    load_swahili_model()
    load_emotion_model()
    
    print("=" * 50)
    print("ALL MODELS LOADED SUCCESSFULLY!")
    print("=" * 50)
    
    yield
    
    # Cleanup on shutdown
    global xhosa_model, xhosa_tokenizer, swahili_model, swahili_tokenizer, emotion_model
    del xhosa_model, xhosa_tokenizer
    del swahili_model, swahili_tokenizer
    del emotion_model
    torch.cuda.empty_cache()
    print("All models unloaded and CUDA cache cleared.")


# ============== FASTAPI APP ==============
app = FastAPI(
    title="Unified AI Services API",
    description="API for translation, OCR, embeddings, emotion detection, and text generation",
    lifespan=lifespan
)

# Configure CORS origins
origins = [
    "https://quickshifts-dev.powerappsportals.com",
    # add other allowed origins here or use "*" to allow all origins
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============== PYDANTIC MODELS ==============

# --- Text Generation Models ---
class Message(BaseModel):
    role: str
    content: str

class PromptRequest(BaseModel):
    messages: List[Message]
    temperature: Optional[float] = 0.7
    top_p: Optional[float] = 0.9
    max_tokens: Optional[int] = 3000
    stop: Optional[List[str]] = None

# --- Embedding Models ---
class EmbedRequest(BaseModel):
    texts: List[str]

# --- Translation Models ---
class XhosaTranslationRequest(BaseModel):
    text: str
    source_lang: Literal["english", "xhosa"]
    target_lang: Literal["english", "xhosa"]
    max_new_tokens: Optional[int] = 128
    temperature: Optional[float] = 0.1

class SwahiliTranslationRequest(BaseModel):
    text: str
    source_lang: Literal["english", "swahili"]
    target_lang: Literal["english", "swahili"]
    max_new_tokens: Optional[int] = 128
    temperature: Optional[float] = 0.1

class TranslationResponse(BaseModel):
    original_text: str
    translated_text: str
    source_lang: str
    target_lang: str

# --- Emotion Detection Models ---
class EmotionResponse(BaseModel):
    filename: str
    emotions: Any


# ============== TRANSLATION HELPER FUNCTIONS ==============
def translate_xhosa(text, source_lang, target_lang, max_new_tokens=128, temperature=0.1):
    instruction = f"Translate the following text from {source_lang} to {target_lang}:"
    content = f"{instruction}\n\n{text}"
    
    messages = [{"role": "user", "content": content}]
    prompt = xhosa_tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    
    inputs = xhosa_tokenizer(prompt, return_tensors="pt").to(xhosa_model.device)
    
    with torch.no_grad():
        outputs = xhosa_model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=0.8,
            top_k=20,
            do_sample=True,
            pad_token_id=xhosa_tokenizer.eos_token_id,
        )
    
    input_length = inputs["input_ids"].shape[1]
    result = xhosa_tokenizer.decode(outputs[0][input_length:], skip_special_tokens=True)
    return result.strip()


def translate_swahili(text, source_lang, target_lang, max_new_tokens=128, temperature=0.1):
    instruction = f"Translate the following text from {source_lang} to {target_lang}:"
    content = f"{instruction}\n\n{text}"
    
    messages = [{"role": "user", "content": content}]
    prompt = swahili_tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    
    inputs = swahili_tokenizer(prompt, return_tensors="pt").to(swahili_model.device)
    
    with torch.no_grad():
        outputs = swahili_model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=0.8,
            top_k=20,
            do_sample=True,
            pad_token_id=swahili_tokenizer.eos_token_id,
        )
    
    input_length = inputs["input_ids"].shape[1]
    result = swahili_tokenizer.decode(outputs[0][input_length:], skip_special_tokens=True)
    return result.strip()


# ============== HEALTH CHECK ENDPOINT ==============
@app.get("/health")
async def health():
    return {
        "status": "healthy",
        "models": {
            "xhosa_translator": xhosa_model is not None,
            "swahili_translator": swahili_model is not None,
            "emotion_detector": emotion_model is not None,
        }
    }


# ============== QWEN TEXT GENERATION ENDPOINT ==============
@app.post("/generate")
async def generate(req: PromptRequest):
    prompt = ""
    for msg in req.messages:
        prompt += f"{msg.role}: {msg.content}\n"
    prompt += "assistant:"

    payload = {
        "model": "qwen3:8b",
        "prompt": prompt,
        "stream": False,
        "temperature": req.temperature,
        "top_p": req.top_p,
        "max_tokens": req.max_tokens,
    }

    if req.stop:
        payload["stop"] = req.stop

    async with httpx.AsyncClient(timeout=300.0) as client:
        response = await client.post("http://localhost:11434/api/generate", json=payload)

        print("RAW RESPONSE:", response.text)

        try:
            result = response.json()
        except Exception:
            return {"error": "Invalid JSON response from model API", "details": response.text}

    return {
        "response": result.get("response", "No response key found in model output")
    }


# ============== QWEN VISION ENDPOINT ==============
@app.post("/vision-generate")
async def vision_generate(
    prompt: str = Form(...),
    image: Optional[UploadFile] = File(None)
):
    if image:
        image_bytes = await image.read()
        image_info = f"Received image: {image.filename}"
    else:
        image_bytes = None
        image_info = "No image provided."

    payload = {
        "model": "qwen2.5vl:7b",
        "prompt": prompt,
        "stream": False,
    }

    if image_bytes:
        payload["images"] = [base64.b64encode(image_bytes).decode("utf-8")]

    async with httpx.AsyncClient(timeout=300.0) as client:
        response = await client.post("http://localhost:11435/api/generate", json=payload)
        result = response.json()

    return {
        "response": result.get("response", "No response key found."),
        "info": image_info
    }


# ============== OCR EXTRACTION ENDPOINT ==============
@app.post("/extract")
async def extract_document_data(file: UploadFile = File(...)):
    try:
        image_bytes = await file.read()
        encoded_image = base64.b64encode(image_bytes).decode("utf-8")
        
        # Step 1: Detect document type
        response1 = send_to_qwenvl(document_type_check_prompt, encoded_image)
        raw_inner_json = response1.json().get("response", "{}")
        cleaned_type_string = clean_markdown_json_block(raw_inner_json)
        parsed_response = json.loads(cleaned_type_string)
        document_type = parsed_response.get("type_of_document", "Unknown")
        
        if document_type not in ocr_prompt_map:
            raise HTTPException(
                status_code=400,
                detail={"error": "Unsupported document type", "document_type": document_type}
            )
        
        # Step 2: Extract OCR fields
        selected_prompt = ocr_prompt_map[document_type]
        final_response = send_to_qwenvl(selected_prompt, encoded_image)
        final_raw_json = final_response.json().get("response", "{}")
        cleaned_final_json = clean_markdown_json_block(final_raw_json)
        
        try:
            final_data = json.loads(cleaned_final_json)
        except json.JSONDecodeError:
            raise HTTPException(
                status_code=500,
                detail={"error": "Failed to parse OCR response", "raw_response": cleaned_final_json}
            )
        
        return JSONResponse(content=final_data)
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail={"error": "Internal server error", "message": str(e)}
        )


# ============== DEEPSEEK ENDPOINT ==============
@app.post("/deepseek/generate")
async def generate_deepseek(req: PromptRequest):
    prompt = ""
    for msg in req.messages:
        prompt += f"{msg.role}: {msg.content}\n"
    prompt += "assistant:"

    payload = {
        "model": "deepseek-r1:8b",
        "prompt": prompt,
        "stream": False,
        "temperature": req.temperature,
        "top_p": req.top_p,
        "max_tokens": req.max_tokens,
    }

    if req.stop:
        payload["stop"] = req.stop

    try:
        async with httpx.AsyncClient(timeout=300.0) as client:
            response = await client.post("http://localhost:11436/api/generate", json=payload)
            result = response.json()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Model error: {e}")

    return {"response": result.get("response", "No response")}


# ============== EMBEDDINGS ENDPOINT ==============
@app.post("/embed")
async def get_embeddings(data: EmbedRequest, size: int = Query(default=None, ge=1)):
    try:
        embeddings = []

        async with httpx.AsyncClient(timeout=300.0) as client:
            for text in data.texts:
                response = await client.post(
                    "http://localhost:11434/api/embeddings",
                    json={"model": "bge-m3", "prompt": text}
                )
                result = response.json()
                if "embedding" in result:
                    embeddings.append(result["embedding"])
                else:
                    raise HTTPException(status_code=500, detail="Invalid response from Ollama API")

        if size is not None:
            embeddings = [emb[:size] for emb in embeddings]

        return {
            "count": len(embeddings),
            "dimension": len(embeddings[0]) if embeddings else 0,
            "embeddings": embeddings
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ============== XHOSA TRANSLATION ENDPOINT ==============
@app.post("/translate/xhosa", response_model=TranslationResponse)
async def translate_xhosa_text(req: XhosaTranslationRequest):
    if req.source_lang == req.target_lang:
        raise HTTPException(400, "Source and target languages must be different")
    
    result = translate_xhosa(
        req.text,
        req.source_lang.capitalize(),
        req.target_lang.capitalize(),
        req.max_new_tokens,
        req.temperature
    )
    
    return TranslationResponse(
        original_text=req.text,
        translated_text=result,
        source_lang=req.source_lang,
        target_lang=req.target_lang
    )


# ============== SWAHILI TRANSLATION ENDPOINT ==============
@app.post("/translate/swahili", response_model=TranslationResponse)
async def translate_swahili_text(req: SwahiliTranslationRequest):
    if req.source_lang == req.target_lang:
        raise HTTPException(400, "Source and target languages must be different")
    
    result = translate_swahili(
        req.text,
        req.source_lang.capitalize(),
        req.target_lang.capitalize(),
        req.max_new_tokens,
        req.temperature
    )
    
    return TranslationResponse(
        original_text=req.text,
        translated_text=result,
        source_lang=req.source_lang,
        target_lang=req.target_lang
    )


# ============== EMOTION DETECTION ENDPOINT ==============
@app.post("/detect-emotion", response_model=EmotionResponse)
async def detect_emotion(file: UploadFile = File(...)):
    allowed_types = [".wav", ".mp3", ".flac", ".m4a", ".ogg"]
    file_ext = os.path.splitext(file.filename)[1].lower()
    
    if file_ext not in allowed_types:
        raise HTTPException(400, f"File type not supported. Use: {allowed_types}")
    
    with tempfile.NamedTemporaryFile(delete=False, suffix=file_ext) as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = tmp.name
    
    try:
        result = emotion_model.generate(
            tmp_path,
            output_dir="./outputs",
            granularity="utterance",
            extract_embedding=False
        )
        
        return EmotionResponse(
            filename=file.filename,
            emotions=result
        )
    finally:
        os.unlink(tmp_path)


# ============== MAIN ==============
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)