import os
import shutil
import tempfile
import logging
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Header
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
from typing import Optional, List, Dict, Any
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

from translation.indictrans2_wrapper import IndicTrans2Wrapper
from rag.rag_pipeline import RAGPipeline

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("SaralVani-ML")

app = FastAPI(title="SaralVani AI ML Service")

from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request, exc):
    logger.error(f"Validation error for request body: {exc.body}, errors: {exc.errors()}")
    return JSONResponse(
        status_code=422,
        content={"detail": exc.errors(), "body": str(exc.body)},
    )

# Allow CORS for communication with Backend/Frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables/State
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
translator = IndicTrans2Wrapper(use_local=False, gemini_api_key=GEMINI_API_KEY)
rag_pipeline = RAGPipeline(gemini_api_key=GEMINI_API_KEY)
easyocr_reader = None

def get_api_key(authorization: Optional[str] = None) -> Optional[str]:
    if authorization and authorization.startswith("Bearer "):
        token = authorization.split("Bearer ")[1].strip()
        if token and not token.startswith("mock-") and len(token) > 10:
            return token
    return GEMINI_API_KEY

def get_easyocr_reader():
    global easyocr_reader
    if easyocr_reader is None:
        try:
            import easyocr
            # Load English + Indic languages (Hindi, Tamil, Marathi, etc.)
            # We initialize it dynamically to save startup memory
            easyocr_reader = easyocr.Reader(['en', 'hi', 'ta', 'mr'])
        except Exception as e:
            logger.error(f"Failed to initialize EasyOCR: {e}")
            raise HTTPException(status_code=500, detail="OCR model not loaded.")
    return easyocr_reader

class TranslateRequest(BaseModel):
    text: str
    src_lang: str
    tgt_lang: str
    use_local: Optional[bool] = False

@app.post("/translate")
async def translate(req: TranslateRequest, authorization: Optional[str] = Header(None)):
    try:
        logger.info(f"Translation request: src={req.src_lang}, tgt={req.tgt_lang}, use_local={req.use_local}")
        api_key = get_api_key(authorization)
        translator.gemini_api_key = api_key
        translator.use_local = req.use_local
        import google.generativeai as genai
        if api_key:
            genai.configure(api_key=api_key)
        translated_text = translator.translate(req.text, req.src_lang, req.tgt_lang)
        return {"translated_text": translated_text}
    except Exception as e:
        logger.error(f"Translation error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/rag/upload")
async def rag_upload(file: UploadFile = File(...), authorization: Optional[str] = Header(None)):
    if not file.filename.endswith('.pdf'):
        raise HTTPException(status_code=400, detail="Only PDF files are supported currently.")
    
    # Save file temporarily
    temp_dir = tempfile.mkdtemp()
    temp_file_path = os.path.join(temp_dir, file.filename)
    
    try:
        api_key = get_api_key(authorization)
        rag_pipeline.gemini_api_key = api_key
        import google.generativeai as genai
        if api_key:
            genai.configure(api_key=api_key)

        with open(temp_file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        # Build index
        rag_pipeline.build_index(temp_file_path)
        return {"status": "success", "chunks_indexed": len(rag_pipeline.chunks)}
    except Exception as e:
        logger.error(f"RAG upload indexing failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)

class QueryRequest(BaseModel):
    query: str
    top_k: Optional[int] = 3
    history: Optional[List[Dict[str, str]]] = None

@app.post("/rag/query")
async def rag_query(req: QueryRequest, authorization: Optional[str] = Header(None)):
    try:
        api_key = get_api_key(authorization)
        rag_pipeline.gemini_api_key = api_key
        import google.generativeai as genai
        if api_key:
            genai.configure(api_key=api_key)
        result = rag_pipeline.query(req.query, req.top_k, history=req.history)
        return result
    except Exception as e:
        logger.error(f"RAG query failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/ocr")
async def ocr(file: UploadFile = File(...)):
    # Save uploaded image to temporary file
    temp_dir = tempfile.mkdtemp()
    temp_file_path = os.path.join(temp_dir, file.filename)
    
    try:
        with open(temp_file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
            
        reader = get_easyocr_reader()
        results = reader.readtext(temp_file_path)
        extracted_text = " ".join([res[1] for res in results])
        
        return {"extracted_text": extracted_text}
    except Exception as e:
        logger.error(f"OCR failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)

@app.post("/speech/stt")
async def speech_to_text(file: UploadFile = File(...), authorization: Optional[str] = Header(None)):
    # Save audio file
    temp_dir = tempfile.mkdtemp()
    temp_file_path = os.path.join(temp_dir, file.filename)
    
    try:
        api_key = get_api_key(authorization)
        if not api_key:
            raise HTTPException(status_code=400, detail="Gemini API Key missing for transcription.")
            
        with open(temp_file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
            
        import google.generativeai as genai
        genai.configure(api_key=api_key)
        # Upload using Files API or pass directly
        uploaded_file = genai.upload_file(path=temp_file_path)
        model = genai.GenerativeModel('gemini-2.5-flash')
        response = model.generate_content(["Please transcribe this audio exactly in its original language, without translation:", uploaded_file])
        
        # Clean up files from API
        genai.delete_file(uploaded_file.name)
        
        return {"transcript": response.text.strip()}
    except Exception as e:
        logger.error(f"Speech-to-text failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)

@app.post("/speech/tts")
async def text_to_speech(text: str = Form(...), lang: str = Form("hi")):
    # Maps common language codes to gTTS supported codes
    # e.g., hindi -> hi, tamil -> ta, telugu -> te, etc.
    lang_map = {
        "hindi": "hi", "tamil": "ta", "telugu": "te", "kannada": "kn",
        "bengali": "bn", "marathi": "mr", "gujarati": "gu", "punjabi": "pa",
        "malayalam": "ml", "english": "en", "hi": "hi", "ta": "ta", "te": "te",
        "kn": "kn", "bn": "bn", "mr": "mr", "gu": "gu", "pa": "pa", "ml": "ml", "en": "en"
    }
    
    tts_lang = lang_map.get(lang.lower(), "hi")
    
    try:
        from gtts import gTTS
        temp_dir = tempfile.mkdtemp()
        temp_audio_path = os.path.join(temp_dir, f"speech_{tts_lang}.mp3")
        
        tts = gTTS(text=text, lang=tts_lang, slow=False)
        tts.save(temp_audio_path)
        
        # We need to return FileResponse and clean up later. 
        # A simple way is to copy it to a persistent temp path or load it.
        # Let's write it to a stable location or load it in memory.
        # FastAPI's FileResponse supports returning file directly.
        persistent_temp = os.path.join(os.getcwd(), f"temp_speech_{tts_lang}.mp3")
        shutil.copy(temp_audio_path, persistent_temp)
        shutil.rmtree(temp_dir, ignore_errors=True)
        
        return FileResponse(persistent_temp, media_type="audio/mp3", filename="speech.mp3")
    except Exception as e:
        logger.error(f"Text-to-speech failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
