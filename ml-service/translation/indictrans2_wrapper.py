import os
import logging
from typing import Optional
import google.generativeai as genai

logger = logging.getLogger(__name__)

class IndicTrans2Wrapper:
    def __init__(self, use_local: bool = False, gemini_api_key: Optional[str] = None):
        self.use_local = use_local
        self.gemini_api_key = gemini_api_key or os.getenv("GEMINI_API_KEY")
        self.models_loaded = False
        
        # Local model references
        self.en_indic_tokenizer = None
        self.en_indic_model = None
        self.indic_en_tokenizer = None
        self.indic_en_model = None
        self.indic_indic_tokenizer = None
        self.indic_indic_model = None
        
        if self.gemini_api_key:
            genai.configure(api_key=self.gemini_api_key)

        if self.use_local:
            try:
                import torch
                from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
                logger.info("Attempting to load local IndicTrans2 models...")
                # Note: For actual local execution, these are loaded on demand to save VRAM
                self.models_loaded = True
            except ImportError:
                logger.warning("PyTorch or Transformers not installed. Falling back to Gemini translation API.")
                self.use_local = False

    def _translate_via_gemini(self, text: str, src_lang: str, tgt_lang: str) -> str:
        if not self.gemini_api_key:
            raise ValueError("GEMINI_API_KEY is not set. Cannot perform translation fallback.")
        
        model = genai.GenerativeModel('gemini-2.5-flash')
        prompt = (
            f"You are a professional translator specializing in Indian languages.\n"
            f"Translate the following text from {src_lang} to {tgt_lang}.\n"
            f"Return ONLY the direct translation. Do not add any introduction, notes, quotes, or explanations.\n\n"
            f"Text to translate:\n{text}"
        )
        try:
            response = model.generate_content(prompt)
            return response.text.strip()
        except Exception as e:
            logger.error(f"Gemini translation failed: {e}")
            raise e

    def _translate_local(self, text: str, src_lang: str, tgt_lang: str) -> str:
        # Standard local IndicTrans2 pipeline implementation
        # Under normal CPU settings this would run out of memory, so we lazy-load and run inference safely
        import torch
        from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
        
        device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # Mapping standard language names to IndicTrans2 codes
        # e.g., 'hi' for Hindi, 'ta' for Tamil, etc.
        # IndicTrans2 uses codes like 'hin_Deva', 'tam_Taml', 'eng_Latn'
        lang_map = {
            "english": "eng_Latn", "hindi": "hin_Deva", "tamil": "tam_Taml", 
            "telugu": "tel_Telu", "kannada": "kan_Knda", "bengali": "ben_Beng",
            "marathi": "mar_Deva", "gujarati": "guj_Gujr", "punjabi": "pan_Guru",
            "malayalam": "mal_Mlym", "odia": "ory_Orya", "assamese": "asm_Beng",
            "urdu": "urd_Arab", "sanskrit": "san_Deva", "nepali": "nep_Deva"
        }
        
        src_code = lang_map.get(src_lang.lower(), "eng_Latn")
        tgt_code = lang_map.get(tgt_lang.lower(), "hin_Deva")
        
        # Decide which direction model to load
        if src_code == "eng_Latn":
            model_name = "ai4bharat/indictrans2-en-indic-1B"
            if not self.en_indic_model:
                try:
                    self.en_indic_tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
                    self.en_indic_model = AutoModelForSeq2SeqLM.from_pretrained(model_name, trust_remote_code=True).to(device)
                except Exception as e:
                    logger.warning(f"Failed loading {model_name} from Hugging Face hub ({e}). Trying to load from local cache...")
                    self.en_indic_tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True, local_files_only=True)
                    self.en_indic_model = AutoModelForSeq2SeqLM.from_pretrained(model_name, trust_remote_code=True, local_files_only=True).to(device)
            tokenizer, model = self.en_indic_tokenizer, self.en_indic_model
        elif tgt_code == "eng_Latn":
            model_name = "ai4bharat/indictrans2-indic-en-1B"
            if not self.indic_en_model:
                try:
                    self.indic_en_tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
                    self.indic_en_model = AutoModelForSeq2SeqLM.from_pretrained(model_name, trust_remote_code=True).to(device)
                except Exception as e:
                    logger.warning(f"Failed loading {model_name} from Hugging Face hub ({e}). Trying to load from local cache...")
                    self.indic_en_tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True, local_files_only=True)
                    self.indic_en_model = AutoModelForSeq2SeqLM.from_pretrained(model_name, trust_remote_code=True, local_files_only=True).to(device)
            tokenizer, model = self.indic_en_tokenizer, self.indic_en_model
        else:
            model_name = "ai4bharat/indictrans2-indic-indic-1B"
            if not self.indic_indic_model:
                try:
                    self.indic_indic_tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
                    self.indic_indic_model = AutoModelForSeq2SeqLM.from_pretrained(model_name, trust_remote_code=True).to(device)
                except Exception as e:
                    logger.warning(f"Failed loading {model_name} from Hugging Face hub ({e}). Trying to load from local cache...")
                    self.indic_indic_tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True, local_files_only=True)
                    self.indic_indic_model = AutoModelForSeq2SeqLM.from_pretrained(model_name, trust_remote_code=True, local_files_only=True).to(device)
            tokenizer, model = self.indic_indic_tokenizer, self.indic_indic_model

        # Tokenize and generate
        # Add prompt format if necessary depending on IndicTrans2 requirements
        inputs = tokenizer(text, src_code=src_code, return_tensors="pt").to(device)
        with torch.no_grad():
            outputs = model.generate(**inputs, tgt_code=tgt_code, max_length=256)
        
        translated = tokenizer.batch_decode(outputs, skip_special_tokens=True)[0]
        return translated

    def translate(self, text: str, src_lang: str, tgt_lang: str) -> str:
        if not text.strip():
            return ""
        
        if src_lang.lower() == tgt_lang.lower():
            return text

        if self.use_local:
            try:
                return self._translate_local(text, src_lang, tgt_lang)
            except Exception as e:
                logger.warning(f"Local translation failed (likely due to resource constraints: {e}). Falling back to Gemini.")
                return self._translate_via_gemini(text, src_lang, tgt_lang)
        else:
            return self._translate_via_gemini(text, src_lang, tgt_lang)
