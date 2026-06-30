import os
import logging
import fitz  # PyMuPDF
from typing import List, Dict, Any, Optional
import numpy as np
import google.generativeai as genai

logger = logging.getLogger(__name__)

class RAGPipeline:
    def __init__(self, gemini_api_key: Optional[str] = None):
        self.gemini_api_key = gemini_api_key or os.getenv("GEMINI_API_KEY")
        self.embed_model = None
        self.index = None
        self.chunks = []
        self.history = []  # Conversational history memory
        
        if self.gemini_api_key:
            genai.configure(api_key=self.gemini_api_key)
            
        # Initialize sentence-transformers on demand or use a fallback
        self._init_embeddings()

    def _init_embeddings(self):
        try:
            from sentence_transformers import SentenceTransformer
            # BAAI/bge-m3 is a state-of-the-art multilingual model
            self.embed_model = SentenceTransformer("BAAI/bge-m3")
            logger.info("BAAI/bge-m3 embeddings initialized successfully.")
        except Exception as e:
            logger.warning(f"Could not initialize BGE-M3 model locally: {e}. Will use Gemini Embeddings.")
            self.embed_model = None

    def _get_embedding(self, text: str) -> np.ndarray:
        if self.embed_model:
            # Local BGE-M3
            return self.embed_model.encode([text])[0]
        else:
            # Fallback to Gemini Embeddings
            if not self.gemini_api_key:
                raise ValueError("No embedding mechanism available. Please provide GEMINI_API_KEY.")
            # Use text-embedding-004 or similar
            result = genai.embed_content(
                model="models/text-embedding-004",
                content=text,
                task_type="retrieval_document"
            )
            return np.array(result['embedding'], dtype=np.float32)

    def _extract_text_via_ocr(self, pdf_path: str) -> str:
        import easyocr
        from PIL import Image
        import io
        import numpy as np
        
        logger.info("Running local EasyOCR on PDF pages...")
        reader = easyocr.Reader(['en', 'hi'])
        doc = fitz.open(pdf_path)
        text = ""
        for page in doc:
            pix = page.get_pixmap()
            img_data = pix.tobytes("png")
            img = Image.open(io.BytesIO(img_data))
            img_np = np.array(img)
            results = reader.readtext(img_np)
            text += " ".join([res[1] for res in results]) + "\n"
        doc.close()
        return text

    def extract_text_from_pdf(self, pdf_path: str) -> str:
        try:
            doc = fitz.open(pdf_path)
            text = ""
            for page in doc:
                text += page.get_text()
            doc.close()
            
            # Check if extracted text is empty (scanned PDF)
            if not text.strip():
                logger.info("Extracted text is empty. Attempting local EasyOCR extraction.")
                try:
                    ocr_text = self._extract_text_via_ocr(pdf_path)
                    if ocr_text.strip():
                        logger.info("Successfully extracted text using local EasyOCR.")
                        return ocr_text
                except Exception as ocr_err:
                    logger.warning(f"Local EasyOCR extraction failed: {ocr_err}")
                
                if self.gemini_api_key:
                    logger.info("Attempting Gemini OCR fallback.")
                    uploaded_file = genai.upload_file(path=pdf_path)
                    model = genai.GenerativeModel('gemini-2.5-flash')
                    response = model.generate_content([
                        "Extract and transcribe all text from this PDF document exactly in its original language. "
                        "Do not summarize, do not translate, just output the raw extracted text.",
                        uploaded_file
                    ])
                    ocr_text = response.text.strip()
                    try:
                        genai.delete_file(uploaded_file.name)
                    except Exception as e:
                        logger.warning(f"Failed to delete temp file from Gemini: {e}")
                    
                    if ocr_text:
                        logger.info("Successfully extracted text using Gemini OCR fallback.")
                        return ocr_text
            return text
        except Exception as e:
            logger.error(f"Error in extract_text_from_pdf: {e}")
            try:
                ocr_text = self._extract_text_via_ocr(pdf_path)
                if ocr_text.strip():
                    return ocr_text
            except Exception:
                pass
            if self.gemini_api_key:
                try:
                    logger.info("Attempting Gemini OCR fallback due to exception.")
                    uploaded_file = genai.upload_file(path=pdf_path)
                    model = genai.GenerativeModel('gemini-2.5-flash')
                    response = model.generate_content([
                        "Extract and transcribe all text from this PDF document exactly in its original language. "
                        "Do not summarize, do not translate, just output the raw extracted text.",
                        uploaded_file
                    ])
                    ocr_text = response.text.strip()
                    try:
                        genai.delete_file(uploaded_file.name)
                    except Exception:
                        pass
                    if ocr_text:
                        return ocr_text
                except Exception as ex:
                    logger.error(f"Gemini OCR fallback failed: {ex}")
            raise e

    def chunk_text(self, text: str, chunk_size: int = 500, chunk_overlap: int = 50) -> List[str]:
        words = text.split()
        chunks = []
        for i in range(0, len(words), chunk_size - chunk_overlap):
            chunk = " ".join(words[i:i + chunk_size])
            if chunk.strip():
                chunks.append(chunk)
        return chunks

    def build_index(self, pdf_path: str):
        import faiss
        
        # 1. Extract text and chunk
        text = self.extract_text_from_pdf(pdf_path)
        self.chunks = self.chunk_text(text)
        self.history = []  # Reset conversation history on new document upload
        
        if not self.chunks:
            logger.warning("No text chunks created from PDF.")
            return
        
        # 2. Embed chunks
        embeddings = []
        for chunk in self.chunks:
            emb = self._get_embedding(chunk)
            embeddings.append(emb)
            
        embeddings_matrix = np.array(embeddings).astype('float32')
        dimension = embeddings_matrix.shape[1]
        
        # 3. Create FAISS Index
        self.index = faiss.IndexFlatL2(dimension)
        self.index.add(embeddings_matrix)
        logger.info(f"FAISS index built with {len(self.chunks)} chunks.")

    def query(self, user_query: str, top_k: int = 3, history: Optional[List[Dict[str, str]]] = None) -> Dict[str, Any]:
        if not self.index or not self.chunks:
            return {"answer": "No document is currently uploaded and indexed.", "sources": []}
            
        # Parse active history (stateless preferred, fallback to instance history)
        active_history = history if history is not None else self.history
        parsed_history = []
        if active_history:
            for turn in active_history:
                if isinstance(turn, dict):
                    user_msg = turn.get("user") or turn.get("user_query")
                    bot_msg = turn.get("bot") or turn.get("assistant") or turn.get("answer")
                    if user_msg and bot_msg:
                        parsed_history.append({"user": user_msg, "bot": bot_msg})

        # 1. Query Rewriting (if history exists and we have a Gemini API key)
        standalone_query = user_query
        if parsed_history and self.gemini_api_key:
            try:
                model = genai.GenerativeModel('gemini-2.5-flash')
                history_text = "\n".join([f"User: {h['user']}\nAssistant: {h['bot']}" for h in parsed_history])
                rewrite_prompt = (
                    f"Given the following chat history and a follow-up question, rewrite the follow-up question "
                    f"to be a standalone question containing all necessary context to query a document search index.\n"
                    f"Do not answer the question, just return the rewritten question.\n\n"
                    f"Chat History:\n{history_text}\n\n"
                    f"Follow-up Question: {user_query}\n\n"
                    f"Standalone Question:"
                )
                response = model.generate_content(rewrite_prompt)
                rewritten = response.text.strip()
                if rewritten:
                    standalone_query = rewritten
                    logger.info(f"Rewrote query '{user_query}' to '{standalone_query}'")
            except Exception as e:
                logger.warning(f"Failed to rewrite query: {e}")

        # 2. Embed query
        query_emb = self._get_embedding(standalone_query).astype('float32').reshape(1, -1)
        
        # 3. Search FAISS index
        distances, indices = self.index.search(query_emb, top_k)
        
        retrieved_chunks = []
        sources = []
        for i, idx in enumerate(indices[0]):
            if idx != -1 and idx < len(self.chunks):
                retrieved_chunks.append(self.chunks[idx])
                sources.append({
                    "chunk_id": int(idx),
                    "text": self.chunks[idx][:200] + "...",
                    "distance": float(distances[0][i])
                })
                
        # 4. Ask LLM with context and history
        context = "\n---\n".join(retrieved_chunks)
        history_context = ""
        if parsed_history:
            history_context = "Chat History:\n" + "\n".join([f"User: {h['user']}\nAssistant: {h['bot']}" for h in parsed_history]) + "\n\n"

        prompt = (
            f"You are SaralVani AI, a multilingual conversational assistant.\n"
            f"Your task is to answer user queries using the provided Document Context and Conversation History.\n\n"
            f"Guidelines:\n"
            f"1. If the user asks to translate, summarize, explain, or rewrite the document or retrieved chunks (or parts of it), "
            f"proceed to do so directly on the Document Context.\n"
            f"2. If the user asks a question about the document, answer it using the facts in the Document Context.\n"
            f"3. If the context does not seem to contain the answer but the user is asking a general follow-up or asking to translate/summarize the context, "
            f"do NOT say 'I do not have enough information'. Instead, fulfill the user's request (e.g. translate the context, summarize the context, explain the context) "
            f"to the best of your ability.\n"
            f"4. Keep the response natural and conversational.\n\n"
            f"Document Context:\n{context}\n\n"
            f"{history_context}"
            f"User Query (Standalone): {standalone_query}\n"
            f"User Query (Original): {user_query}\n\n"
            f"Answer:"
        )
        
        if not self.gemini_api_key:
            return {
                "answer": "Context retrieved, but Gemini API Key is missing to formulate final answer.",
                "sources": sources
            }
            
        try:
            model = genai.GenerativeModel('gemini-2.5-flash')
            response = model.generate_content(prompt)
            answer = response.text.strip()
            
            # Store turn in history
            self.history.append({"user": user_query, "bot": answer})
            if len(self.history) > 5:
                self.history.pop(0)
                
            return {
                "answer": answer,
                "sources": sources
            }
        except Exception as e:
            logger.error(f"Gemini generation failed: {e}")
            return {
                "answer": f"Error generating answer: {str(e)}",
                "sources": sources
            }
