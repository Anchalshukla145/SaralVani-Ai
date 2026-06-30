require("dotenv").config();
const express = require("express");
const cors = require("cors");
const multer = require("multer");
const axios = require("axios");
const admin = require("firebase-admin");

const app = express();
const PORT = process.env.PORT || 5000;
const ML_SERVICE_URL = process.env.ML_SERVICE_URL || "http://localhost:8000";

app.use(cors());
app.use(express.json());

// Initialize Firebase Admin (with optional fallback if credentials are not present)
let firebaseApp = null;
try {
  if (process.env.FIREBASE_SERVICE_ACCOUNT_KEY) {
    const serviceAccount = JSON.parse(process.env.FIREBASE_SERVICE_ACCOUNT_KEY);
    firebaseApp = admin.initializeApp({
      credential: admin.credential.cert(serviceAccount),
      databaseURL: process.env.FIREBASE_DATABASE_URL,
      storageBucket: process.env.FIREBASE_STORAGE_BUCKET
    });
    console.log("Firebase Admin SDK initialized successfully.");
  } else {
    console.warn("WARNING: FIREBASE_SERVICE_ACCOUNT_KEY is missing from environment. Firestore/Storage calls will use mock implementations.");
  }
} catch (error) {
  console.error("Failed to initialize Firebase Admin SDK:", error.message);
}

// Multer Config for memory storage
const upload = multer({ storage: multer.memoryStorage() });

// Optional Middleware for Firebase JWT validation
async function checkAuth(req, res, next) {
  if (!firebaseApp) {
    // If Firebase is not configured, bypass auth check for easy local development
    return next();
  }
  
  const authHeader = req.headers.authorization;
  if (!authHeader || !authHeader.startsWith("Bearer ")) {
    return res.status(401).json({ error: "Unauthorized. Missing Token." });
  }
  
  const token = authHeader.split("Bearer ")[1];
  try {
    const decodedToken = await admin.auth().verifyIdToken(token);
    req.user = decodedToken;
    next();
  } catch (error) {
    console.error("Token verification failed:", error);
    res.status(403).json({ error: "Invalid Token" });
  }
}

// Translate proxy route
app.post("/api/translate", checkAuth, async (req, res) => {
  const { text, src_lang, tgt_lang, use_local } = req.body;
  try {
    const response = await axios.post(`${ML_SERVICE_URL}/translate`, 
      { text, src_lang, tgt_lang, use_local },
      { headers: req.headers.authorization ? { Authorization: req.headers.authorization } : {} }
    );
    res.json(response.data);
  } catch (error) {
    console.error("Translation proxy error:", error.message);
    res.status(500).json({ error: "Translation microservice error" });
  }
});

// RAG Upload proxy route
app.post("/api/rag/upload", checkAuth, upload.single("file"), async (req, res) => {
  if (!req.file) {
    return res.status(400).json({ error: "No file uploaded" });
  }
  
  try {
    const formData = new FormData();
    const blob = new Blob([req.file.buffer], { type: req.file.mimetype });
    formData.append("file", blob, req.file.originalname);
    
    const response = await axios.post(`${ML_SERVICE_URL}/rag/upload`, formData, {
      headers: { 
        "Content-Type": "multipart/form-data",
        ...(req.headers.authorization ? { Authorization: req.headers.authorization } : {})
      }
    });
    
    // Optional: Save file metadata to Firebase Firestore
    if (firebaseApp) {
      const db = admin.firestore();
      await db.collection("uploads").add({
        filename: req.file.originalname,
        size: req.file.size,
        timestamp: admin.firestore.FieldValue.serverTimestamp(),
        userId: req.user ? req.user.uid : "anonymous"
      });
    }

    res.json(response.data);
  } catch (error) {
    console.error("RAG upload proxy error:", error.message);
    res.status(500).json({ error: "RAG upload microservice error" });
  }
});

// RAG Query proxy route
app.post("/api/rag/query", checkAuth, async (req, res) => {
  const { query, top_k, history } = req.body;
  try {
    const response = await axios.post(`${ML_SERVICE_URL}/rag/query`, 
      { query, top_k, history },
      { headers: req.headers.authorization ? { Authorization: req.headers.authorization } : {} }
    );
    res.json(response.data);
  } catch (error) {
    console.error("RAG query proxy error:", error.message);
    res.status(500).json({ error: "RAG query microservice error" });
  }
});

// OCR proxy route
app.post("/api/ocr", checkAuth, upload.single("file"), async (req, res) => {
  if (!req.file) {
    return res.status(400).json({ error: "No file uploaded" });
  }
  try {
    const formData = new FormData();
    const blob = new Blob([req.file.buffer], { type: req.file.mimetype });
    formData.append("file", blob, req.file.originalname);
    
    const response = await axios.post(`${ML_SERVICE_URL}/ocr`, formData, {
      headers: { 
        "Content-Type": "multipart/form-data",
        ...(req.headers.authorization ? { Authorization: req.headers.authorization } : {})
      }
    });
    res.json(response.data);
  } catch (error) {
    console.error("OCR proxy error:", error.message);
    res.status(500).json({ error: "OCR microservice error" });
  }
});

// Speech STT proxy route
app.post("/api/speech/stt", checkAuth, upload.single("file"), async (req, res) => {
  if (!req.file) {
    return res.status(400).json({ error: "No audio file uploaded" });
  }
  try {
    const formData = new FormData();
    const blob = new Blob([req.file.buffer], { type: req.file.mimetype });
    formData.append("file", blob, req.file.originalname);
    
    const response = await axios.post(`${ML_SERVICE_URL}/speech/stt`, formData, {
      headers: { 
        "Content-Type": "multipart/form-data",
        ...(req.headers.authorization ? { Authorization: req.headers.authorization } : {})
      }
    });
    res.json(response.data);
  } catch (error) {
    console.error("STT proxy error:", error.message);
    res.status(500).json({ error: "STT microservice error" });
  }
});

// Speech TTS proxy route
app.post("/api/speech/tts", checkAuth, async (req, res) => {
  const { text, lang } = req.body;
  try {
    const response = await axios.post(`${ML_SERVICE_URL}/speech/tts`, 
      `text=${encodeURIComponent(text)}&lang=${encodeURIComponent(lang)}`, 
      {
        headers: { 
          "Content-Type": "application/x-www-form-urlencoded",
          ...(req.headers.authorization ? { Authorization: req.headers.authorization } : {})
        },
        responseType: "arraybuffer"
      }
    );
    res.set("Content-Type", "audio/mp3");
    res.send(response.data);
  } catch (error) {
    console.error("TTS proxy error:", error.message);
    res.status(500).json({ error: "TTS microservice error" });
  }
});

// Health check
app.get("/health", (req, res) => {
  res.json({ status: "ok", service: "SaralVani Express Backend" });
});

app.listen(PORT, () => {
  console.log(`Backend server running on http://localhost:${PORT}`);
});
