import React, { useState, useRef, useEffect } from "react";
import axios from "axios";
import { 
  Languages, 
  MessageSquare, 
  FileText, 
  Settings as SettingsIcon, 
  Volume2, 
  Upload, 
  Send, 
  ArrowRightLeft, 
  FileAudio,
  Cpu, 
  Lock, 
  Check, 
  Loader2,
  Sparkles,
  RefreshCw,
  Image as ImageIcon
} from "lucide-react";

// Server API Endpoint
const API_BASE = "http://localhost:5000/api";

const LANGUAGES = [
  { code: "en", name: "English" },
  { code: "hi", name: "Hindi (हिन्दी)" },
  { code: "ta", name: "Tamil (தமிழ்)" },
  { code: "te", name: "Telugu (తెలుగు)" },
  { code: "kn", name: "Kannada (ಕನ್ನಡ)" },
  { code: "ml", name: "Malayalam (മലയാളം)" },
  { code: "mr", name: "Marathi (मराठी)" },
  { code: "gu", name: "Gujarati (ગુજરાતી)" },
  { code: "bn", name: "Bengali (বাংলা)" },
  { code: "pa", name: "Punjabi (ਪੰਜਾਬੀ)" },
  { code: "or", name: "Odia (ଓଡ଼ିଆ)" },
  { code: "as", name: "Assamese (অসমীয়া)" },
  { code: "ur", name: "Urdu (اردو)" },
  { code: "sa", name: "Sanskrit (संस्कृतम्)" },
  { code: "ne", name: "Nepali (नेपाली)" }
];

export default function App() {
  const [activeTab, setActiveTab] = useState<"translate" | "rag" | "ocr" | "settings">("translate");
  
  // App Settings / State
  const [apiKey, setApiKey] = useState<string>(() => localStorage.getItem("gemini_api_key") || "");
  const [useLocalTranslation, setUseLocalTranslation] = useState<boolean>(() => {
    return localStorage.getItem("use_local_translation") === "true";
  });
  const [ttsSpeed, setTtsSpeed] = useState<number>(1.0);
  const [showInstructions, setShowInstructions] = useState<boolean>(false);
  
  // Translator State
  const [transSrcText, setTransSrcText] = useState("");
  const [transTgtText, setTransTgtText] = useState("");
  const [transSrcLang, setTransSrcLang] = useState("en");
  const [transTgtLang, setTransTgtLang] = useState("hi");
  const [translating, setTranslating] = useState(false);
  const [playingAudio, setPlayingAudio] = useState(false);

  // RAG Assistant State
  const [ragFile, setRagFile] = useState<File | null>(null);
  const [ragUploadStatus, setRagUploadStatus] = useState<"idle" | "uploading" | "success" | "error">("idle");
  const [ragQuery, setRagQuery] = useState("");
  const [ragChat, setRagChat] = useState<Array<{ sender: "user" | "bot"; text: string; sources?: any[] }>>([]);
  const [ragLoading, setRagLoading] = useState(false);
  
  // OCR Digitizer State
  const [ocrFile, setOcrFile] = useState<File | null>(null);
  const [ocrPreview, setOcrPreview] = useState<string | null>(null);
  const [ocrText, setOcrText] = useState("");
  const [ocrStatus, setOcrStatus] = useState<"idle" | "running" | "success" | "error">("idle");
  const [ocrTranslateLang, setOcrTranslateLang] = useState("en");
  const [ocrTranslatedText, setOcrTranslatedText] = useState("");
  const [ocrTranslating, setOcrTranslating] = useState(false);

  // Save API Key to localStorage
  const saveApiKey = (key: string) => {
    setApiKey(key);
    localStorage.setItem("gemini_api_key", key);
  };
  const saveUseLocalTranslation = (val: boolean) => {
    setUseLocalTranslation(val);
    localStorage.setItem("use_local_translation", String(val));
  };

  // Helper for Axios config
  const getHeaders = () => {
    return apiKey ? { headers: { "Authorization": `Bearer ${apiKey}` } } : {};
  };

  // Translation Function
  const handleTranslate = async () => {
    if (!transSrcText.trim()) return;
    setTranslating(true);
    try {
      // Find language names
      const srcName = LANGUAGES.find(l => l.code === transSrcLang)?.name || "English";
      const tgtName = LANGUAGES.find(l => l.code === transTgtLang)?.name || "Hindi";
      
      const res = await axios.post(`${API_BASE}/translate`, {
        text: transSrcText,
        src_lang: srcName.split(" ")[0],
        tgt_lang: tgtName.split(" ")[0],
        use_local: useLocalTranslation
      }, getHeaders());
      
      setTransTgtText(res.data.translated_text);
    } catch (err) {
      console.error(err);
      setTransTgtText("Translation failed. Make sure the ML service and backend are running, and API key is set.");
    } finally {
      setTranslating(false);
    }
  };

  // TTS audio player
  const playTTS = async (text: string, langCode: string) => {
    if (!text.trim()) return;
    setPlayingAudio(true);
    try {
      const res = await axios.post(`${API_BASE}/speech/tts`, {
        text,
        lang: langCode
      }, {
        ...getHeaders(),
        responseType: "blob"
      });
      const audioUrl = URL.createObjectURL(res.data);
      const audio = new Audio(audioUrl);
      audio.play();
      audio.onended = () => setPlayingAudio(false);
    } catch (err) {
      console.error("TTS audio error:", err);
      setPlayingAudio(false);
    }
  };

  // RAG upload
  const handleRagUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setRagFile(file);
    setRagUploadStatus("uploading");
    
    const formData = new FormData();
    formData.append("file", file);
    
    try {
      await axios.post(`${API_BASE}/rag/upload`, formData, {
        headers: {
          ...getHeaders().headers,
          "Content-Type": "multipart/form-data"
        }
      });
      setRagUploadStatus("success");
    } catch (err) {
      console.error(err);
      setRagUploadStatus("error");
    }
  };

  // RAG Send Query
  const handleRagSend = async () => {
    if (!ragQuery.trim()) return;
    const userMsg = ragQuery;
    setRagQuery("");
    setRagChat(prev => [...prev, { sender: "user", text: userMsg }]);
    setRagLoading(true);
    
    // Format chat history for conversational RAG
    const history: Array<{ user: string; bot: string }> = [];
    let currentUserMsg = "";
    for (const msg of ragChat) {
      if (msg.sender === "user") {
        currentUserMsg = msg.text;
      } else if (msg.sender === "bot" && currentUserMsg) {
        history.push({ user: currentUserMsg, bot: msg.text });
        currentUserMsg = "";
      }
    }
    
    try {
      const res = await axios.post(`${API_BASE}/rag/query`, {
        query: userMsg,
        top_k: 3,
        history: history
      }, getHeaders());
      
      setRagChat(prev => [...prev, { 
        sender: "bot", 
        text: res.data.answer,
        sources: res.data.sources 
      }]);
    } catch (err) {
      console.error(err);
      setRagChat(prev => [...prev, { sender: "bot", text: "Failed to query the document. Please ensure it was successfully uploaded." }]);
    } finally {
      setRagLoading(false);
    }
  };

  // OCR Upload / Run
  const handleOcrFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setOcrFile(file);
    setOcrPreview(URL.createObjectURL(file));
    setOcrStatus("idle");
    setOcrText("");
    setOcrTranslatedText("");
  };

  const handleOcrRun = async () => {
    if (!ocrFile) return;
    setOcrStatus("running");
    
    const formData = new FormData();
    formData.append("file", ocrFile);
    
    try {
      const res = await axios.post(`${API_BASE}/ocr`, formData, {
        headers: {
          ...getHeaders().headers,
          "Content-Type": "multipart/form-data"
        }
      });
      setOcrText(res.data.extracted_text);
      setOcrStatus("success");
    } catch (err) {
      console.error(err);
      setOcrStatus("error");
    }
  };

  // OCR Translate
  const handleOcrTranslate = async () => {
    if (!ocrText.trim()) return;
    setOcrTranslating(true);
    try {
      const tgtName = LANGUAGES.find(l => l.code === ocrTranslateLang)?.name || "English";
      const res = await axios.post(`${API_BASE}/translate`, {
        text: ocrText,
        src_lang: "Hindi", // Default scan source guess or let API handle it
        tgt_lang: tgtName.split(" ")[0]
      }, getHeaders());
      setOcrTranslatedText(res.data.translated_text);
    } catch (err) {
      console.error(err);
      setOcrTranslatedText("Failed to translate the OCR text.");
    } finally {
      setOcrTranslating(false);
    }
  };

  const swapTranslationLanguages = () => {
    const temp = transSrcLang;
    setTransSrcLang(transTgtLang);
    setTransTgtLang(temp);
    setTransSrcText(transTgtText);
    setTransTgtText("");
  };

  return (
    <div className="flex h-screen overflow-hidden text-slate-100">
      
      {/* Sidebar */}
      <aside className="w-80 glass-panel border-r border-slate-800 flex flex-col justify-between p-6">
        <div>
          <div className="flex items-center gap-3 mb-10">
            <div className="p-2.5 bg-gradient-to-tr from-primary to-accent rounded-xl shadow-lg shadow-purple-500/20">
              <Sparkles className="w-6 h-6 text-white" />
            </div>
            <div>
              <h1 className="text-xl font-bold tracking-tight bg-gradient-to-r from-white via-slate-200 to-slate-400 bg-clip-text text-transparent">
                SaralVani AI
              </h1>
              <p className="text-xs text-accent font-semibold tracking-widest uppercase">
                One Voice. Every Language.
              </p>
            </div>
          </div>

          <nav className="space-y-2">
            <button
              onClick={() => setActiveTab("translate")}
              className={`w-full flex items-center gap-3.5 px-4 py-3.5 rounded-xl transition-all ${
                activeTab === "translate" 
                  ? "bg-gradient-to-r from-primary/30 to-accent/15 border border-primary/40 text-white font-medium" 
                  : "hover:bg-white/5 text-slate-400"
              }`}
            >
              <Languages className="w-5 h-5" />
              <span>Universal Translator</span>
            </button>

            <button
              onClick={() => setActiveTab("rag")}
              className={`w-full flex items-center gap-3.5 px-4 py-3.5 rounded-xl transition-all ${
                activeTab === "rag" 
                  ? "bg-gradient-to-r from-primary/30 to-accent/15 border border-primary/40 text-white font-medium" 
                  : "hover:bg-white/5 text-slate-400"
              }`}
            >
              <MessageSquare className="w-5 h-5" />
              <span>Document Query (RAG)</span>
            </button>


          </nav>
        </div>

        <div>
          <button
            onClick={() => setActiveTab("settings")}
            className={`w-full flex items-center gap-3.5 px-4 py-3.5 rounded-xl transition-all ${
              activeTab === "settings" 
                ? "bg-gradient-to-r from-primary/30 to-accent/15 border border-primary/40 text-white font-medium" 
                : "hover:bg-white/5 text-slate-400"
            }`}
          >
            <SettingsIcon className="w-5 h-5" />
            <span>Settings & Access Keys</span>
          </button>
          <div className="mt-6 pt-6 border-t border-slate-800/60 text-center">
            <span className="text-[10px] text-slate-500 font-medium">SaralVani AI Portfolio Project v1.0</span>
          </div>
        </div>
      </aside>

      {/* Main Content Area */}
      <main className="flex-1 overflow-y-auto p-8 relative">
        <div className="max-w-5xl mx-auto space-y-6">
          
          {/* Header Banner */}
          <div className="flex justify-between items-center pb-6 border-b border-slate-850">
            <div>
              <span className="text-xs font-semibold tracking-wider text-primary uppercase">Workspace</span>
              <h2 className="text-2xl font-bold tracking-tight text-white capitalize">
                {activeTab === "translate" && "Universal Translation Engine"}
                {activeTab === "rag" && "Document retrieval-augmented generation"}
                {activeTab === "settings" && "Platform Configuration"}
              </h2>
            </div>
            {!apiKey && (
              <div className="flex items-center gap-2 px-3 py-1.5 rounded-lg bg-yellow-500/10 border border-yellow-500/25 text-yellow-400 text-xs">
                <Lock className="w-3.5 h-3.5" />
                <span>API Key Missing. Add it in Settings.</span>
              </div>
            )}
          </div>

          {/* VIEW: UNIVERSAL TRANSLATOR */}
          {activeTab === "translate" && (
            <div className="grid grid-cols-1 md:grid-cols-2 gap-6 animate-fade-in">
              {/* Input Area */}
              <div className="glass-panel rounded-2xl p-6 flex flex-col space-y-4">
                <div className="flex justify-between items-center">
                  <span className="text-xs font-semibold text-accent uppercase tracking-wider">Source Language</span>
                  <select 
                    value={transSrcLang} 
                    onChange={(e) => setTransSrcLang(e.target.value)}
                    className="bg-slate-900 border border-slate-800 text-white rounded-lg px-3 py-1 text-sm focus:outline-none focus:ring-1 focus:ring-primary"
                  >
                    {LANGUAGES.map(lang => (
                      <option key={lang.code} value={lang.code}>{lang.name}</option>
                    ))}
                  </select>
                </div>
                <textarea
                  value={transSrcText}
                  onChange={(e) => setTransSrcText(e.target.value)}
                  placeholder="Type anything here to translate..."
                  className="w-full h-64 p-4 rounded-xl glass-input text-white text-base resize-none"
                />
                <div className="flex justify-between items-center pt-2">
                  <button 
                    onClick={() => playTTS(transSrcText, transSrcLang)}
                    disabled={playingAudio || !transSrcText.trim()}
                    className="p-3 bg-slate-900 border border-slate-800 rounded-xl hover:bg-slate-800 transition disabled:opacity-50 text-slate-350"
                  >
                    <Volume2 className="w-5 h-5" />
                  </button>
                  <button
                    onClick={handleTranslate}
                    disabled={translating || !transSrcText.trim()}
                    className="px-6 py-3 rounded-xl bg-gradient-to-r from-primary to-accent font-semibold text-white hover:opacity-90 transition shadow-lg shadow-primary/20 flex items-center gap-2 disabled:opacity-50"
                  >
                    {translating ? (
                      <>
                        <Loader2 className="w-5 h-5 animate-spin" />
                        <span>Translating...</span>
                      </>
                    ) : (
                      <span>Translate</span>
                    )}
                  </button>
                </div>
              </div>

              {/* Output Area */}
              <div className="glass-panel rounded-2xl p-6 flex flex-col space-y-4 relative">
                <div className="absolute top-1/2 -left-3.5 transform -translate-y-1/2 z-10 hidden md:block">
                  <button 
                    onClick={swapTranslationLanguages}
                    className="p-2 bg-slate-900 border border-slate-850 hover:border-slate-700 text-accent rounded-full shadow-lg shadow-black/40 hover:text-white transition"
                  >
                    <ArrowRightLeft className="w-4 h-4" />
                  </button>
                </div>
                
                <div className="flex justify-between items-center">
                  <span className="text-xs font-semibold text-primary uppercase tracking-wider">Target Language</span>
                  <select 
                    value={transTgtLang} 
                    onChange={(e) => setTransTgtLang(e.target.value)}
                    className="bg-slate-900 border border-slate-800 text-white rounded-lg px-3 py-1 text-sm focus:outline-none focus:ring-1 focus:ring-primary"
                  >
                    {LANGUAGES.map(lang => (
                      <option key={lang.code} value={lang.code}>{lang.name}</option>
                    ))}
                  </select>
                </div>
                <div className="w-full h-64 p-4 rounded-xl bg-slate-950/40 border border-slate-900/60 text-white text-base overflow-y-auto whitespace-pre-wrap">
                  {transTgtText || <span className="text-slate-500 italic">Translation output will appear here...</span>}
                </div>
                <div className="flex justify-start items-center pt-2">
                  <button 
                    onClick={() => playTTS(transTgtText, transTgtLang)}
                    disabled={playingAudio || !transTgtText.trim()}
                    className="p-3 bg-slate-900 border border-slate-800 rounded-xl hover:bg-slate-800 transition disabled:opacity-50 text-slate-350"
                  >
                    <Volume2 className="w-5 h-5" />
                  </button>
                </div>
              </div>
            </div>
          )}

          {/* VIEW: RAG ASSISTANT */}
          {activeTab === "rag" && (
            <div className="grid grid-cols-1 lg:grid-cols-3 gap-6 animate-fade-in">
              {/* Document Uploader Sidebar */}
              <div className="lg:col-span-1 glass-panel rounded-2xl p-6 h-fit space-y-6">
                <h3 className="font-semibold text-base text-white">Upload Reference PDF</h3>
                <div className="border-2 border-dashed border-slate-800 hover:border-primary/50 transition rounded-xl p-6 text-center cursor-pointer relative">
                  <input
                    type="file"
                    accept=".pdf"
                    onChange={handleRagUpload}
                    className="absolute inset-0 w-full h-full opacity-0 cursor-pointer"
                  />
                  <div className="flex flex-col items-center gap-3">
                    <Upload className="w-10 h-10 text-slate-500" />
                    <div className="text-sm font-medium">Click to upload document</div>
                    <div className="text-xs text-slate-500">Supports PDF format up to 25MB</div>
                  </div>
                </div>

                {ragFile && (
                  <div className="p-4 rounded-xl bg-slate-900/50 border border-slate-800 space-y-2">
                    <div className="flex items-center gap-2 text-sm font-medium text-slate-200">
                      <FileText className="w-4 h-4 text-primary" />
                      <span className="truncate">{ragFile.name}</span>
                    </div>
                    <div className="flex items-center justify-between text-xs">
                      <span className="text-slate-500">Status:</span>
                      {ragUploadStatus === "uploading" && (
                        <span className="text-accent flex items-center gap-1.5">
                          <Loader2 className="w-3 h-3 animate-spin" /> Ingesting
                        </span>
                      )}
                      {ragUploadStatus === "success" && (
                        <span className="text-emerald-400 flex items-center gap-1">
                          <Check className="w-3.5 h-3.5" /> Indexed
                        </span>
                      )}
                      {ragUploadStatus === "error" && (
                        <span className="text-red-400">Failed to Index</span>
                      )}
                    </div>
                  </div>
                )}
              </div>

              {/* Chat Interface */}
              <div className="lg:col-span-2 glass-panel rounded-2xl p-6 flex flex-col h-[550px] justify-between">
                <div className="flex-1 overflow-y-auto space-y-4 pr-2 mb-4">
                  {ragChat.length === 0 && (
                    <div className="h-full flex flex-col items-center justify-center text-center text-slate-500 gap-3">
                      <MessageSquare className="w-12 h-12 opacity-30" />
                      <p className="text-sm">Upload a PDF document to start querying it in any language.</p>
                    </div>
                  )}

                  {ragChat.map((msg, index) => (
                    <div key={index} className={`flex flex-col ${msg.sender === "user" ? "items-end" : "items-start"} space-y-1`}>
                      <div className={`p-4 rounded-2xl max-w-[85%] text-sm ${
                        msg.sender === "user" 
                          ? "bg-gradient-to-r from-primary to-primary-dark text-white rounded-br-none" 
                          : "bg-slate-900 border border-slate-800 text-slate-100 rounded-bl-none"
                      }`}>
                        {msg.text}
                      </div>
                      
                      {msg.sources && msg.sources.length > 0 && (
                        <div className="text-[10px] text-slate-500 flex gap-2 pl-2">
                          <span>Retrieved chunks:</span>
                          {msg.sources.map((src, i) => (
                            <span key={i} className="hover:underline cursor-pointer text-accent" title={src.text}>
                              [Chunk {src.chunk_id}]
                            </span>
                          ))}
                        </div>
                      )}
                    </div>
                  ))}
                  
                  {ragLoading && (
                    <div className="flex justify-start items-center gap-2.5 text-slate-400 text-xs">
                      <Loader2 className="w-4 h-4 animate-spin text-accent" />
                      <span>Scanning index and formulating response...</span>
                    </div>
                  )}
                </div>

                <div className="flex gap-2">
                  <input
                    type="text"
                    value={ragQuery}
                    onChange={(e) => setRagQuery(e.target.value)}
                    onKeyDown={(e) => e.key === "Enter" && handleRagSend()}
                    placeholder="Ask a question about the document..."
                    className="flex-1 px-4 py-3 rounded-xl glass-input text-white text-sm"
                  />
                  <button 
                    onClick={handleRagSend}
                    className="p-3 bg-gradient-to-r from-primary to-accent rounded-xl hover:opacity-90 transition text-white"
                  >
                    <Send className="w-5 h-5" />
                  </button>
                </div>
              </div>
            </div>
          )}



          {/* VIEW: SETTINGS & KEYS */}
          {activeTab === "settings" && (
            <div className="glass-panel rounded-2xl p-6 space-y-6 max-w-2xl mx-auto animate-fade-in">
              <div className="space-y-2">
                <h3 className="text-lg font-semibold text-white">Access Keys & Local API Config</h3>
                <p className="text-sm text-slate-400">Manage credentials for cloud generation fallbacks and system options.</p>
              </div>

              <div className="space-y-4">
                <div className="space-y-3">
                  <div className="flex justify-between items-center">
                    <label className="text-xs font-semibold text-slate-400 uppercase tracking-wider">Gemini API Key</label>
                    <button
                      type="button"
                      onClick={() => setShowInstructions(!showInstructions)}
                      className="text-xs text-primary hover:text-accent font-medium transition flex items-center gap-1.5 cursor-pointer"
                    >
                      <span>How to get a key?</span>
                      <span className="text-[10px] bg-primary/10 border border-primary/20 px-2 py-0.5 rounded-md text-primary font-bold">Know More</span>
                    </button>
                  </div>
                  
                  {/* Disclaimer banner */}
                  <div className="p-3.5 bg-purple-500/10 border border-purple-500/20 rounded-xl text-xs text-slate-300 leading-relaxed space-y-1">
                    <span className="font-semibold text-accent uppercase tracking-wider text-[10px] block">Disclaimer</span>
                    <p>
                      Please insert your Gemini API Key here. As this application runs client-side dynamic calls, you must provide your own API key to connect to the model services.
                    </p>
                  </div>

                  {/* Collapsible Steps Box */}
                  {showInstructions && (
                    <div className="p-4 bg-slate-900/60 border border-slate-800/80 rounded-xl text-xs text-slate-350 space-y-2.5 transition-all duration-300">
                      <p className="font-semibold text-white">How to generate a Gemini API Key & add it here:</p>
                      <ol className="list-decimal list-inside space-y-2 text-slate-400">
                        <li>
                          Go to the <a href="https://aistudio.google.com/" target="_blank" rel="noopener noreferrer" className="text-primary hover:text-accent hover:underline font-semibold transition">Google AI Studio</a>.
                        </li>
                        <li>Sign in with your Google account.</li>
                        <li>
                          Click the <strong className="text-slate-200">"Get API key"</strong> or <strong className="text-slate-200">"Create API key"</strong> button.
                        </li>
                        <li>Generate a new API key (choose a new or existing Google Cloud project).</li>
                        <li>Copy the generated key, return to this tab, and paste it into the field below.</li>
                      </ol>
                    </div>
                  )}

                  <input
                    type="password"
                    value={apiKey}
                    onChange={(e) => saveApiKey(e.target.value)}
                    placeholder="Enter your Gemini API key here..."
                    className="w-full px-4 py-3 rounded-xl glass-input text-white text-sm"
                  />
                  <p className="text-[11px] text-slate-500">This key is saved locally in your browser storage and is used to power fallback models.</p>
                </div>

                <div className="pt-4 border-t border-slate-800/80 flex items-center justify-between">
                  <div>
                    <h4 className="text-sm font-semibold text-white">Translation Pipeline Mode</h4>
                    <p className="text-xs text-slate-400">Prefer local Hugging Face IndicTrans2 over cloud translation.</p>
                  </div>
                  <label className="relative inline-flex items-center cursor-pointer">
                    <input
                      type="checkbox"
                      checked={useLocalTranslation}
                      onChange={(e) => saveUseLocalTranslation(e.target.checked)}
                      className="sr-only peer"
                    />
                    <div className="w-11 h-6 bg-slate-800 peer-focus:outline-none rounded-full peer peer-checked:after:translate-x-full peer-checked:after:border-white after:content-[''] after:absolute after:top-[2px] after:left-[2px] after:bg-slate-400 after:border-slate-300 after:border after:rounded-full after:h-5 after:w-5 after:transition-all peer-checked:bg-primary"></div>
                  </label>
                </div>

                <div className="pt-4 border-t border-slate-800/80 space-y-2">
                  <div className="flex justify-between items-center">
                    <div>
                      <h4 className="text-sm font-semibold text-white">Speech synthesis rate</h4>
                      <p className="text-xs text-slate-400">Speed multiplier for voice generation.</p>
                    </div>
                    <span className="text-sm font-mono text-accent">{ttsSpeed}x</span>
                  </div>
                  <input
                    type="range"
                    min="0.5"
                    max="2.0"
                    step="0.1"
                    value={ttsSpeed}
                    onChange={(e) => setTtsSpeed(parseFloat(e.target.value))}
                    className="w-full accent-primary bg-slate-800 rounded-lg h-1.5"
                  />
                </div>
              </div>
            </div>
          )}

        </div>
      </main>
    </div>
  );
}
