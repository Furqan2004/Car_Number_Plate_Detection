import React, { useState, useEffect, useRef } from "react";
import "./App.css";

const API_URL = import.meta.env.VITE_API_URL || (window.location.hostname.includes("github.io") ? "https://furqan-2004-car-number-backend.hf.space" : "/api");

export default function App() {
  const [activeTab, setActiveTab] = useState("dashboard");
  const [healthStatus, setHealthStatus] = useState("checking");
  const [weightsPath, setWeightsPath] = useState("");

  // Single Frame State
  const [singleImage, setSingleImage] = useState(null);
  const [singleImagePreview, setSingleImagePreview] = useState(null);
  const [processedSingleImage, setProcessedSingleImage] = useState(null);
  const [singleLoading, setSingleLoading] = useState(false);

  // Realtime Stream State
  const [streaming, setStreaming] = useState(false);
  const [isFinalizing, setIsFinalizing] = useState(false);
  const [queueLength, setQueueLength] = useState(0);
  const [sessionId, setSessionId] = useState("");
  const [liveProcessedUrl, setLiveProcessedUrl] = useState(null);
  const [streamError, setStreamError] = useState(null);
  
  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const streamIntervalRef = useRef(null);
  const streamTracksRef = useRef(null);
  const frameQueueRef = useRef([]);
  const streamingRef = useRef(false);
  const consumerActiveRef = useRef(false);

  // Video Upload State
  const [videoFile, setVideoFile] = useState(null);
  const [videoLoading, setVideoLoading] = useState(false);
  const [processedVideoUrl, setProcessedVideoUrl] = useState(null);

  // Check Health on Load
  useEffect(() => {
    checkHealth();
  }, []);

  const checkHealth = async () => {
    try {
      setHealthStatus("checking");
      const res = await fetch(`${API_URL}/health`);
      if (res.ok) {
        const data = await res.json();
        setHealthStatus("healthy");
        setWeightsPath(data.loaded_weights);
      } else {
        setHealthStatus("unhealthy");
      }
    } catch (err) {
      setHealthStatus("offline");
    }
  };

  // Convert File to Base64
  const fileToBase64 = (file) => {
    return new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.readAsDataURL(file);
      reader.onload = () => resolve(reader.result);
      reader.onerror = (error) => reject(error);
    });
  };

  // ────────────────────────────────────────────────────────────────────────────
  //  Single Frame Logic
  // ────────────────────────────────────────────────────────────────────────────
  const handleSingleImageSelect = (e) => {
    const file = e.target.files[0];
    if (file) {
      setSingleImage(file);
      setSingleImagePreview(URL.createObjectURL(file));
      setProcessedSingleImage(null);
    }
  };

  const processSingleFrame = async () => {
    if (!singleImage) return;
    try {
      setSingleLoading(true);
      const base64 = await fileToBase64(singleImage);
      
      const res = await fetch(`${API_URL}/process-frame`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ image_base64: base64 })
      });

      if (!res.ok) throw new Error("Processing failed");
      
      const blob = await res.blob();
      setProcessedSingleImage(URL.createObjectURL(blob));
    } catch (err) {
      alert("Error processing single frame: " + err.message);
    } finally {
      setSingleLoading(false);
    }
  };

  // ────────────────────────────────────────────────────────────────────────────
  //  Realtime Stream Logic
  // ────────────────────────────────────────────────────────────────────────────
  const setStreamingState = (val) => {
    setStreaming(val);
    streamingRef.current = val;
  };

  const captureFrame = () => {
    if (!videoRef.current || !canvasRef.current) return;
    const video = videoRef.current;
    const canvas = canvasRef.current;
    const ctx = canvas.getContext("2d");
    
    // Set canvas size matching video source
    canvas.width = video.videoWidth || 640;
    canvas.height = video.videoHeight || 480;
    
    // Draw video to canvas
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
    
    // Get base64 string
    const base64Data = canvas.toDataURL("image/jpeg", 0.7);
    frameQueueRef.current.push(base64Data);
    setQueueLength(frameQueueRef.current.length);
  };

  const startStreaming = async () => {
    try {
      setStreamError(null);
      setIsFinalizing(false);
      setQueueLength(0);
      frameQueueRef.current = [];
      const sid = "session_" + Math.random().toString(36).substr(2, 9);
      setSessionId(sid);
      setLiveProcessedUrl(null);

      // Access Camera
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: "environment", width: 640, height: 480 }
      });
      
      streamTracksRef.current = stream;
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
      }
      
      setStreamingState(true);
      
      // Start capturing frames at 15 FPS (approx 67ms interval)
      streamIntervalRef.current = setInterval(() => {
        captureFrame();
      }, 67);

      // Start processing queue in background
      runConsumer(sid);
    } catch (err) {
      setStreamError("Camera access denied or unavailable: " + err.message);
    }
  };

  const runConsumer = async (sid) => {
    if (consumerActiveRef.current) return;
    consumerActiveRef.current = true;

    const BATCH_SIZE = 5;

    while (consumerActiveRef.current) {
      const qLen = frameQueueRef.current.length;
      
      // If the queue is empty
      if (qLen === 0) {
        // If the user stopped the camera, we should break out to finalize the session
        if (!streamingRef.current) {
          break;
        }
        // Otherwise wait a bit and check again
        await new Promise(resolve => setTimeout(resolve, 50));
        continue;
      }

      // Extract batch of frames
      const batch = frameQueueRef.current.splice(0, BATCH_SIZE);
      setQueueLength(frameQueueRef.current.length);

      // If user stopped camera and queue is now empty, we finalize in this request
      const shouldFinalize = (!streamingRef.current && frameQueueRef.current.length === 0);

      try {
        const response = await fetch(`${API_URL}/process-realtime-batch`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            images_base64: batch,
            session_id: sid,
            finalize: shouldFinalize
          })
        });

        if (!response.ok) {
          throw new Error(`Server returned ${response.status}: ${response.statusText}`);
        }

        const blob = await response.blob();
        
        if (shouldFinalize) {
          const videoUrl = URL.createObjectURL(blob);
          const a = document.createElement("a");
          a.href = videoUrl;
          a.download = `${sid}_processed.avi`;
          document.body.appendChild(a);
          a.click();
          a.remove();
          
          alert("Realtime session compiled successfully. AVI video downloaded!");
          break;
        } else {
          // Update live preview URL (clean up old one first)
          setLiveProcessedUrl(prev => {
            if (prev) URL.revokeObjectURL(prev);
            return URL.createObjectURL(blob);
          });
        }
      } catch (err) {
        console.error("Frame batch processing error:", err);
        setStreamError("Frame batch processing error: " + err.message);
        break;
      }
    }

    // If streaming stopped but we didn't call finalize inside the loop (e.g. queue was empty)
    if (!streamingRef.current && consumerActiveRef.current) {
      try {
        const response = await fetch(`${API_URL}/process-realtime-batch`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            images_base64: [],
            session_id: sid,
            finalize: true
          })
        });

        if (response.ok) {
          const blob = await response.blob();
          const videoUrl = URL.createObjectURL(blob);
          const a = document.createElement("a");
          a.href = videoUrl;
          a.download = `${sid}_processed.avi`;
          document.body.appendChild(a);
          a.click();
          a.remove();
          
          alert("Realtime session compiled successfully. AVI video downloaded!");
        }
      } catch (err) {
        console.error("Finalizing empty stream error:", err);
      }
    }

    consumerActiveRef.current = false;
    setIsFinalizing(false);
    setStreamingState(false);
  };

  const stopAndFinalizeStream = async () => {
    if (!streamingRef.current) return;
    
    // Stop capturing new frames
    if (streamIntervalRef.current) {
      clearInterval(streamIntervalRef.current);
      streamIntervalRef.current = null;
    }
    
    // Stop camera feed
    if (streamTracksRef.current) {
      streamTracksRef.current.getTracks().forEach(track => track.stop());
      streamTracksRef.current = null;
    }
    
    setIsFinalizing(true);
    setStreamingState(false);
  };

  // ────────────────────────────────────────────────────────────────────────────
  //  Video File Logic
  // ────────────────────────────────────────────────────────────────────────────
  const handleVideoSelect = (e) => {
    const file = e.target.files[0];
    if (file) {
      setVideoFile(file);
      setProcessedVideoUrl(null);
    }
  };

  const processVideo = async () => {
    if (!videoFile) return;
    try {
      setVideoLoading(true);
      const formData = new FormData();
      formData.append("file", videoFile);

      const res = await fetch(`${API_URL}/process-video`, {
        method: "POST",
        body: formData
      });

      if (!res.ok) throw new Error("Video processing failed");

      const blob = await res.blob();
      const videoUrl = URL.createObjectURL(blob);
      setProcessedVideoUrl(videoUrl);

      // Auto trigger download
      const a = document.createElement("a");
      a.href = videoUrl;
      a.download = `processed_${videoFile.name.split(".")[0]}.avi`;
      document.body.appendChild(a);
      a.click();
      a.remove();
      
      alert("Video processed successfully. AVI file downloaded!");
    } catch (err) {
      alert("Error processing video file: " + err.message);
    } finally {
      setVideoLoading(false);
    }
  };

  return (
    <div className="min-h-screen bg-[#0d0f14] text-[#e2e8f0] flex flex-col font-sans">
      {/* Top Header */}
      <header className="border-b border-gray-800 bg-[#121620]/60 backdrop-blur-md sticky top-0 z-50 px-6 py-4 flex items-center justify-between">
        <div className="flex items-center gap-3">
          <svg className="w-8 h-8 text-blue-500 animate-pulse" fill="none" stroke="currentColor" strokeWidth="2.5" viewBox="0 0 24 24">
            <path strokeLinecap="round" strokeLinejoin="round" d="M15 9h3.75M15 12h3.75M15 15h3.75M4.5 19.5h15a2.25 2.25 0 0 0 2.25-2.25V6.75A2.25 2.25 0 0 0 19.5 4.5h-15A2.25 2.25 0 0 0 2.25 6.75v10.5a2.25 2.25 0 0 0 2.25 2.25Zm.75-12h9v9h-9v-9Z" />
          </svg>
          <span className="font-extrabold text-xl tracking-tight bg-gradient-to-r from-blue-400 to-indigo-500 bg-clip-text text-transparent">
            ANPR CONTROL PANEL
          </span>
        </div>

        {/* System Health Badge */}
        <div className="flex items-center gap-2 bg-[#171d2b]/80 px-4 py-2 rounded-full border border-gray-800">
          <span className="text-xs text-gray-400 font-semibold uppercase tracking-wider">Server Status:</span>
          <span className={`w-2.5 h-2.5 rounded-full ${
            healthStatus === "healthy" ? "bg-green-500" :
            healthStatus === "checking" ? "bg-yellow-500 animate-pulse" : "bg-red-500"
          }`}></span>
          <span className={`text-xs font-bold ${
            healthStatus === "healthy" ? "text-green-400" :
            healthStatus === "checking" ? "text-yellow-400" : "text-red-400"
          }`}>
            {healthStatus.toUpperCase()}
          </span>
        </div>
      </header>

      {/* Main Container */}
      <div className="flex flex-1 flex-col md:flex-row">
        
        {/* Left Side Navigation bar */}
        <nav className="w-full md:w-64 bg-[#121620]/40 md:border-r border-gray-800 p-4 space-y-2">
          <button
            onClick={() => setActiveTab("dashboard")}
            className={`w-full flex items-center gap-3 px-4 py-3 rounded-lg font-semibold text-sm transition-all duration-200 ${
              activeTab === "dashboard"
                ? "bg-blue-600/20 border-l-4 border-blue-500 text-blue-400"
                : "text-gray-400 hover:bg-[#171d2b] hover:text-gray-200"
            }`}
          >
            <svg className="w-5 h-5" fill="none" stroke="currentColor" strokeWidth="2" viewBox="0 0 24 24">
              <path strokeLinecap="round" strokeLinejoin="round" d="M7.5 14.25v2.25m3-4.5v4.5m3-6.75v6.75m3-9v9M6 20.25h12A2.25 2.25 0 0 0 20.25 18V6A2.25 2.25 0 0 0 18 3.75H6A2.25 2.25 0 0 0 3.75 6v12A2.25 2.25 0 0 0 6 20.25Z" />
            </svg>
            System Status
          </button>
          
          <button
            onClick={() => setActiveTab("single")}
            className={`w-full flex items-center gap-3 px-4 py-3 rounded-lg font-semibold text-sm transition-all duration-200 ${
              activeTab === "single"
                ? "bg-blue-600/20 border-l-4 border-blue-500 text-blue-400"
                : "text-gray-400 hover:bg-[#171d2b] hover:text-gray-200"
            }`}
          >
            <svg className="w-5 h-5" fill="none" stroke="currentColor" strokeWidth="2" viewBox="0 0 24 24">
              <path strokeLinecap="round" strokeLinejoin="round" d="m2.25 15.75 5.159-5.159a6 6 0 0 1 8.486 0l3.6 3.6m-16.5-6L6.5 7.5c.37.37.6.876.6 1.43v5.67m10.5 0V9a1.43 1.43 0 0 0-.6-1.43L14.5 7.5m5.25 11.25H4.25A2.25 2.25 0 0 1 2 16.5v-9A2.25 2.25 0 0 1 4.25 5.25h15.5A2.25 2.25 0 0 1 22 7.5v9a2.25 2.25 0 0 1-2.25 2.25Z" />
            </svg>
            Single Frame
          </button>

          <button
            onClick={() => setActiveTab("realtime")}
            className={`w-full flex items-center gap-3 px-4 py-3 rounded-lg font-semibold text-sm transition-all duration-200 ${
              activeTab === "realtime"
                ? "bg-blue-600/20 border-l-4 border-blue-500 text-blue-400"
                : "text-gray-400 hover:bg-[#171d2b] hover:text-gray-200"
            }`}
          >
            <svg className="w-5 h-5" fill="none" stroke="currentColor" strokeWidth="2" viewBox="0 0 24 24">
              <path strokeLinecap="round" strokeLinejoin="round" d="M6.827 6.175A2.31 2.31 0 0 1 5.186 7.23c-.38.054-.757.112-1.134.175C2.999 7.58 2.25 8.507 2.25 9.574V18a2.25 2.25 0 0 0 2.25 2.25h15A2.25 2.25 0 0 0 21.75 18V9.574c0-1.067-.75-1.994-1.802-2.169a47.865 47.865 0 0 0-1.134-.175 2.31 2.31 0 0 1-1.64-1.055l-.822-1.316a2.192 2.192 0 0 0-1.736-1.039 48.774 48.774 0 0 0-5.232 0 2.192 2.192 0 0 0-1.736 1.039l-.821 1.316Z" />
              <path strokeLinecap="round" strokeLinejoin="round" d="M16.5 12.75a4.5 4.5 0 1 1-9 0 4.5 4.5 0 0 1 9 0ZM18.75 10.5h.008v.008h-.008V10.5Z" />
            </svg>
            Realtime Stream (Camera)
          </button>

          <button
            onClick={() => setActiveTab("video")}
            className={`w-full flex items-center gap-3 px-4 py-3 rounded-lg font-semibold text-sm transition-all duration-200 ${
              activeTab === "video"
                ? "bg-blue-600/20 border-l-4 border-blue-500 text-blue-400"
                : "text-gray-400 hover:bg-[#171d2b] hover:text-gray-200"
            }`}
          >
            <svg className="w-5 h-5" fill="none" stroke="currentColor" strokeWidth="2" viewBox="0 0 24 24">
              <path strokeLinecap="round" strokeLinejoin="round" d="m15.75 10.5 4.72-4.72a.75.75 0 0 1 1.28.53v11.38a.75.75 0 0 1-1.28.53l-4.72-4.72M4.5 18.75h9a2.25 2.25 0 0 0 2.25-2.25v-9a2.25 2.25 0 0 0-2.25-2.25h-9A2.25 2.25 0 0 0 2.25 7.5v9a2.25 2.25 0 0 0 2.25 2.25Z" />
            </svg>
            Video Upload
          </button>
        </nav>

        {/* Content Pane */}
        <main className="flex-1 p-8 overflow-y-auto">
          {/* DASHBOARD TAB */}
          {activeTab === "dashboard" && (
            <div className="max-w-4xl space-y-6">
              <div className="bg-[#121620]/60 border border-gray-800 p-6 rounded-2xl backdrop-blur-md shadow-xl">
                <h2 className="text-xl font-bold mb-4 text-blue-400 flex items-center gap-2">
                  System Diagnostic
                </h2>
                <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                  <div className="bg-[#0a0c10] border border-gray-800 p-4 rounded-xl">
                    <span className="text-xs text-gray-500 uppercase tracking-wider block mb-1">API Base Endpoint</span>
                    <code className="text-sm text-indigo-400 font-bold">{API_URL}</code>
                  </div>
                  <div className="bg-[#0a0c10] border border-gray-800 p-4 rounded-xl">
                    <span className="text-xs text-gray-500 uppercase tracking-wider block mb-1">CORS Origins Policy</span>
                    <code className="text-sm text-indigo-400 font-bold">Enabled (All Allowed)</code>
                  </div>
                  <div className="bg-[#0a0c10] border border-gray-800 p-4 rounded-xl md:col-span-2">
                    <span className="text-xs text-gray-500 uppercase tracking-wider block mb-1">Loaded Weights Path</span>
                    <code className="text-xs text-green-400 font-mono break-all">{weightsPath || "None"}</code>
                  </div>
                </div>
              </div>

              {/* Status Alert Info */}
              <div className="bg-[#171d2b]/40 border border-blue-500/20 p-5 rounded-2xl flex gap-4">
                <svg className="w-6 h-6 text-blue-400 flex-shrink-0" fill="none" stroke="currentColor" strokeWidth="2" viewBox="0 0 24 24">
                  <path strokeLinecap="round" strokeLinejoin="round" d="M11.25 11.25l.041-.02a.75.75 0 111.063.852l-.708 2.836a.75.75 0 001.063.852l.041-.021M21 12a9 9 0 11-18 0 9 9 0 0118 0zm-9-3.75h.008v.008H12V8.25z" />
                </svg>
                <div>
                  <h3 className="font-bold text-sm text-blue-300 mb-1">How it works</h3>
                  <p className="text-xs text-gray-400 leading-relaxed">
                    The control panel processes license plates in single, stream, or file modes. The AI engine runs YOLO detection to crop the license plate, matches tracks via a DeepSORT backend, applies RapidOCR text-reading, and leverages string similarity to correct misreads.
                  </p>
                </div>
              </div>
            </div>
          )}

          {/* SINGLE FRAME TAB */}
          {activeTab === "single" && (
            <div className="space-y-6">
              <div className="bg-[#121620]/60 border border-gray-800 p-6 rounded-2xl backdrop-blur-md">
                <h2 className="text-xl font-bold mb-4 text-blue-400">Process Single Frame</h2>
                
                <div className="flex flex-col sm:flex-row gap-4 items-center mb-6">
                  <input
                    type="file"
                    accept="image/*"
                    onChange={handleSingleImageSelect}
                    className="hidden"
                    id="single-image-input"
                  />
                  <label
                    htmlFor="single-image-input"
                    className="cursor-pointer bg-[#1a202c] hover:bg-[#2d3748] px-5 py-3 rounded-lg border border-gray-800 text-sm font-semibold transition-all"
                  >
                    Select Frame Image
                  </label>
                  
                  {singleImage && (
                    <button
                      onClick={processSingleFrame}
                      disabled={singleLoading}
                      className="bg-blue-600 hover:bg-blue-700 disabled:bg-blue-800 text-white px-6 py-3 rounded-lg font-bold text-sm transition-all"
                    >
                      {singleLoading ? "Processing..." : "Process Frame"}
                    </button>
                  )}
                </div>

                {/* Split Previews */}
                <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
                  <div className="bg-[#0a0c10] border border-gray-800 p-4 rounded-xl flex flex-col items-center justify-center min-h-[300px]">
                    <span className="text-xs text-gray-500 uppercase tracking-wider mb-2 font-semibold">Original Frame</span>
                    {singleImagePreview ? (
                      <img src={singleImagePreview} alt="Original Preview" className="max-h-[400px] rounded-lg object-contain w-full" />
                    ) : (
                      <div className="text-sm text-gray-600">No Image Selected</div>
                    )}
                  </div>

                  <div className="bg-[#0a0c10] border border-gray-800 p-4 rounded-xl flex flex-col items-center justify-center min-h-[300px] relative">
                    <span className="text-xs text-gray-500 uppercase tracking-wider mb-2 font-semibold">Annotated Frame Output</span>
                    {singleLoading ? (
                      <div className="absolute inset-0 bg-[#0a0c10]/80 flex flex-col gap-2 items-center justify-center">
                        <div className="w-10 h-10 border-4 border-blue-500 border-t-transparent rounded-full animate-spin"></div>
                        <span className="text-xs text-blue-400 font-semibold uppercase tracking-wider">AI OCR Processing...</span>
                      </div>
                    ) : null}
                    
                    {processedSingleImage ? (
                      <img src={processedSingleImage} alt="Processed Frame" className="max-h-[400px] rounded-lg object-contain w-full" />
                    ) : (
                      <div className="text-sm text-gray-600">Awaiting processing...</div>
                    )}
                  </div>
                </div>
              </div>
            </div>
          )}

          {/* REALTIME STREAM TAB */}
          {activeTab === "realtime" && (
            <div className="space-y-6">
              <div className="bg-[#121620]/60 border border-gray-800 p-6 rounded-2xl backdrop-blur-md">
                <div className="flex justify-between items-center mb-6">
                  <div>
                    <h2 className="text-xl font-bold text-blue-400">Realtime Stream</h2>
                    <p className="text-xs text-gray-400 mt-1">Access mobile/desktop camera and run live DeepSORT matching.</p>
                  </div>
                  
                  <div className="flex gap-3">
                    {isFinalizing ? (
                      <button
                        disabled
                        className="bg-yellow-600/80 text-white px-6 py-3 rounded-lg font-bold text-sm transition-all flex items-center gap-2 cursor-not-allowed"
                      >
                        <div className="w-4 h-4 border-2 border-white border-t-transparent rounded-full animate-spin"></div>
                        Finalizing ({queueLength} left)
                      </button>
                    ) : !streaming ? (
                      <button
                        onClick={startStreaming}
                        className="bg-green-600 hover:bg-green-700 text-white px-6 py-3 rounded-lg font-bold text-sm transition-all"
                      >
                        Start Stream
                      </button>
                    ) : (
                      <button
                        onClick={stopAndFinalizeStream}
                        className="bg-red-600 hover:bg-red-700 text-white px-6 py-3 rounded-lg font-bold text-sm transition-all animate-pulse flex items-center gap-2"
                      >
                        <span>Stop & Download Video</span>
                        {queueLength > 0 && (
                          <span className="bg-red-800 text-white text-[10px] font-bold px-2 py-0.5 rounded-full">
                            Queue: {queueLength}
                          </span>
                        )}
                      </button>
                    )}
                  </div>
                </div>

                {streamError && (
                  <div className="bg-red-900/30 border border-red-500/20 p-4 rounded-xl text-xs text-red-400 mb-6 font-semibold">
                    {streamError}
                  </div>
                )}

                {/* Viewports */}
                <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
                  {/* Local Video capture viewport (hidden but runs in background, shown for diagnostic) */}
                  <div className="bg-[#0a0c10] border border-gray-800 p-4 rounded-xl flex flex-col items-center justify-center min-h-[300px]">
                    <span className="text-xs text-gray-500 uppercase tracking-wider mb-2 font-semibold">Live Camera Capture Feed</span>
                    <video
                      ref={videoRef}
                      autoPlay
                      playsInline
                      muted
                      className="w-full max-h-[400px] rounded-lg object-cover bg-black"
                    />
                  </div>

                  {/* Processed Feed Renders */}
                  <div className="bg-[#0a0c10] border border-gray-800 p-4 rounded-xl flex flex-col items-center justify-center min-h-[300px] relative">
                    <span className="text-xs text-gray-500 uppercase tracking-wider mb-2 font-semibold">Realtime Annotated Stream</span>
                    {liveProcessedUrl ? (
                      <>
                        <img src={liveProcessedUrl} alt="Annotated Feed" className="w-full max-h-[400px] rounded-lg object-cover" />
                        {isFinalizing && (
                          <div className="absolute inset-0 bg-black/60 backdrop-blur-sm flex flex-col items-center justify-center gap-2 rounded-xl">
                            <div className="w-8 h-8 border-3 border-blue-500 border-t-transparent rounded-full animate-spin"></div>
                            <span className="text-xs text-blue-400 font-bold uppercase tracking-wider">Compiling AVI Video...</span>
                            <span className="text-[11px] text-gray-400">{queueLength} remaining frames in batch queue</span>
                          </div>
                        )}
                      </>
                    ) : (
                      <div className="text-sm text-gray-600">Camera stream offline...</div>
                    )}
                  </div>
                </div>

                {/* Canvas context used for frame captures (hidden) */}
                <canvas ref={canvasRef} style={{ display: "none" }} />
              </div>
            </div>
          )}

          {/* VIDEO FILE PROCESS TAB */}
          {activeTab === "video" && (
            <div className="space-y-6">
              <div className="bg-[#121620]/60 border border-gray-800 p-6 rounded-2xl backdrop-blur-md">
                <h2 className="text-xl font-bold mb-4 text-blue-400">Process Video File</h2>
                
                <div className="flex flex-col sm:flex-row gap-4 items-center mb-6">
                  <input
                    type="file"
                    accept="video/*"
                    onChange={handleVideoSelect}
                    className="hidden"
                    id="video-file-input"
                  />
                  <label
                    htmlFor="video-file-input"
                    className="cursor-pointer bg-[#1a202c] hover:bg-[#2d3748] px-5 py-3 rounded-lg border border-gray-800 text-sm font-semibold transition-all"
                  >
                    Select Video File (.mp4, .avi, etc)
                  </label>
                  
                  {videoFile && (
                    <button
                      onClick={processVideo}
                      disabled={videoLoading}
                      className="bg-blue-600 hover:bg-blue-700 disabled:bg-blue-800 text-white px-6 py-3 rounded-lg font-bold text-sm transition-all"
                    >
                      {videoLoading ? "Processing Video..." : "Upload & Process"}
                    </button>
                  )}
                </div>

                {/* Display loading block or download preview */}
                <div className="bg-[#0a0c10] border border-gray-800 p-6 rounded-xl flex flex-col items-center justify-center min-h-[300px] relative">
                  {videoLoading ? (
                    <div className="flex flex-col gap-3 items-center justify-center">
                      <div className="w-12 h-12 border-4 border-blue-500 border-t-transparent rounded-full animate-spin"></div>
                      <span className="text-sm text-blue-400 font-bold uppercase tracking-wider">Processing Video Frames...</span>
                      <p className="text-xs text-gray-500">This may take a moment depending on the video length.</p>
                    </div>
                  ) : processedVideoUrl ? (
                    <div className="w-full flex flex-col items-center">
                      <span className="text-xs text-green-400 font-bold mb-4">Processing Complete! File has been downloaded.</span>
                      <a
                        href={processedVideoUrl}
                        download={`processed_${videoFile.name}`}
                        className="bg-green-600 hover:bg-green-700 text-white px-5 py-3 rounded-lg text-sm font-bold transition-all"
                      >
                        Download AVI Output Again
                      </a>
                    </div>
                  ) : (
                    <div className="text-sm text-gray-600">Upload a video to begin processing.</div>
                  )}
                </div>
              </div>
            </div>
          )}

        </main>
      </div>
    </div>
  );
}
