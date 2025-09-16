import React, { useEffect, useRef, useState } from "react";
import {
  createDetector,
  SupportedModels,
} from "@tensorflow-models/face-landmarks-detection";
import * as cocoSsd from "@tensorflow-models/coco-ssd";
import * as tf from "@tensorflow/tfjs";

function App() {
  const videoRef = useRef(null);
  const canvasRef = useRef(null);

  const [candidate, setCandidate] = useState("");
  const [sessionActive, setSessionActive] = useState(false);
  const [sessionStart, setSessionStart] = useState(null);
  const [sessionEnd, setSessionEnd] = useState(null);

  const [alert, setAlert] = useState("");
  const [logs, setLogs] = useState([]);
  const [focusLostCount, setFocusLostCount] = useState(0);
  const [suspiciousEvents, setSuspiciousEvents] = useState([]);

  const [faceModel, setFaceModel] = useState(null);
  const [objectModel, setObjectModel] = useState(null);

  const [loadingModels, setLoadingModels] = useState(true);
  const [elapsedTime, setElapsedTime] = useState(0);
const [showReportModal, setShowReportModal] = useState(false);


  // State to track if face is detected or not
  const [faceDetectedStatus, setFaceDetectedStatus] = useState(false);

  // Ref vars for timing checks
  const lastLookingTimeRef = useRef(Date.now());
  const lastFaceTimeRef = useRef(Date.now());
  const lastLookingAlertRef = useRef(0);
  const lastFaceAlertRef = useRef(0);
  const cameraStartedRef = useRef(false);

  // Load TensorFlow backend and models on mount
  useEffect(() => {
    const loadModels = async () => {
      setLoadingModels(true);
      try {
        await tf.setBackend("webgl");
        await tf.ready();

        const fModel = await createDetector(SupportedModels.MediaPipeFaceMesh, {
          runtime: "tfjs",
          refineLandmarks: true,
        });
        const oModel = await cocoSsd.load();

        setFaceModel(fModel);
        setObjectModel(oModel);
      } catch (error) {
        setAlert("Error loading models.");
        pushLog("Error loading models: " + error.message);
      } finally {
        setLoadingModels(false);
      }
    };
    loadModels();
  }, []);

  useEffect(() => {
  let timer = null;
  if (sessionActive) {
    timer = setInterval(() => {
      if (sessionStart) {
        setElapsedTime(Math.floor((Date.now() - sessionStart) / 1000));
      }
    }, 1000);
  } else {
    setElapsedTime(0);
    if (timer) clearInterval(timer);
  }
  return () => {
    if (timer) clearInterval(timer);
  };
}, [sessionActive, sessionStart]);


  // Start webcam only if not already started
  const startVideo = async () => {
    if (cameraStartedRef.current) return;

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: true,
        audio: false,
      });

      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        cameraStartedRef.current = true;
        videoRef.current.onloadedmetadata = () => {
          videoRef.current.play().catch((err) => {
            console.warn("Autoplay prevented:", err);
          });
        };
      }
    } catch (err) {
      setAlert("❌ Error accessing webcam");
      pushLog("Error accessing webcam: " + err.message);
    }
  };

  // Stop webcam video stream
  const stopVideo = () => {
    let stream = videoRef.current?.srcObject;
    if (stream) {
      stream.getTracks().forEach((track) => track.stop());
      cameraStartedRef.current = false;
      if (videoRef.current) videoRef.current.srcObject = null;
    }
  };

  // Push logs with timestamps and avoid immediate duplicates
  const pushLog = (msg) => {
    setLogs((prev) => {
      if (prev.length && prev[prev.length - 1].endsWith(msg)) return prev;
      const time = new Date().toLocaleTimeString();
      return [...prev, `[${time}] ${msg}`];
    });
  };

  // Detection loop with face and object detection
  useEffect(() => {
    if (!faceModel || !objectModel) return;
    if (!sessionActive) return;

    startVideo();

    let running = true;

    const runDetection = async () => {
      if (!running) return;

      const video = videoRef.current;

      if (
        !video ||
        video.readyState < 2 || // HAVE_CURRENT_DATA or better
        video.videoWidth === 0 ||
        video.videoHeight === 0 ||
        !sessionActive
      ) {
        if (canvasRef.current) {
          const ctx = canvasRef.current.getContext("2d");
          ctx.clearRect(0, 0, canvasRef.current.width, canvasRef.current.height);
        }
        requestAnimationFrame(runDetection);
        return;
      }

      canvasRef.current.width = video.videoWidth;
      canvasRef.current.height = video.videoHeight;
      const ctx = canvasRef.current.getContext("2d");
      ctx.clearRect(0, 0, canvasRef.current.width, canvasRef.current.height);
      ctx.drawImage(video, 0, 0, canvasRef.current.width, canvasRef.current.height);

      const now = Date.now();

      // FACE DETECTION
      let faces = [];
      try {
        faces = await faceModel.estimateFaces(video);
      } catch (err) {
        console.warn("Face detection error:", err);
        // prevent loop freeze, continue
        requestAnimationFrame(runDetection);
        return;
      }

      if (faces.length > 0) {
        setFaceDetectedStatus(true);
        ctx.strokeStyle = "lime";
        ctx.lineWidth = 3;
        faces.forEach((face) => {
          if (face.boundingBox?.topLeft && face.boundingBox?.bottomRight) {
            const [x, y] = face.boundingBox.topLeft;
            const [w, h] = [
              face.boundingBox.bottomRight[0] - x,
              face.boundingBox.bottomRight[1] - y,
            ];
            ctx.strokeRect(x, y, w, h);
          }
        });

        setAlert("✅ Face detected and looking at screen");
        pushLog("Face detected");

        lastFaceTimeRef.current = now;

        const keypoints = faces[0].keypoints;
        const leftEye = keypoints.find((p) => p.name === "leftEye");
        const rightEye = keypoints.find((p) => p.name === "rightEye");
        const noseTip = keypoints.find((p) => p.name === "noseTip");

        if (leftEye && rightEye && noseTip) {
          const faceCenterX = (leftEye.x + rightEye.x) / 2;
          const dx = Math.abs(faceCenterX - noseTip.x);

          if (dx < 40) {
            lastLookingTimeRef.current = now; // Reset last looking time
            setAlert("✅ Face detected and looking at screen");
          } else if (
            now - lastLookingTimeRef.current > 5000 &&
            now - lastLookingAlertRef.current > 5000
          ) {
            setAlert("⚠️ Not looking at screen for > 5s");
            pushLog("Not looking at screen for > 5s");
            setFocusLostCount((c) => c + 1);
            setSuspiciousEvents((e) => [...e, "Not looking at screen > 5s"]);
            lastLookingAlertRef.current = now;
          }
        }
      } else {
        setFaceDetectedStatus(false);
        if (
          now - lastFaceTimeRef.current > 10000 &&
          now - lastFaceAlertRef.current > 10000
        ) {
          setAlert("❌ No face detected for >10s!");
          pushLog("No face found for > 10s");
          setSuspiciousEvents((e) => [...e, "No face for > 10s"]);
          lastFaceAlertRef.current = now;
        } else {
          setAlert("❌ No face detected");
        }
      }

      // Multiple faces detection log once
      if (faces.length > 1) {
        pushLog("Multiple faces detected");
        setSuspiciousEvents((e) => {
          if (!e.includes("Multiple faces detected"))
            return [...e, "Multiple faces detected"];
          return e;
        });
      }

      // OBJECT DETECTION
      try {
        const predictions = await objectModel.detect(video);
        predictions.forEach((p) => {
          if (["cell phone", "book", "laptop"].includes(p.class)) {
            ctx.strokeStyle = "red";
            ctx.lineWidth = 2;
            ctx.strokeRect(...p.bbox);
            ctx.fillStyle = "red";
            ctx.font = "16px Arial";
            ctx.fillText(p.class, p.bbox[0], p.bbox[1] - 5);

            pushLog(`${p.class} detected`);
            setSuspiciousEvents((e) => {
              if (!e.includes(`${p.class} detected`)) return [...e, `${p.class} detected`];
              return e;
            });
          }
        });
      } catch (err) {
        console.warn("Object detection error:", err);
      }

      requestAnimationFrame(runDetection);
    };

    runDetection();

    return () => {
      running = false;
    };
  }, [faceModel, objectModel, sessionActive]);

  // Session start
  const startSession = () => {
    if (!candidate.trim()) {
      setAlert("Please enter candidate name");
      return;
    }
    if (cameraStartedRef.current) {
      pushLog("Camera already active, restart session not allowed.");
      return;
    }
    setSessionStart(Date.now());
    setSessionEnd(null);
    setSessionActive(true);
    setFocusLostCount(0);
    setSuspiciousEvents([]);
    setLogs([]);
    setAlert("Session started. Please look at the screen.");
  };

  // Session end
  const endSession = () => {
  stopVideo();
  setSessionActive(false);
  setFaceDetectedStatus(false);
  setAlert("Session ended. See report below.");
  pushLog("Session ended");
  setSessionEnd(Date.now());
  setShowReportModal(true);

  // Clear canvas
  if (canvasRef.current) {
    const ctx = canvasRef.current.getContext("2d");
    ctx.clearRect(0, 0, canvasRef.current.width, canvasRef.current.height);
  }
};

const formatTime = (secs) => {
  let minutes = Math.floor(secs / 60);
  let seconds = secs % 60;
  return `${minutes}m ${seconds}s`;
};

  // Generate report
  const generateReport = () => {
  if (!sessionStart || !sessionEnd) return null;

  let score = 100;
  score -= focusLostCount * 2;
  score -= suspiciousEvents.filter((e) => e.includes("No face")).length * 5;
  score -= suspiciousEvents.filter((e) => e.includes("Multiple faces")).length * 10;
  score -=
    suspiciousEvents.filter(
      (e) =>
        e.toLowerCase().includes("phone") ||
        e.toLowerCase().includes("book") ||
        e.toLowerCase().includes("laptop")
    ).length * 5;

  if (score < 0) score = 0;

  return {
    candidate,
    duration: formatTime(elapsedTime),
    focusLost: focusLostCount,
    suspiciousEvents,
    finalScore: score,
  };
};

  // Download report as text file
  const downloadReport = () => {
    const report = generateReport();
    if (!report) return;
    const content = `
Proctoring Report
=================
Candidate: ${report.candidate}
Duration: ${report.duration}
Focus Lost: ${report.focusLost} times
Suspicious Events:
${report.suspiciousEvents.map((e) => "- " + e).join("\n")}
Integrity Score: ${report.finalScore}/100
`;
    const blob = new Blob([content], { type: "text/plain" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `proctoring-report-${Date.now()}.txt`;
    a.click();
    URL.revokeObjectURL(url);
  };

  // Spinner loader JSX & CSS
  const spinner = (
    <div className="spinner" aria-label="Loading models">
      <style>
        {`
        .spinner {
          margin: 50px auto;
          width: 50px;
          height: 50px;
          border: 6px solid #ccc;
          border-top-color: #1976d2;
          border-radius: 50%;
          animation: spin 1s linear infinite;
        }

        @keyframes spin {
          to { transform: rotate(360deg); }
        }
      `}
      </style>
    </div>
  );

  return (
    <>
      <style>
        {`
          * {
            box-sizing: border-box;
          }
          body {
            margin: 0;
            font-family: "Segoe UI", Tahoma, Geneva, Verdana, sans-serif;
            background-color: #f0f4f9;
            color: #222;
          }

          .container {
            display: flex;
            max-width: 1100px;
            margin: 30px auto;
            gap: 25px;
            min-height: 600px;
          }

          .sidebar {
            flex-basis: 360px;
            background: white;
            padding: 20px;
            border-radius: 12px;
            box-shadow: 0 8px 20px rgba(0,0,0,0.1);
            display: flex;
            flex-direction: column;
          }

          .logs-container {
            flex-grow: 1;
            overflow-y: auto;
            border: 1px solid #ddd;
            padding: 15px;
            border-radius: 10px;
            font-family: monospace;
            font-size: 14px;
            background-color: #fafafa;
          }

          .controls {
            margin-top: 15px;
            display: flex;
            justify-content: center;
            gap: 12px;
          }

          button {
            background-color: #1976d2;
            border: none;
            color: white;
            padding: 12px 18px;
            border-radius: 8px;
            cursor: pointer;
            font-weight: 600;
            transition: background-color 0.25s ease;
          }
          button:disabled {
            background-color: #90caf9;
            cursor: not-allowed;
          }
          button:hover:not(:disabled) {
            background-color: #1565c0;
          }

          .status-button {
            margin-bottom: 20px;
            padding: 12px 15px;
            border-radius: 22px;
            font-weight: bold;
            font-size: 16px;
            border: none;
            color: white;
            transition: background-color 0.3s ease;
            user-select: none;
            cursor: default;
          }

          .status-true {
            background-color: #2e7d32;
          }
          .status-false {
            background-color: #d32f2f;
          }

          .video-section {
            flex-grow: 1;
            background: white;
            border-radius: 12px;
            box-shadow: 0 8px 28px rgba(0,0,0,0.15);
            display: flex;
            flex-direction: column;
            align-items: center;
            padding: 15px;
            position: relative;
          }
          video,
          canvas {
            border-radius: 12px;
            max-width: 100%;
            box-shadow: 0 4px 12px rgba(0, 0, 0, 0.2);
          }
          canvas {
            position: absolute;
            top: 0;
            left: 0;
            pointer-events: none;
          }

          .alert-box {
            margin-top: 20px;
            font-weight: 600;
            font-size: 18px;
            padding: 12px;
            width: 100%;
            border-radius: 10px;
            text-align: center;
            user-select: none;
            color: white;
            box-shadow: 0 2px 8px rgba(0, 0, 0, 0.12);
          }
          .alert-success {
            background-color: #388e3c;
          }
          .alert-warning {
            background-color: #f9a825;
          }
          .alert-error {
            background-color: #d32f2f;
          }

          .report-section {
            margin-top: 30px;
            background: white;
            padding: 22px;
            border-radius: 12px;
            box-shadow: 0 10px 30px rgba(0, 0, 0, 0.1);
            max-width: 720px;
          }
          .report-section ul {
            padding-left: 20px;
          }
          .report-section ul li {
            margin-bottom: 6px;
          }
        `}
      </style>
      <div className="container">
        {/* LEFT PANEL */}
        <div className="sidebar">
          <button
            className={`status-button ${
              faceDetectedStatus ? "status-true" : "status-false"
            }`}
            disabled
            aria-live="polite"
            aria-atomic="true"
          >
            {faceDetectedStatus ? "Face Detected" : "No Face Detected"}
          </button>

          <div
            className="logs-container"
            aria-label="Event Logs"
            tabIndex="0"
          >
            {logs.length === 0 ? (
              <i>No logs yet... Start a session!</i>
            ) : (
              logs.map((log, i) => <div key={i}>{log}</div>)
            )}
          </div>

          <div className="controls">
            {!sessionActive && (
              <>
                <input
                  type="text"
                  placeholder="Candidate Name"
                  value={candidate}
                  onChange={(e) => setCandidate(e.target.value)}
                  style={{
                    flexGrow: 1,
                    padding: 10,
                    fontSize: 16,
                    borderRadius: 8,
                    border: "1.5px solid #ccc",
                  }}
                  aria-label="Candidate Name"
                />
                <button
                  onClick={startSession}
                  disabled={loadingModels || !candidate.trim()}
                  aria-disabled={loadingModels || !candidate.trim()}
                >
                  Start
                </button>
              </>
            )}
            {sessionActive && (
              <button onClick={endSession} aria-label="End Session">
                End
              </button>
            )}
          </div>
        </div>

        {/* RIGHT PANEL */}
        <div className="video-section" aria-live="polite">
          {loadingModels ? (
            spinner
          ) : (
            <>
              <div style={{ position: "relative", width: 640, height: 480 }}>
                <video
                  ref={videoRef}
                  width={640}
                  height={480}
                  muted
                  playsInline
                  aria-label="Webcam video feed"
                />
                <canvas
                  ref={canvasRef}
                  width={640}
                  height={480}
                  style={{ position: "absolute", top: 0, left: 0 }}
                  aria-hidden="true"
                />
              </div>

              <div
                className={`alert-box ${
                  alert.startsWith("❌")
                    ? "alert-error"
                    : alert.startsWith("⚠️")
                    ? "alert-warning"
                    : "alert-success"
                }`}
                role="alert"
                aria-live="assertive"
                aria-atomic="true"
              >
                {alert || "Waiting for session to start..."}
              </div>

           
            </>
          )}
        </div>
      </div>

      {showReportModal && (
  <div
    role="dialog"
    aria-modal="true"
    aria-labelledby="modal-title"
    tabIndex="-1"
    style={{
      position: "fixed",
      top: 0,
      left: 0,
      width: "100vw",
      height: "100vh",
      backgroundColor: "rgba(0,0,0,0.6)",
      display: "flex",
      justifyContent: "center",
      alignItems: "center",
      zIndex: 9999,
      padding: 20,
    }}
    onClick={() => setShowReportModal(false)} // Close modal on background click
  >
    <div
      style={{
        backgroundColor: "white",
        borderRadius: 10,
        padding: 25,
        maxWidth: 600,
        width: "100%",
        boxShadow: "0 8px 25px rgba(0,0,0,0.25)",
        position: "relative",
      }}
      onClick={(e) => e.stopPropagation()} // Prevent modal closing on content click
    >
      <h2 id="modal-title" style={{ marginTop: 0, marginBottom: 15 }}>
        Proctoring Report
      </h2>
      {(() => {
        const report = generateReport();
        return report ? (
          <>
            <p><b>Candidate:</b> {report.candidate}</p>
            <p><b>Interview Duration:</b> {report.duration}</p>
            <p><b>Focus Lost:</b> {report.focusLost} times</p>
            <p><b>Suspicious Events:</b></p>
            <ul>
              {report.suspiciousEvents.length === 0 ? <li>None</li> : report.suspiciousEvents.map((e, i) => <li key={i}>{e}</li>)}
            </ul>
            <p>
              <b>Integrity Score:</b>{" "}
              <span style={{ color: report.finalScore < 60 ? "#d32f2f" : "#388e3c" }}>
                {report.finalScore}/100
              </span>
            </p>
            <div style={{ marginTop: 20, display: "flex", gap: 10, justifyContent: "flex-end" }}>
              <button onClick={() => setShowReportModal(false)} style={{ padding: "8px 14px" }}>
                Close
              </button>
              <button onClick={downloadReport} style={{ padding: "8px 14px", backgroundColor: "#1976d2", color: "white" }}>
                Download Report
              </button>
            </div>
          </>
        ) : (
          <p>Generating report...</p>
        );
      })()}
    </div>
  </div>
)}
    </>
  );
}

export default App;
