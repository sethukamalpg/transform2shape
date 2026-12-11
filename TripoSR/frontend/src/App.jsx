import { useCallback, useEffect, useRef, useState } from "react";
import "@google/model-viewer";
import {
  AlertTriangle,
  Box,
  CheckCircle2,
  Compass,
  Download,
  Eye,
  FolderOpen,
  Grid3x3,
  Image as ImageIcon,
  Info,
  LayoutGrid,
  Loader2,
  Maximize2,
  Minimize2,
  Plus,
  Printer,
  RotateCw,
  Send,
  SlidersHorizontal,
  Sparkles,
  Sun,
  Trash2,
  Upload,
  Wand2,
  X,
} from "lucide-react";

const API_BASE = (import.meta.env.VITE_API_URL || "http://127.0.0.1:8000").replace(
  /\/$/,
  ""
);

const OFFLINE_MESSAGE =
  "Live GPU server is currently offline. Explore the Quick Presets below or start the backend locally.";

const STAGE_COPY = {
  queued: "Preparing image...",
  upload_validated: "Analyzing image...",
  object_detection: "Analyzing image...",
  background_removal: "Removing background...",
  triposr_inference: "Reconstructing 3D mesh...",
  mesh_processing: "Optimizing geometry...",
  export_preparation: "Exporting...",
};

const QUICK_PRESETS = [
  {
    id: "preset-chair",
    name: "Chair",
    tag: "TripoSR Preset",
    preview: "/samples/chair.png",
    glb: "/samples/chair.glb",
    vertex_count: 25076,
    face_count: 50164,
    dimensions_mm: [66.96, 67.36, 120.0],
    is_watertight: true,
    file_sizes_bytes: { glb: 1004168 },
  },
  {
    id: "preset-astronaut",
    name: "Astronaut",
    tag: "Quick Preset",
    preview: null,
    glb: "https://modelviewer.dev/shared-assets/models/Astronaut.glb",
    vertex_count: null,
    face_count: null,
    dimensions_mm: [52.8, 44.6, 100.0],
    is_watertight: null,
    file_sizes_bytes: null,
  },
  {
    id: "preset-robot",
    name: "Expressive Robot",
    tag: "Quick Preset",
    preview: null,
    glb: "https://modelviewer.dev/shared-assets/models/RobotExpressive.glb",
    vertex_count: null,
    face_count: null,
    dimensions_mm: [64.2, 51.0, 100.0],
    is_watertight: null,
    file_sizes_bytes: null,
  },
];

const VIEWER_THEMES = ["charcoal", "slate", "light"];

const TEXT_CHIPS = [
  "Vintage wooden chair",
  "Futuristic gaming mouse",
  "Ceramic coffee mug",
];

const MATERIAL_PRESETS = [
  { id: "original", label: "Original" },
  { id: "clay", label: "Clay" },
  { id: "metallic", label: "Metallic" },
  { id: "satin", label: "Satin" },
];

const COLOR_SWATCHES = [
  { label: "Red", value: "#EF4444" },
  { label: "Blue", value: "#3B82F6" },
  { label: "Emerald", value: "#10B981" },
  { label: "Gold", value: "#F59E0B" },
];

const CAMERA_ANGLES = [
  { label: "Front", orbit: "0deg 75deg 105%" },
  { label: "Side", orbit: "90deg 75deg 105%" },
  { label: "Top", orbit: "0deg 5deg 105%" },
  { label: "Iso", orbit: "45deg 60deg 105%" },
];

const PRINTER_PROFILES = [
  { id: "a1-mini", name: "Bambu Lab A1 Mini (180×180×180 mm)", bed: [180, 180, 180] },
  { id: "ender3", name: "Creality Ender 3 (220×220×250 mm)", bed: [220, 220, 250] },
  { id: "mk4", name: "Prusa MK4 (250×210×220 mm)", bed: [250, 210, 220] },
];

function estimatePrint(dimensionsMm) {
  if (!Array.isArray(dimensionsMm) || dimensionsMm.length !== 3) return "—";
  const [w, h, d] = dimensionsMm.map((n) => Number(n) || 0);
  const cm3 = (w * h * d) / 1000;
  if (cm3 <= 0) return "—";
  const grams = Math.max(1, Math.round(cm3 * 0.24 * 1.24));
  const mins = Math.max(15, Math.round(grams * 2.5));
  const hrs = Math.floor(mins / 60);
  const rem = mins % 60;
  const timeStr = hrs > 0 ? `${hrs}h ${rem}m` : `${rem}m`;
  return `~${grams}g PLA • ~${timeStr}`;
}

function formatBytes(bytes) {
  if (!bytes || bytes <= 0) return "";
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function cleanDisplayTitle(rawLabel) {
  if (
    !rawLabel ||
    rawLabel === "Unrecognized Object" ||
    rawLabel === "Custom Object" ||
    rawLabel === "Detection Unavailable"
  ) {
    return "3D Model";
  }
  return rawLabel;
}

function findModelScene(viewerEl) {
  if (!viewerEl) return null;
  const syms = Object.getOwnPropertySymbols(viewerEl);
  for (const sym of syms) {
    const val = viewerEl[sym];
    if (val && typeof val.traverse === "function" && val.isScene) {
      return val;
    }
  }
  return null;
}

function applySceneVisuals(viewerEl, { wireframe, materialPreset, tintColor }) {
  const scene = findModelScene(viewerEl);
  if (!scene) return false;
  let updated = false;
  scene.traverse((obj) => {
    if (obj.isMesh && obj.material) {
      const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
      mats.forEach((mat) => {
        if (!mat.userData.__t2sOrig) {
          mat.userData.__t2sOrig = {
            color: mat.color ? mat.color.clone() : null,
            roughness: mat.roughness,
            metalness: mat.metalness,
            vertexColors: mat.vertexColors,
            map: mat.map,
          };
        }
        const orig = mat.userData.__t2sOrig;

        if (materialPreset === "clay") {
          if ("roughness" in mat) mat.roughness = 0.9;
          if ("metalness" in mat) mat.metalness = 0.0;
          mat.vertexColors = false;
          mat.map = null;
          if (mat.color) mat.color.set(tintColor || "#E5E7EB");
        } else if (materialPreset === "metallic") {
          if ("roughness" in mat) mat.roughness = 0.25;
          if ("metalness" in mat) mat.metalness = 0.85;
          mat.vertexColors = orig.vertexColors;
          mat.map = orig.map;
          if (mat.color) {
            if (tintColor) mat.color.set(tintColor);
            else if (orig.color) mat.color.copy(orig.color);
          }
        } else if (materialPreset === "satin") {
          if ("roughness" in mat) mat.roughness = 0.45;
          if ("metalness" in mat) mat.metalness = 0.15;
          mat.vertexColors = orig.vertexColors;
          mat.map = orig.map;
          if (mat.color) {
            if (tintColor) mat.color.set(tintColor);
            else if (orig.color) mat.color.copy(orig.color);
          }
        } else {
          if (orig.roughness !== undefined && "roughness" in mat) {
            mat.roughness = orig.roughness;
          }
          if (orig.metalness !== undefined && "metalness" in mat) {
            mat.metalness = orig.metalness;
          }
          mat.vertexColors = orig.vertexColors;
          mat.map = orig.map;
          if (mat.color) {
            if (tintColor) mat.color.set(tintColor);
            else if (orig.color) mat.color.copy(orig.color);
          }
        }

        if ("wireframe" in mat) {
          mat.wireframe = wireframe;
        }
        mat.needsUpdate = true;
        updated = true;
      });
    }
  });
  if (updated && typeof scene.queueRender === "function") {
    scene.queueRender();
  }
  return updated;
}

function App() {
  const fileInputRef = useRef(null);
  const viewerRef = useRef(null);
  const viewportStageRef = useRef(null);
  const pollTimerRef = useRef(null);

  const [backendState, setBackendState] = useState("checking"); // "online" | "offline" | "checking"
  const [selectedFile, setSelectedFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState("");
  const [uploadedAngles, setUploadedAngles] = useState([]); // [{ id, file, url }]
  const [primaryAngleIdx, setPrimaryAngleIdx] = useState(0);
  const [isDragging, setIsDragging] = useState(false);

  // Text-to-3D mode
  const [createMode, setCreateMode] = useState("image"); // "image" | "text"
  const [textPrompt, setTextPrompt] = useState("");
  const [isGeneratingPreview, setIsGeneratingPreview] = useState(false);

  // Generation settings (hidden inside Settings popover by default)
  const [repairMesh, setRepairMesh] = useState(true);
  const [targetSizeMm, setTargetSizeMm] = useState(100);
  const [resolution, setResolution] = useState(0);
  const [deviceMode, setDeviceMode] = useState("auto");
  const [allowCpuFallback, setAllowCpuFallback] = useState(false);

  // Studio UI panels
  const [assetsOpen, setAssetsOpen] = useState(false);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [exportOpen, setExportOpen] = useState(false);
  const [inspectOpen, setInspectOpen] = useState(false);
  const [compare2dOpen, setCompare2dOpen] = useState(false);
  const [printOpen, setPrintOpen] = useState(false);
  const [printerId, setPrinterId] = useState("a1-mini");
  const [octoUrl, setOctoUrl] = useState("");
  const [octoKey, setOctoKey] = useState("");
  const [octoSending, setOctoSending] = useState(false);
  const [octoFeedback, setOctoFeedback] = useState(null);

  // Job & active model state
  const [activeJob, setActiveJob] = useState(null);
  const [isGenerating, setIsGenerating] = useState(false);
  const [error, setError] = useState(null);
  const [activeModel, setActiveModel] = useState(null);
  const [jobsHistory, setJobsHistory] = useState([]);

  // 3D viewport controls
  const [autoRotate, setAutoRotate] = useState(true);
  const [wireframe, setWireframe] = useState(false);
  const [showGrid, setShowGrid] = useState(false);
  const [themeIndex, setThemeIndex] = useState(0);
  const [isFullscreen, setIsFullscreen] = useState(false);
  const [materialPreset, setMaterialPreset] = useState("original");
  const [tintColor, setTintColor] = useState(null);
  const [lightExposure, setLightExposure] = useState(1.0);

  const fetchHealth = useCallback(async () => {
    try {
      const controller = new AbortController();
      const t = setTimeout(() => controller.abort(), 5000);
      const res = await fetch(`${API_BASE}/api/health`, { signal: controller.signal });
      clearTimeout(t);
      if (!res.ok) throw new Error("unhealthy");
      const data = await res.json();
      setBackendState(data.status === "online" ? "online" : "offline");
    } catch {
      setBackendState("offline");
    }
  }, []);

  const fetchHistory = useCallback(async () => {
    try {
      const res = await fetch(`${API_BASE}/api/jobs`);
      if (!res.ok) return;
      const data = await res.json();
      setJobsHistory(data.jobs || []);
    } catch {
      // Ignore when offline
    }
  }, []);

  useEffect(() => {
    let active = true;

    async function loadInitial() {
      try {
        const controller = new AbortController();
        const t = setTimeout(() => controller.abort(), 5000);
        const res = await fetch(`${API_BASE}/api/health`, { signal: controller.signal });
        clearTimeout(t);
        if (!res.ok) throw new Error("unhealthy");
        const data = await res.json();
        if (active) setBackendState(data.status === "online" ? "online" : "offline");
      } catch {
        if (active) setBackendState("offline");
      }

      try {
        const res = await fetch(`${API_BASE}/api/jobs`);
        if (!res.ok) return;
        const data = await res.json();
        if (active) setJobsHistory(data.jobs || []);
      } catch {
        // Ignore when offline
      }
    }

    void loadInitial();
    const interval = setInterval(() => {
      void fetchHealth();
    }, 15000);
    return () => {
      active = false;
      clearInterval(interval);
      if (pollTimerRef.current) clearTimeout(pollTimerRef.current);
    };
  }, [fetchHealth]);

  useEffect(() => {
    return () => {
      if (previewUrl) URL.revokeObjectURL(previewUrl);
    };
  }, [previewUrl]);

  useEffect(() => {
    const onFsChange = () => {
      setIsFullscreen(Boolean(document.fullscreenElement));
    };
    document.addEventListener("fullscreenchange", onFsChange);
    return () => document.removeEventListener("fullscreenchange", onFsChange);
  }, []);

  useEffect(() => {
    const viewer = viewerRef.current;
    if (!viewer) return;
    const apply = () => {
      applySceneVisuals(viewer, { wireframe, materialPreset, tintColor });
    };
    apply();
    viewer.addEventListener("load", apply);
    return () => viewer.removeEventListener("load", apply);
  }, [wireframe, materialPreset, tintColor, activeModel]);

  const mapJobResultToModel = (result) => ({
    isPreset: false,
    job_id: result.job_id,
    title: cleanDisplayTitle(result.detected_object),
    dimensions_mm: result.dimensions_mm,
    vertex_count: result.vertex_count,
    face_count: result.face_count,
    is_watertight: result.is_watertight,
    views_analyzed: result.views_analyzed || 1,
    multi_view_score: result.multi_view_score ?? null,
    file_sizes_bytes: result.file_sizes_bytes,
    source_img: result.files?.input_img
      ? `${API_BASE}${result.files.input_img}`
      : result.files?.preview_img
      ? `${API_BASE}${result.files.preview_img}`
      : null,
    glb: `${API_BASE}${result.files.glb}`,
    downloads: {
      glb: `${API_BASE}${result.downloads.glb}`,
      obj: `${API_BASE}${result.downloads.obj}`,
      stl: `${API_BASE}${result.downloads.stl}`,
    },
  });

  const handleFilesSelect = (fileList) => {
    const incoming = Array.from(fileList || []);
    if (incoming.length === 0) return;

    const validFiles = incoming.filter(
      (f) => f.type.startsWith("image/") || /\.(png|jpe?g|webp)$/i.test(f.name || "")
    );
    if (validFiles.length === 0) {
      setError({
        message: "Unsupported file type. Please choose PNG, JPG, or WEBP images.",
        code: "INVALID_FILE",
      });
      return;
    }

    setError(null);
    const remainingSlots = Math.max(0, 4 - uploadedAngles.length);
    const toAdd = (uploadedAngles.length === 0 ? validFiles.slice(0, 4) : validFiles.slice(0, remainingSlots)).map(
      (f, idx) => ({
        id: `${Date.now()}_${idx}_${f.name}`,
        file: f,
        url: URL.createObjectURL(f),
      })
    );

    const nextAngles = uploadedAngles.length === 0 ? toAdd : [...uploadedAngles, ...toAdd].slice(0, 4);
    const nextPrimaryIdx = uploadedAngles.length === 0 ? 0 : Math.min(primaryAngleIdx, nextAngles.length - 1);
    setUploadedAngles(nextAngles);
    setPrimaryAngleIdx(nextPrimaryIdx);
    setSelectedFile(nextAngles[nextPrimaryIdx]?.file || null);
    setPreviewUrl(nextAngles[nextPrimaryIdx]?.url || "");
  };

  const handleSelectPrimaryAngle = (e, idx) => {
    e?.stopPropagation();
    if (!uploadedAngles[idx]) return;
    setPrimaryAngleIdx(idx);
    setSelectedFile(uploadedAngles[idx].file);
    setPreviewUrl(uploadedAngles[idx].url);
  };

  const handleRemoveAngle = (e, idx) => {
    e?.stopPropagation();
    const removed = uploadedAngles[idx];
    if (removed?.url) URL.revokeObjectURL(removed.url);
    const next = uploadedAngles.filter((_, i) => i !== idx);
    setUploadedAngles(next);
    if (next.length === 0) {
      setPrimaryAngleIdx(0);
      setSelectedFile(null);
      setPreviewUrl("");
      if (fileInputRef.current) fileInputRef.current.value = "";
    } else {
      const nextIdx = Math.min(primaryAngleIdx, next.length - 1);
      setPrimaryAngleIdx(nextIdx);
      setSelectedFile(next[nextIdx].file);
      setPreviewUrl(next[nextIdx].url);
    }
  };

  const handleClearImage = (e) => {
    e?.stopPropagation();
    uploadedAngles.forEach((a) => {
      if (a.url) URL.revokeObjectURL(a.url);
    });
    if (previewUrl && !uploadedAngles.some((a) => a.url === previewUrl)) {
      URL.revokeObjectURL(previewUrl);
    }
    setUploadedAngles([]);
    setPrimaryAngleIdx(0);
    setSelectedFile(null);
    setPreviewUrl("");
    if (fileInputRef.current) fileInputRef.current.value = "";
  };

  const handleGenerateTextPreview = async () => {
    const trimmed = textPrompt.trim();
    if (!trimmed) {
      setError({ message: "Enter a 3D object prompt first.", code: "EMPTY_PROMPT" });
      return;
    }
    if (backendState === "offline") {
      setError({ message: OFFLINE_MESSAGE, code: "BACKEND_OFFLINE" });
      return;
    }
    setError(null);
    setIsGeneratingPreview(true);
    try {
      const controller = new AbortController();
      const t = setTimeout(() => controller.abort(), 75000);
      const res = await fetch(`${API_BASE}/api/text-to-image`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ prompt: trimmed }),
        signal: controller.signal,
      });
      clearTimeout(t);
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        throw new Error(data.detail || `HTTP ${res.status}`);
      }
      if (!data.image_base64) {
        throw new Error("No preview image returned.");
      }

      const blobRes = await fetch(data.image_base64);
      const blob = await blobRes.blob();
      const file = new File([blob], "text_to_3d.png", { type: "image/png" });
      if (previewUrl) URL.revokeObjectURL(previewUrl);
      setSelectedFile(file);
      setPreviewUrl(URL.createObjectURL(file));
    } catch (err) {
      const isNetworkOffline =
        err instanceof TypeError || /failed to fetch|network/i.test(err.message || "");
      if (isNetworkOffline) setBackendState("offline");
      setError({
        message: isNetworkOffline
          ? OFFLINE_MESSAGE
          : err.name === "AbortError"
          ? "Preview generation timed out. Try again."
          : err.message || "Failed to generate 2D preview.",
        code: isNetworkOffline ? "BACKEND_OFFLINE" : "TEXT_TO_IMAGE_FAILED",
      });
    } finally {
      setIsGeneratingPreview(false);
    }
  };

  const pollJobStatus = (jobId) => {
    const check = async () => {
      try {
        const res = await fetch(`${API_BASE}/api/status/${jobId}`);
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const job = await res.json();
        setActiveJob(job);

        if (job.status === "completed" && job.result) {
          setIsGenerating(false);
          setMaterialPreset("original");
          setTintColor(null);
          setInspectOpen(false);
          setCompare2dOpen(false);
          setActiveModel(mapJobResultToModel(job.result));
          setExportOpen(false);
          void fetchHistory();
          void fetchHealth();
          return;
        }
        if (job.status === "failed") {
          setIsGenerating(false);
          setError({
            message: job.error || "3D generation failed.",
            code: job.error_code || "PIPELINE_ERROR",
          });
          void fetchHistory();
          void fetchHealth();
          return;
        }
        pollTimerRef.current = setTimeout(check, 800);
      } catch (err) {
        setIsGenerating(false);
        setError({
          message: `Connection lost while tracking generation: ${err.message}`,
          code: "NETWORK_ERROR",
        });
      }
    };
    void check();
  };

  const startGeneration = async (overrides = {}) => {
    if (!selectedFile) {
      setError({ message: "Select an image first.", code: "NO_IMAGE" });
      return;
    }

    if (backendState === "offline") {
      setError({ message: OFFLINE_MESSAGE, code: "BACKEND_OFFLINE" });
      return;
    }

    if (pollTimerRef.current) clearTimeout(pollTimerRef.current);
    setError(null);
    setExportOpen(false);
    setSettingsOpen(false);
    setAssetsOpen(false);
    setIsGenerating(true);
    setActiveJob({ current_stage: "queued", status: "queued" });

    const effDevice = overrides.deviceMode ?? deviceMode;
    const effRes = overrides.resolution ?? resolution;
    const effCpuFallback = overrides.allowCpuFallback ?? allowCpuFallback;

    try {
      const formData = new FormData();
      const primaryFile =
        createMode === "image" && uploadedAngles.length > 0
          ? uploadedAngles[primaryAngleIdx]?.file || selectedFile
          : selectedFile;
      formData.append("file", primaryFile);
      if (createMode === "image" && uploadedAngles.length > 1) {
        uploadedAngles.forEach((angle, idx) => {
          if (idx !== primaryAngleIdx && angle.file) {
            formData.append("extra_images", angle.file);
          }
        });
      }
      formData.append("repair_mesh", String(repairMesh));
      formData.append("target_size_mm", String(Number(targetSizeMm) || 100));
      formData.append("resolution", String(effRes));
      formData.append("device_mode", effDevice);
      formData.append("allow_cpu_fallback", String(effCpuFallback));

      const controller = new AbortController();
      const timeoutId = setTimeout(() => controller.abort(), 30000);
      const res = await fetch(`${API_BASE}/api/generate`, {
        method: "POST",
        body: formData,
        signal: controller.signal,
      });
      clearTimeout(timeoutId);

      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        throw new Error(data.detail || `HTTP ${res.status}`);
      }

      pollJobStatus(data.job_id);
    } catch (err) {
      setIsGenerating(false);
      setActiveJob(null);
      const isNetworkOffline =
        err instanceof TypeError || /failed to fetch|network/i.test(err.message || "");
      if (isNetworkOffline) {
        setBackendState("offline");
      }
      setError({
        message: isNetworkOffline
          ? OFFLINE_MESSAGE
          : err.name === "AbortError"
          ? "Request timed out uploading image."
          : err.message || "Failed to start generation.",
        code: isNetworkOffline
          ? "BACKEND_OFFLINE"
          : err.name === "AbortError"
          ? "TIMEOUT"
          : "REQUEST_FAILED",
      });
    }
  };

  const handleLoadHistoryJob = (job) => {
    if (job?.status === "completed" && job.result) {
      setError(null);
      setActiveJob(null);
      setExportOpen(false);
      setInspectOpen(false);
      setCompare2dOpen(false);
      setMaterialPreset("original");
      setTintColor(null);
      setAssetsOpen(false);
      setActiveModel(mapJobResultToModel(job.result));
    }
  };

  const handleDeleteJob = async (e, jobId) => {
    e.stopPropagation();
    try {
      const res = await fetch(`${API_BASE}/api/jobs/${jobId}`, { method: "DELETE" });
      if (!res.ok) return;
      setJobsHistory((prev) => prev.filter((j) => j.job_id !== jobId));
      if (activeModel?.job_id === jobId) {
        setActiveModel(null);
      }
    } catch {
      // Ignore network errors
    }
  };

  const loadQuickPreset = (preset) => {
    setError(null);
    setActiveJob(null);
    setExportOpen(false);
    setInspectOpen(false);
    setCompare2dOpen(false);
    setMaterialPreset("original");
    setTintColor(null);
    setAssetsOpen(false);
    setActiveModel({
      isPreset: true,
      job_id: preset.id,
      title: preset.name,
      dimensions_mm: preset.dimensions_mm,
      vertex_count: preset.vertex_count,
      face_count: preset.face_count,
      is_watertight: preset.is_watertight,
      file_sizes_bytes: preset.file_sizes_bytes,
      source_img: preset.preview || null,
      glb: preset.glb,
      downloads: {
        glb: preset.glb,
        obj: null,
        stl: null,
      },
    });
  };

  const handleResetToCreate = () => {
    setActiveModel(null);
    setExportOpen(false);
    setInspectOpen(false);
    setCompare2dOpen(false);
    setAssetsOpen(false);
    setError(null);
  };

  const handleToggleWireframe = () => {
    setWireframe((v) => !v);
  };

  const handleCameraPreset = (orbit) => {
    const v = viewerRef.current;
    if (!v) return;
    v.cameraOrbit = orbit;
    v.cameraTarget = "auto auto auto";
  };

  const handleSendToOctoPrint = async () => {
    if (!activeModel?.job_id || activeModel.isPreset) {
      setOctoFeedback({
        ok: false,
        text: "Generate a live 3D model first to send its STL to OctoPrint.",
      });
      return;
    }
    if (!octoUrl.trim() || !octoKey.trim()) {
      setOctoFeedback({
        ok: false,
        text: "Enter both your OctoPrint Server URL and API Key.",
      });
      return;
    }
    setOctoSending(true);
    setOctoFeedback(null);
    try {
      const res = await fetch(`${API_BASE}/api/print/octoprint`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          job_id: activeModel.job_id,
          octoprint_url: octoUrl.trim(),
          api_key: octoKey.trim(),
        }),
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        throw new Error(data.detail || `HTTP ${res.status}`);
      }
      setOctoFeedback({ ok: true, text: data.message || "Sent STL to OctoPrint." });
    } catch (err) {
      setOctoFeedback({
        ok: false,
        text: err.message || "Failed to connect to OctoPrint.",
      });
    } finally {
      setOctoSending(false);
    }
  };

  const handleCycleTheme = () => {
    setThemeIndex((i) => (i + 1) % VIEWER_THEMES.length);
  };

  const handleResetCamera = () => {
    const v = viewerRef.current;
    if (!v) return;
    v.cameraOrbit = "0deg 75deg 105%";
    v.cameraTarget = "auto auto auto";
    v.fieldOfView = "auto";
    if (typeof v.resetTurntableRotation === "function") {
      v.resetTurntableRotation(0);
    }
    if (typeof v.jumpCameraToGoal === "function") {
      v.jumpCameraToGoal();
    }
  };

  const handleFullscreen = () => {
    const el = viewportStageRef.current;
    if (!el) return;
    if (document.fullscreenElement) {
      document.exitFullscreen?.();
    } else {
      el.requestFullscreen?.();
    }
  };

  const completedJobs = jobsHistory.filter((j) => j.status === "completed" && j.result);
  const showViewport = Boolean(activeModel || isGenerating);
  const progressText =
    STAGE_COPY[activeJob?.current_stage] || "Reconstructing 3D mesh...";
  const activeTheme = VIEWER_THEMES[themeIndex];

  return (
    <div className="studio-shell">
      {/* Slim Left Icon Rail (64px) */}
      <aside className="studio-rail">
        <div className="rail-top">
          <div className="rail-logo" title="Transform2Shape">
            <Box size={20} />
          </div>

          <button
            type="button"
            className={`rail-btn ${!showViewport && !assetsOpen ? "active" : ""}`}
            onClick={handleResetToCreate}
            title="Create New 3D Model"
          >
            <Plus size={19} />
            <span>Create</span>
          </button>

          <button
            type="button"
            className={`rail-btn ${assetsOpen ? "active" : ""}`}
            onClick={() => {
              setAssetsOpen((v) => !v);
              setSettingsOpen(false);
            }}
            title="Assets & History"
          >
            <FolderOpen size={19} />
            <span>Assets</span>
          </button>
        </div>

        <div className="rail-bottom">
          <button
            type="button"
            className={`rail-btn ${settingsOpen ? "active" : ""}`}
            onClick={() => {
              setSettingsOpen((v) => !v);
              setAssetsOpen(false);
            }}
            title="Generation Settings"
          >
            <SlidersHorizontal size={19} />
            <span>Settings</span>
          </button>
        </div>
      </aside>

      {/* Main Studio Workspace */}
      <main className="studio-main">
        {/* Minimalist Top Bar */}
        <div className="top-bar">
          <div className="top-brand">
            <span>Transform2Shape</span>
          </div>

          <div className="top-right-group">
            {showViewport && !isGenerating && (
              <button
                type="button"
                className="btn-new-model"
                onClick={handleResetToCreate}
              >
                <Plus size={14} />
                New Model
              </button>
            )}

            <div
              className="ready-pill"
              title={
                backendState === "online"
                  ? "Connected to GPU backend"
                  : "GPU server offline — running interactive Demo Mode"
              }
            >
              <span className={`ready-dot ${backendState}`} />
              <span>
                {backendState === "online"
                  ? "Ready"
                  : backendState === "offline"
                  ? "Demo Mode"
                  : "Checking"}
              </span>
            </div>
          </div>
        </div>

        {/* Empty State (Create View) */}
        {!showViewport ? (
          <section className="create-stage">
            <div className="create-container">
              <h1 className="create-heading">What will you create in 3D?</h1>

              <div className="upload-card">
                <div className="mode-tabs">
                  <button
                    type="button"
                    className={`mode-tab ${createMode === "image" ? "active" : ""}`}
                    onClick={() => {
                      setCreateMode("image");
                      setError(null);
                    }}
                  >
                    <Upload size={14} />
                    Image to 3D
                  </button>
                  <button
                    type="button"
                    className={`mode-tab ${createMode === "text" ? "active" : ""}`}
                    onClick={() => {
                      setCreateMode("text");
                      setError(null);
                    }}
                  >
                    <Wand2 size={14} />
                    Text to 3D
                  </button>
                </div>

                {createMode === "text" && (
                  <div className="text-prompt-panel">
                    <div className="prompt-row">
                      <input
                        type="text"
                        className="prompt-input"
                        placeholder="Describe a single object (e.g. Vintage wooden chair)"
                        value={textPrompt}
                        onChange={(e) => setTextPrompt(e.target.value)}
                        onKeyDown={(e) => {
                          if (e.key === "Enter") void handleGenerateTextPreview();
                        }}
                      />
                      <button
                        type="button"
                        className="btn-preview-2d"
                        disabled={isGeneratingPreview || !textPrompt.trim()}
                        onClick={handleGenerateTextPreview}
                      >
                        {isGeneratingPreview ? (
                          <Loader2 size={14} className="spin" />
                        ) : (
                          <Sparkles size={14} />
                        )}
                        {isGeneratingPreview ? "Rendering..." : "Generate Preview"}
                      </button>
                    </div>

                    <div className="chip-row">
                      {TEXT_CHIPS.map((chip) => (
                        <button
                          key={chip}
                          type="button"
                          className="prompt-chip"
                          onClick={() => setTextPrompt(chip)}
                        >
                          {chip}
                        </button>
                      ))}
                    </div>
                  </div>
                )}

                {(createMode === "image" || previewUrl) && (
                  <div
                    className={`dropzone ${isDragging ? "dragging" : ""}`}
                    onClick={() =>
                      createMode === "image" && fileInputRef.current?.click()
                    }
                    onDragOver={(e) => {
                      e.preventDefault();
                      setIsDragging(true);
                    }}
                    onDragLeave={() => setIsDragging(false)}
                    onDrop={(e) => {
                      e.preventDefault();
                      setIsDragging(false);
                      handleFilesSelect(e.dataTransfer.files);
                    }}
                  >
                    <input
                      ref={fileInputRef}
                      type="file"
                      multiple={createMode === "image"}
                      accept="image/*"
                      hidden
                      onChange={(e) => handleFilesSelect(e.target.files)}
                    />

                    {previewUrl ? (
                      <div className="preview-wrap">
                        <img src={previewUrl} alt="Upload preview" className="preview-img" />
                        <button
                          type="button"
                          className="preview-remove"
                          onClick={handleClearImage}
                          title="Clear images"
                        >
                          <X size={14} />
                        </button>
                      </div>
                    ) : (
                      <>
                        <div className="dropzone-icon">
                          <Upload size={20} />
                        </div>
                        <div className="dropzone-title">
                          Drop 1–4 angle images, or click to browse
                        </div>
                        <div className="dropzone-sub">
                          PNG, JPG, or WEBP (Multi-Angle supported)
                        </div>
                      </>
                    )}
                  </div>
                )}

                {createMode === "image" && uploadedAngles.length > 0 && (
                  <div className="angle-strip">
                    {uploadedAngles.map((angle, idx) => (
                      <div
                        key={angle.id}
                        className={`angle-thumb-card ${idx === primaryAngleIdx ? "primary" : ""}`}
                        onClick={(e) => handleSelectPrimaryAngle(e, idx)}
                        title={
                          idx === primaryAngleIdx
                            ? "Primary View"
                            : "Click to set as Primary View"
                        }
                      >
                        <img src={angle.url} alt={`Angle ${idx + 1}`} />
                        {idx === primaryAngleIdx && (
                          <span className="angle-primary-badge">Primary View</span>
                        )}
                        <button
                          type="button"
                          className="angle-remove-btn"
                          onClick={(e) => handleRemoveAngle(e, idx)}
                          title="Remove angle"
                        >
                          <X size={10} />
                        </button>
                      </div>
                    ))}
                    {uploadedAngles.length < 4 && (
                      <button
                        type="button"
                        className="angle-add-btn"
                        onClick={() => fileInputRef.current?.click()}
                      >
                        <Plus size={15} />
                        <span>Add Angle</span>
                      </button>
                    )}
                  </div>
                )}

                {error && (
                  <div className="error-inline">
                    <span>{error.message}</span>
                    <div className="error-actions">
                      {selectedFile && (
                        <button
                          type="button"
                          className="btn-retry"
                          onClick={() => startGeneration()}
                        >
                          Retry
                        </button>
                      )}
                      {error.code === "CUDA_OOM" && (
                        <button
                          type="button"
                          className="btn-retry"
                          onClick={() =>
                            startGeneration({
                              deviceMode: "cpu",
                              resolution: 128,
                              allowCpuFallback: true,
                            })
                          }
                        >
                          Use CPU
                        </button>
                      )}
                    </div>
                  </div>
                )}

                <div className="create-actions">
                  <button
                    type="button"
                    className="btn-generate"
                    disabled={!selectedFile || isGenerating}
                    onClick={() => startGeneration()}
                  >
                    <Sparkles size={16} />
                    Generate 3D
                  </button>

                  <button
                    type="button"
                    className="btn-subtle-gear"
                    onClick={() => setSettingsOpen((v) => !v)}
                    title="Adjust target size, resolution, and watertight repair"
                  >
                    <SlidersHorizontal size={15} />
                    {targetSizeMm} mm
                  </button>
                </div>
              </div>

              {/* Compact Thumbnail Strip: Recent Models + Quick Presets */}
              <div className="strip-section">
                <div className="strip-header">
                  <span>
                    {completedJobs.length > 0 ? "Recent & Quick Presets" : "Quick Presets"}
                  </span>
                </div>

                <div className="thumb-grid">
                  {completedJobs.slice(0, 2).map((job) => (
                    <button
                      key={job.job_id}
                      type="button"
                      className="thumb-card"
                      onClick={() => handleLoadHistoryJob(job)}
                    >
                      <div className="thumb-media">
                        <img
                          src={`${API_BASE}${job.result.files?.preview_img || job.result.files?.input_img}`}
                          alt={cleanDisplayTitle(job.result.detected_object)}
                        />
                      </div>
                      <div className="thumb-name">
                        {cleanDisplayTitle(job.result.detected_object)}
                      </div>
                      <div className="thumb-tag">
                        {job.result.dimensions_mm?.join(" × ")} mm
                      </div>
                    </button>
                  ))}

                  {QUICK_PRESETS.map((preset) => (
                    <button
                      key={preset.id}
                      type="button"
                      className="thumb-card"
                      onClick={() => loadQuickPreset(preset)}
                    >
                      <div className="thumb-media">
                        {preset.preview ? (
                          <img src={preset.preview} alt={preset.name} />
                        ) : (
                          <Box size={22} />
                        )}
                      </div>
                      <div className="thumb-name">{preset.name}</div>
                      <div className="thumb-tag">{preset.tag}</div>
                    </button>
                  ))}
                </div>
              </div>
            </div>
          </section>
        ) : (
          /* Active 3D Studio Viewport */
          <section
            ref={viewportStageRef}
            className={`viewport-stage bg-${activeTheme} ${showGrid ? "has-grid" : ""}`}
          >
            {activeModel?.glb && (
              <model-viewer
                ref={viewerRef}
                src={activeModel.glb}
                alt={activeModel.title}
                camera-controls
                auto-rotate={autoRotate ? "" : undefined}
                shadow-intensity="1"
                exposure={String(lightExposure)}
              />
            )}

            {/* Top-Left Floating Translucent HUD Card */}
            {activeModel && !isGenerating && (
              <div className="hud-card">
                <h2 className="hud-title">{activeModel.title}</h2>
                <div className="hud-divider" />
                <div className="hud-rows">
                  <div className="hud-row">
                    <span className="hud-key">Topology</span>
                    <span className="hud-val">Triangle</span>
                  </div>
                  <div className="hud-row">
                    <span className="hud-key">Faces</span>
                    <span className="hud-val">
                      {activeModel.face_count != null
                        ? activeModel.face_count.toLocaleString()
                        : "—"}
                    </span>
                  </div>
                  <div className="hud-row">
                    <span className="hud-key">Vertices</span>
                    <span className="hud-val">
                      {activeModel.vertex_count != null
                        ? activeModel.vertex_count.toLocaleString()
                        : "—"}
                    </span>
                  </div>
                  <div className="hud-row">
                    <span className="hud-key">Size</span>
                    <span className="hud-val">
                      {activeModel.dimensions_mm?.join(" × ")} mm
                    </span>
                  </div>
                  <div className="hud-row">
                    <span className="hud-key">Printability</span>
                    <span className="hud-val">
                      {activeModel.is_watertight === null ? (
                        "Preset"
                      ) : (
                        <span className="print-status">
                          <span
                            className={`print-dot ${
                              activeModel.is_watertight ? "ok" : "warn"
                            }`}
                          />
                          {activeModel.is_watertight ? "Watertight" : "Open Edges"}
                        </span>
                      )}
                    </span>
                  </div>
                  <div className="hud-row">
                    <span className="hud-key">Print Est.</span>
                    <span className="hud-val">
                      {estimatePrint(activeModel.dimensions_mm)}
                    </span>
                  </div>
                  {activeModel.views_analyzed > 1 && (
                    <div className="hud-row">
                      <span className="hud-key">Views Analyzed</span>
                      <span className="hud-val">
                        {activeModel.views_analyzed} (Optimal Angle)
                      </span>
                    </div>
                  )}
                </div>
              </div>
            )}

            {/* Top-Right Material & Color Switcher Pill */}
            {activeModel && !isGenerating && (
              <div className="material-pill">
                <div className="swatch-row">
                  {MATERIAL_PRESETS.map((mat) => (
                    <button
                      key={mat.id}
                      type="button"
                      className={`mat-btn ${materialPreset === mat.id ? "active" : ""}`}
                      onClick={() => setMaterialPreset(mat.id)}
                    >
                      {mat.label}
                    </button>
                  ))}
                </div>
                <div className="swatch-row">
                  <button
                    type="button"
                    className={`tint-reset ${tintColor === null ? "active" : ""}`}
                    onClick={() => setTintColor(null)}
                    title="Reset tint color"
                  >
                    Reset
                  </button>
                  {COLOR_SWATCHES.map((sw) => (
                    <button
                      key={sw.value}
                      type="button"
                      className={`tint-dot ${tintColor === sw.value ? "active" : ""}`}
                      style={{ backgroundColor: sw.value }}
                      onClick={() => setTintColor(sw.value)}
                      title={sw.label}
                    />
                  ))}
                  <input
                    type="color"
                    className="tint-picker"
                    value={tintColor || "#A3E635"}
                    onChange={(e) => setTintColor(e.target.value)}
                    title="Custom tint color"
                  />
                </div>
              </div>
            )}

            {/* Source 2D Compare Picture-in-Picture */}
            {activeModel && !isGenerating && compare2dOpen && activeModel.source_img && (
              <div className="compare-pip">
                <div className="compare-pip-head">
                  <span>Source 2D</span>
                  <button
                    type="button"
                    className="icon-close"
                    onClick={() => setCompare2dOpen(false)}
                    title="Close 2D compare"
                  >
                    <X size={13} />
                  </button>
                </div>
                <img
                  src={activeModel.source_img}
                  alt="Source 2D input"
                  className="compare-pip-img"
                />
              </div>
            )}

            {/* Centered Progress Pill During Generation */}
            {isGenerating && (
              <div className="progress-pill-overlay">
                <div className="progress-pill">
                  <Loader2 size={18} className="spin" />
                  <span>{progressText}</span>
                </div>
              </div>
            )}

            {/* Error Toast inside Viewport */}
            {error && (
              <div className="error-toast">
                <span>{error.message}</span>
                <div className="error-actions">
                  {selectedFile && (
                    <button
                      type="button"
                      className="btn-retry"
                      onClick={() => startGeneration()}
                    >
                      Retry
                    </button>
                  )}
                  {error.code === "CUDA_OOM" && (
                    <button
                      type="button"
                      className="btn-retry"
                      onClick={() =>
                        startGeneration({
                          deviceMode: "cpu",
                          resolution: 128,
                          allowCpuFallback: true,
                        })
                      }
                    >
                      Use CPU
                    </button>
                  )}
                  <button
                    type="button"
                    className="icon-close"
                    onClick={() => setError(null)}
                    title="Dismiss"
                  >
                    <X size={14} />
                  </button>
                </div>
              </div>
            )}

            {/* Bottom-Center Floating Pill Toolbar */}
            {activeModel && !isGenerating && (
              <div className="bottom-toolbar-wrap">
                {inspectOpen && (
                  <div className="inspect-menu">
                    <div className="popover-head">
                      <span>Model Inspector</span>
                      <button
                        type="button"
                        className="icon-close"
                        onClick={() => setInspectOpen(false)}
                      >
                        <X size={13} />
                      </button>
                    </div>
                    <div className="field-group">
                      <span className="field-label">Camera Angle</span>
                      <div className="angle-grid">
                        {CAMERA_ANGLES.map((ang) => (
                          <button
                            key={ang.label}
                            type="button"
                            className="angle-btn"
                            onClick={() => handleCameraPreset(ang.orbit)}
                          >
                            {ang.label}
                          </button>
                        ))}
                      </div>
                    </div>
                    <div className="field-group">
                      <div className="light-slider-row">
                        <span>Light Brightness</span>
                        <span>{lightExposure.toFixed(2)}x</span>
                      </div>
                      <input
                        type="range"
                        min="0.5"
                        max="2.5"
                        step="0.05"
                        className="light-slider"
                        value={lightExposure}
                        onChange={(e) => setLightExposure(Number(e.target.value))}
                      />
                    </div>
                  </div>
                )}

                {exportOpen && (
                  <div className="export-menu">
                    {activeModel.downloads?.glb && (
                      <a
                        href={activeModel.downloads.glb}
                        download={`${activeModel.title
                          .toLowerCase()
                          .replace(/[^a-z0-9]+/g, "_")}.glb`}
                        className="export-item"
                        onClick={() => setExportOpen(false)}
                      >
                        <span>.GLB</span>
                        <span className="export-meta">
                          {formatBytes(activeModel.file_sizes_bytes?.glb) || "Viewer"}
                        </span>
                      </a>
                    )}
                    {activeModel.downloads?.obj && (
                      <a
                        href={activeModel.downloads.obj}
                        download="model.obj"
                        className="export-item"
                        onClick={() => setExportOpen(false)}
                      >
                        <span>.OBJ</span>
                        <span className="export-meta">
                          {formatBytes(activeModel.file_sizes_bytes?.obj)}
                        </span>
                      </a>
                    )}
                    {activeModel.downloads?.stl && (
                      <a
                        href={activeModel.downloads.stl}
                        download="model.stl"
                        className="export-item"
                        title="3D-printable geometry-only format (STL does not store vertex colors)"
                        onClick={() => setExportOpen(false)}
                      >
                        <span>.STL</span>
                        <span className="export-meta">
                          {formatBytes(activeModel.file_sizes_bytes?.stl)}
                          <Info size={13} />
                        </span>
                      </a>
                    )}
                  </div>
                )}

                <div className="bottom-toolbar">
                  <button
                    type="button"
                    className={`tool-icon-btn ${autoRotate ? "active" : ""}`}
                    onClick={() => setAutoRotate((v) => !v)}
                    title="Toggle Auto-Rotate"
                  >
                    <RotateCw size={17} />
                  </button>

                  <button
                    type="button"
                    className={`tool-icon-btn ${wireframe ? "active" : ""}`}
                    onClick={handleToggleWireframe}
                    title="Toggle Wireframe"
                  >
                    <Grid3x3 size={17} />
                  </button>

                  <button
                    type="button"
                    className={`tool-icon-btn ${showGrid ? "active" : ""}`}
                    onClick={() => setShowGrid((v) => !v)}
                    title="Toggle Grid"
                  >
                    <LayoutGrid size={17} />
                  </button>

                  <button
                    type="button"
                    className="tool-icon-btn"
                    onClick={handleCycleTheme}
                    title={`Background / Lighting (${activeTheme})`}
                  >
                    <Sun size={17} />
                  </button>

                  <button
                    type="button"
                    className={`tool-icon-btn ${inspectOpen ? "active" : ""}`}
                    onClick={() => {
                      setInspectOpen((v) => !v);
                      setExportOpen(false);
                    }}
                    title="Inspect (Camera & Lighting)"
                  >
                    <Eye size={17} />
                  </button>

                  {activeModel.source_img && (
                    <button
                      type="button"
                      className={`tool-icon-btn ${compare2dOpen ? "active" : ""}`}
                      onClick={() => setCompare2dOpen((v) => !v)}
                      title="Compare 2D"
                    >
                      <ImageIcon size={17} />
                    </button>
                  )}

                  <button
                    type="button"
                    className="tool-icon-btn"
                    onClick={handleResetCamera}
                    title="Reset Camera"
                  >
                    <Compass size={17} />
                  </button>

                  <button
                    type="button"
                    className="tool-icon-btn"
                    onClick={handleFullscreen}
                    title={isFullscreen ? "Exit Fullscreen" : "Fullscreen"}
                  >
                    {isFullscreen ? <Minimize2 size={17} /> : <Maximize2 size={17} />}
                  </button>

                  <div className="toolbar-sep" />

                  <button
                    type="button"
                    className="btn-print-pill"
                    onClick={() => {
                      setOctoFeedback(null);
                      setPrintOpen(true);
                      setExportOpen(false);
                      setInspectOpen(false);
                    }}
                    title="3D Printer Bed Check & OctoPrint"
                  >
                    <Printer size={15} />
                    3D Print
                  </button>

                  <button
                    type="button"
                    className="btn-export"
                    onClick={() => {
                      setExportOpen((v) => !v);
                      setInspectOpen(false);
                    }}
                  >
                    <Download size={15} />
                    Export
                  </button>
                </div>
              </div>
            )}
          </section>
        )}
      </main>

      {/* Assets Drawer (History + Quick Presets) */}
      {assetsOpen && (
        <aside className="assets-drawer">
          <div className="popover-head">
            <span>Assets</span>
            <button
              type="button"
              className="icon-close"
              onClick={() => setAssetsOpen(false)}
              title="Close Assets"
            >
              <X size={15} />
            </button>
          </div>

          <div className="drawer-list">
            {completedJobs.map((job) => (
              <div
                key={job.job_id}
                className={`asset-row ${
                  activeModel?.job_id === job.job_id ? "active" : ""
                }`}
                onClick={() => handleLoadHistoryJob(job)}
              >
                <img
                  src={`${API_BASE}${job.result.files?.preview_img || job.result.files?.input_img}`}
                  alt={job.filename}
                  className="asset-thumb"
                />
                <div className="asset-info">
                  <div className="asset-name">
                    {cleanDisplayTitle(job.result.detected_object)}
                  </div>
                  <div className="asset-sub">
                    {job.result.dimensions_mm?.join(" × ")} mm
                  </div>
                </div>
                <button
                  type="button"
                  className="asset-del"
                  onClick={(e) => handleDeleteJob(e, job.job_id)}
                  title="Delete asset"
                >
                  <Trash2 size={14} />
                </button>
              </div>
            ))}

            {QUICK_PRESETS.map((preset) => (
              <div
                key={preset.id}
                className={`asset-row ${activeModel?.job_id === preset.id ? "active" : ""}`}
                onClick={() => loadQuickPreset(preset)}
              >
                {preset.preview ? (
                  <img
                    src={preset.preview}
                    alt={preset.name}
                    className="asset-thumb"
                  />
                ) : (
                  <div className="asset-thumb">
                    <Box size={18} />
                  </div>
                )}
                <div className="asset-info">
                  <div className="asset-name">{preset.name}</div>
                  <div className="asset-sub">{preset.tag}</div>
                </div>
              </div>
            ))}
          </div>
        </aside>
      )}

      {/* Settings Popover (Hidden by default) */}
      {settingsOpen && (
        <div className="settings-popover">
          <div className="popover-head">
            <span>Generation Settings</span>
            <button
              type="button"
              className="icon-close"
              onClick={() => setSettingsOpen(false)}
              title="Close Settings"
            >
              <X size={15} />
            </button>
          </div>

          <div className="field-group">
            <label className="field-label" htmlFor="setting-size-mm">
              Target Size (mm)
            </label>
            <input
              id="setting-size-mm"
              type="number"
              min="1"
              max="5000"
              step="1"
              className="field-input"
              value={targetSizeMm}
              onChange={(e) => setTargetSizeMm(e.target.value)}
            />
          </div>

          <div className="field-group">
            <label className="field-label" htmlFor="setting-resolution">
              Resolution
            </label>
            <select
              id="setting-resolution"
              className="field-select"
              value={resolution}
              onChange={(e) => setResolution(Number(e.target.value))}
            >
              <option value={0}>Auto</option>
              <option value={128}>128 (Fast)</option>
              <option value={160}>160 (Balanced)</option>
              <option value={192}>192 (High Detail)</option>
            </select>
          </div>

          <div className="field-group">
            <label className="field-label" htmlFor="setting-device">
              Device
            </label>
            <select
              id="setting-device"
              className="field-select"
              value={deviceMode}
              onChange={(e) => setDeviceMode(e.target.value)}
            >
              <option value="auto">Auto</option>
              <option value="cuda">GPU (CUDA)</option>
              <option value="cpu">CPU</option>
            </select>
          </div>

          <label className="toggle-row">
            <span>Watertight Mesh Repair</span>
            <input
              type="checkbox"
              checked={repairMesh}
              onChange={(e) => setRepairMesh(e.target.checked)}
            />
          </label>

          <label className="toggle-row">
            <span>CPU Fallback on OOM</span>
            <input
              type="checkbox"
              checked={allowCpuFallback}
              onChange={(e) => setAllowCpuFallback(e.target.checked)}
            />
          </label>
        </div>
      )}

      {/* 3D Print & Print-Bed Readiness Modal */}
      {printOpen && activeModel && (
        <div className="modal-backdrop" onClick={() => setPrintOpen(false)}>
          <div className="print-modal" onClick={(e) => e.stopPropagation()}>
            <div className="popover-head">
              <span>3D Print &amp; Printer Integration</span>
              <button
                type="button"
                className="icon-close"
                onClick={() => setPrintOpen(false)}
              >
                <X size={15} />
              </button>
            </div>

            <div className="field-group">
              <label className="field-label" htmlFor="printer-profile">
                Printer Profile
              </label>
              <select
                id="printer-profile"
                className="field-select"
                value={printerId}
                onChange={(e) => setPrinterId(e.target.value)}
              >
                {PRINTER_PROFILES.map((p) => (
                  <option key={p.id} value={p.id}>
                    {p.name}
                  </option>
                ))}
              </select>
            </div>

            {(() => {
              const profile =
                PRINTER_PROFILES.find((p) => p.id === printerId) || PRINTER_PROFILES[0];
              const dims = activeModel.dimensions_mm || [0, 0, 0];
              const fitsBed =
                dims[0] <= profile.bed[0] &&
                dims[1] <= profile.bed[1] &&
                dims[2] <= profile.bed[2];
              const isWatertight = activeModel.is_watertight !== false;
              const stlReady = Boolean(activeModel.downloads?.stl);
              return (
                <div className="readiness-grid">
                  <div className="readiness-row">
                    <span className="hud-key">Build Plate ({dims.join("×")} mm)</span>
                    <span className={`readiness-badge ${fitsBed ? "ok" : "warn"}`}>
                      {fitsBed ? <CheckCircle2 size={14} /> : <AlertTriangle size={14} />}
                      {fitsBed ? "Fits Build Plate" : "Exceeds Bed"}
                    </span>
                  </div>
                  <div className="readiness-row">
                    <span className="hud-key">Geometry Manifold</span>
                    <span className={`readiness-badge ${isWatertight ? "ok" : "warn"}`}>
                      {isWatertight ? <CheckCircle2 size={14} /> : <AlertTriangle size={14} />}
                      {isWatertight ? "Watertight Manifold" : "Open Edges"}
                    </span>
                  </div>
                  <div className="readiness-row">
                    <span className="hud-key">Print File</span>
                    <span className={`readiness-badge ${stlReady ? "ok" : "warn"}`}>
                      {stlReady ? <CheckCircle2 size={14} /> : <AlertTriangle size={14} />}
                      {stlReady ? "STL Ready" : "Preset GLB Only"}
                    </span>
                  </div>
                  <div className="readiness-row">
                    <span className="hud-key">Print Estimate</span>
                    <span className="hud-val">{estimatePrint(dims)}</span>
                  </div>
                </div>
              );
            })()}

            <div className="octo-box">
              <div className="field-label">Send to OctoPrint (Live Network Printer)</div>
              <input
                type="url"
                className="field-input"
                placeholder="OctoPrint URL (e.g. http://octopi.local)"
                value={octoUrl}
                onChange={(e) => setOctoUrl(e.target.value)}
              />
              <input
                type="password"
                className="field-input"
                placeholder="OctoPrint Application API Key"
                value={octoKey}
                onChange={(e) => setOctoKey(e.target.value)}
              />
              <button
                type="button"
                className="btn-modal-secondary"
                disabled={octoSending || !activeModel.downloads?.stl}
                onClick={handleSendToOctoPrint}
              >
                {octoSending ? <Loader2 size={14} className="spin" /> : <Send size={14} />}
                {octoSending ? "Sending STL..." : "Send to OctoPrint"}
              </button>
              {octoFeedback && (
                <div className={`octo-status ${octoFeedback.ok ? "ok" : "err"}`}>
                  {octoFeedback.text}
                </div>
              )}
            </div>

            <div className="modal-actions">
              <a
                href={activeModel.downloads?.stl || activeModel.downloads?.glb}
                download={
                  activeModel.downloads?.stl
                    ? `transform2shape_${activeModel.job_id}.stl`
                    : `${activeModel.title.toLowerCase().replace(/[^a-z0-9]+/g, "_")}.glb`
                }
                className="btn-modal-primary"
              >
                <Download size={14} />
                {activeModel.downloads?.stl ? "Download Print-Ready STL" : "Download GLB"}
              </a>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

export default App;
