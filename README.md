# Transform2Shape – AI-Powered Image to 3D Model Generation

[![Live Prototype](https://img.shields.io/badge/Live%20Prototype-Vercel%20URL%20Here-a3e635?style=for-the-badge)](https://your-vercel-app.vercel.app)
[![Demo Video](https://img.shields.io/badge/Demo%20Video-Watch%20Walkthrough-3b82f6?style=for-the-badge)](https://your-demo-video-url.com)

> **Innovex Challenge CS-02** • **SimplyOne Tech** • **Team SEMANTIC SHIFT** (Leader: **SETHUKAMAL P G**)

Transform2Shape converts a single 2D object photo (PNG/JPG/WEBP) into an interactive, watertight-checked, millimeter-scaled 3D model ready for web visualization and 3D printing — complete with automatic fallback to interactive **Demo Mode** presets when the GPU backend is offline.

---

## Key Features

- **Image Upload & Validation** — Drag-and-drop PNG/JPG/WEBP upload with EXIF orientation correction and instant preview.
- **Object Recognition (`YOLOv8n`)** — Automatically identifies the uploaded object and confidence score on CPU without blocking reconstruction on custom objects.
- **Background Removal (`rembg`)** — Isolates and proportionally centers the foreground subject onto a neutral `512×512` studio canvas.
- **AI 3D Reconstruction (`TripoSR`)** — Feedforward single-image 3D mesh generation with vertex colors, tuned for 6 GB NVIDIA laptop GPUs (`chunk_size=2048`, `resolution=192`, OOM auto-retry, and CPU fallback).
- **Automatic Mesh Repair & Scaling (`Trimesh`)** — Degenerate triangle cleanup, normal & winding correction, optional hole filling, watertightness inspection, and real-world millimeter scaling.
- **Interactive 3D Studio Viewer** — Dark minimalist Meshy-inspired workspace with orbit, zoom, pan, wireframe overlay, floor grid, lighting/backdrop themes, camera reset, fullscreen, and floating geometry HUD.
- **Multi-Format Export** — Download `.GLB` (viewer & web), `.OBJ` (3D workflows with vertex colors), and 3D-printable `.STL` (geometry-only).

---

## System Architecture & Tech Stack

```text
React 19 + Vite + @google/model-viewer (Vercel)
        │
        ├── Offline / Demo Mode ──▶ /samples/chair.glb + Quick Presets
        │
        └── HTTPS (Cloudflare Tunnel) ──▶ FastAPI Backend (api.py)
                                            ├── YOLOv8n (CPU Object Detection)
                                            ├── rembg u2net (CPU Background Removal)
                                            ├── TripoSR + PyTorch CUDA + PyMCubes (3D Mesh)
                                            └── Trimesh (Repair, mm Scaling, GLB/OBJ/STL Export)
```

- **Frontend:** React 19, Vite, `@google/model-viewer`, `lucide-react`
- **Backend:** Python 3.13, FastAPI, Uvicorn
- **AI & Geometry:** PyTorch (`2.6.0+cu124`), TripoSR (`stabilityai/TripoSR`), Ultralytics YOLOv8n, `rembg` (`CPUExecutionProvider`), `PyMCubes`, `Trimesh`

---

## Windows PowerShell Setup & Run Instructions

### 1. Backend Setup & Startup (`http://127.0.0.1:8000`)

```powershell
cd E:\Transform2Shape\TripoSR
python -m venv venv
.\venv\Scripts\Activate.ps1

# Install PyTorch CUDA + dependencies
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt

# Start the FastAPI server
uvicorn api:app --host 0.0.0.0 --port 8000
```

### 2. Frontend Setup & Startup (`http://127.0.0.1:5173`)

```powershell
cd E:\Transform2Shape\TripoSR\frontend
npm install
copy ..\..\.env.example .env
npm run dev
```

Open **http://127.0.0.1:5173** in your browser.

---

## Vercel + Cloudflare Tunnel Deployment

1. **Deploy Frontend on Vercel:**
   - Set **Root Directory** to `TripoSR/frontend`.
   - Framework Preset: **Vite** (`npm run build`, output directory `dist`).
   - Add Environment Variable `VITE_API_URL` pointing to your Cloudflare Tunnel URL (optional — if unset or offline, the app runs seamlessly in **Demo Mode** with the bundled TripoSR Chair sample and Quick Presets).
2. **Expose Local GPU Backend via Cloudflare Tunnel:**
   ```powershell
   cloudflared tunnel --url http://127.0.0.1:8000
   ```
   Copy the generated `https://*.trycloudflare.com` URL into Vercel's `VITE_API_URL` setting and redeploy.
