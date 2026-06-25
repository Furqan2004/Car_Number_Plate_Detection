# ANPR React Control Panel

This is the front-end client interface built with React and Vite. It connects to the ANPR FastAPI backend, allowing single frame, camera streaming, and video file processing.

## Features
- **Sleek UI Dashboard**: Interactive system diagnostics.
- **Single Frame View**: Compare original and processed inputs side-by-side.
- **Camera Streams**: Accesses mobile/webcam cameras via the browser's `navigator.mediaDevices.getUserMedia` API.
- **Sequential Framerate Queue**: Captures frames on an offscreen canvas and uploads them to `/process-realtime-frame` in order to prevent frame loss.
- **Automatic Downloads**: Downloads processed AVI outputs when streaming is stopped or video processing completes.

---

## Setup & Development

1. Install dependencies:
   ```bash
   npm install
   ```
2. Configure `.env`:
   ```env
   VITE_API_URL=http://localhost:8000
   ```
3. Launch development server:
   ```bash
   npm run dev
   ```
4. Build for production:
   ```bash
   npm run build
   ```

---

## Docker Deployment
Compile assets and serve using a production Nginx container:
```bash
docker build -t anpr-frontend .
docker run -p 80:80 anpr-frontend
```
