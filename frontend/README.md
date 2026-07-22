# xray2bone frontend

React + TypeScript + Vite app for the xray2bone project. Upload an AP (and
optional lateral) X-ray, send it to the backend, and view the returned GLB mesh
with `<model-viewer>`.

```bash
npm install
npm run dev      # dev server; /api, /uploads and /outputs proxy to :8000
npm run build    # production build into dist/
npm run lint
```

The backend (`python -m backend.main`) needs to be running for predictions to
work. See the [project README](../README.md) for the full setup.
