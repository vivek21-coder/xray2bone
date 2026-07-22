# xray2bone

Reconstruct a 3D bone mesh from plain 2D X-rays.

You give the model a frontal (AP) X-ray, optionally add a lateral view, and it
predicts an occupancy field that gets turned into a downloadable GLB mesh. There
is a small web app on top so you can drag in an image and rotate the result in
the browser.

I built this to teach myself how single/biplanar-view 3D reconstruction actually
works end to end, from generating training data out of CT scans all the way to
serving a model behind a web UI. It is a research/learning project, not a
medical device, so please don't use it for anything clinical.

## How it works

The model is a neural implicit occupancy network inspired by the X2BR paper
(*High-Fidelity 3D Bone Reconstruction from Biplanar X-rays*, 2025):

```
AP X-ray  (1, 224, 224) ─┐
                         ├─ shared ConvNeXt encoder ─→ fused features ─→ implicit decoder ─→ occupancy(x,y,z)
LAT X-ray (1, 224, 224) ─┘
```

- A ConvNeXt encoder turns each X-ray into a 1024-dim feature vector. The AP and
  LAT views share weights and are fused before decoding.
- The decoder is point-based rather than a voxel grid: you feed it a 3D query
  point and it returns the probability that bone occupies that point. It uses
  conditional batch norm to condition on the image features and DenseNet-style
  blocks in the trunk.
- At inference the field is sampled on a 64³ grid and run through marching cubes
  to get a mesh.

Training samples 2048 points per step (half near the bone surface, half uniform
random) and optimises a binary cross-entropy occupancy loss. Dice on the dense
64³ grid is used for validation.

## Layout

| Directory | What's in it |
|---|---|
| `frontend/` | React + TypeScript + Vite app. Upload an X-ray, view the GLB with `<model-viewer>`. |
| `backend/` | FastAPI service exposing `POST /api/predict`. Bridges the UI and the model. |
| `model/` | Network (`X2BRBiplanarModel`), dataset loader, losses, training and inference scripts. |
| `data_factory/` | Turns CT scans from the CADS dataset into paired (X-ray, voxel) training samples. |
| `notebooks/` | Scratch notebooks for data exploration. |

## Getting started

### Requirements

- Python 3.11+
- Node 18+ (for the frontend)
- A trained checkpoint at `model/checkpoints/best.pt` (train your own, see below)

### Backend

```bash
pip install -r requirements.txt
python -m backend.main          # serves on http://0.0.0.0:8000
```

### Frontend

```bash
cd frontend
npm install
npm run dev                     # Vite dev server, proxies /api to :8000
```

Open the dev server URL, drop in an AP X-ray, and you'll get a rotatable 3D
mesh plus a GLB download.

### Inference from the command line

```bash
# AP + lateral pair
python -m model.inference --ap xray_ap.png --lat xray_lat.png

# AP only
python -m model.inference --ap xray_ap.png

# Whole directory (matched by _ap / _lat suffixes)
python -m model.inference --input-dir test_images/ --output-dir out/
```

## Training your own model

The dataset is built from [CADS](https://huggingface.co/datasets/CADS-dataset),
which aggregates CT scans with bone segmentation labels. `data_factory` downloads
the CT volumes, renders digitally reconstructed radiographs (DRRs) as the X-ray
inputs, and voxelises the bone masks into 64³ occupancy targets.

```bash
# Build the dataset (downloads + renders in batches)
python data_factory/build_dataset.py --output-dir ./training_data

# Train
python -m model.train --epochs 200 --batch-size 4

# Resume from a checkpoint
python -m model.train --resume model/checkpoints/best.pt
```

DRRs are rendered from the full CT (soft tissue included), so they look closer to
real X-rays than a bone-only projection would. Real X-rays are run through a
percentile-normalisation step at inference to bring them into a similar range;
you can toggle this in the UI or with `--no-preprocess` for synthetic inputs.

## Notes and limitations

- Trained on CT-derived DRRs, so real clinical X-rays are out of distribution and
  results vary. The preprocessing step helps but doesn't close the gap fully.
- Output resolution is capped by the 64³ training grid.
- Single-view (AP only) works but is understandably less accurate than biplanar.

## Acknowledgements

- The architecture follows the ideas in the X2BR paper on high-fidelity biplanar
  bone reconstruction; the biplanar shared-encoder fusion here is my own take on it.
- Training data comes from the [CADS dataset](https://huggingface.co/datasets/CADS-dataset).
- Early work on the data pipeline and experiments was done together with
  [Saurabh](https://github.com/Saurabh-66). Thanks for the help.

## License

MIT. See [LICENSE](LICENSE).
