# xray2bone

Reconstruct a 3D bone mesh from plain 2D X-rays.

## Brief idea

A CT scan gives you the full 3D shape of someone's bones, but it costs more, is
not available everywhere, and puts the patient through a much higher radiation
dose than a normal radiograph. A plain X-ray is cheap and quick but flattens
everything into a single projection. This project tries to get part of the way
back: take one frontal (AP) X-ray, optionally a lateral view too, and predict the
3D bone volume behind it as a downloadable GLB mesh.

There is a small web app on top so you can drag in an image and rotate the result
in the browser. I built this mostly to teach myself how single and biplanar-view
3D reconstruction works end to end, from turning CT scans into training data all
the way to serving a model behind a web UI. It is a research and learning
project, not a medical device, so please don't use it for anything clinical.

## Model architecture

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
  to get the mesh.

## Training details

Training samples random 3D points each step and asks the decoder to classify
whether each one sits inside bone, supervised against the voxel ground truth.

| Setting | Value |
|---|---|
| Query points / sample | 2048 (half near the bone surface, half uniform random) |
| Loss | Binary cross-entropy on occupancy logits |
| Optimiser | AdamW, weight decay 1e-4 |
| Learning rate | 1e-4, cosine-annealed down to 1e-6 |
| Batch size | 4 |
| Epochs | 200 |
| Precision | Mixed (AMP) |
| Voxel resolution | 64³ |
| X-ray resolution | 224×224 |

Half the points are drawn near occupied voxels because bone only fills roughly
3-5% of the volume, so uniform sampling alone would barely ever hit it.
Validation measures volumetric Dice on the full dense 64³ grid, and the best
checkpoint is kept by Dice. Every few epochs the run also dumps the validation
X-rays as PNGs and the predicted mesh as a GLB so you can eyeball progress.

### Results

The network has about 43.8M parameters and was trained on roughly 84k paired
samples, with 22k held out for validation. The best run reached a volumetric
Dice of 0.64 on the held-out split after 88 epochs (batch size 16). That is a
decent shape match for a 64³ grid, though the surface is still coarse and thin
structures like ribs suffer the most.

## Dataset

The data is built from [CADS](https://huggingface.co/datasets/CADS-dataset),
which aggregates CT scans with unified bone segmentation labels. `data_factory`
pulls the subsets that contain bone, renders digitally reconstructed radiographs
(DRRs) as the X-ray inputs, and voxelises the bone masks into 64³ occupancy
targets.

| Subset | Content | Scans |
|---|---|---|
| `0037_totalsegmentator` | Full-body CTs, all bones | 1,203 |
| `0010_verse` | Vertebra CTs, spine | 450 |
| `0013_ribfrac` | Rib CTs, ribs and chest | 360 |

DRRs are rendered from the full CT with soft tissue included, so they look closer
to a real X-ray than a bone-only projection would. Each subject produces AP and
lateral projections with a little angular jitter for augmentation.

## Usage

### Requirements

- Python 3.11+
- Node 18+ (for the frontend)
- A trained checkpoint at `model/checkpoints/best.pt` (train your own, see below)

### Run the web app

```bash
# Backend
pip install -r requirements.txt
python -m backend.main          # serves on http://0.0.0.0:8000

# Frontend (separate terminal)
cd frontend
npm install
npm run dev                     # Vite dev server, proxies /api to :8000
```

Open the dev server URL, drop in an AP X-ray, and you'll get a rotatable 3D mesh
plus a GLB download.

### Inference from the command line

```bash
# AP + lateral pair
python -m model.inference --ap xray_ap.png --lat xray_lat.png

# AP only
python -m model.inference --ap xray_ap.png

# Whole directory (matched by _ap / _lat suffixes)
python -m model.inference --input-dir test_images/ --output-dir out/
```

Real X-rays get a percentile-normalisation step at inference to bring them into a
similar range as the synthetic DRRs. Toggle it in the UI or with `--no-preprocess`
for inputs that are already DRR-like.

### Train your own model

```bash
# Build the dataset (downloads + renders in batches)
python data_factory/build_dataset.py --output-dir ./training_data

# Train
python -m model.train --epochs 200 --batch-size 4

# Resume from a checkpoint
python -m model.train --resume model/checkpoints/best.pt
```

## Project structure

| Directory | What's in it |
|---|---|
| `frontend/` | React + TypeScript + Vite app. Upload an X-ray, view the GLB with `<model-viewer>`. |
| `backend/` | FastAPI service exposing `POST /api/predict`. Bridges the UI and the model. |
| `model/` | Network (`X2BRBiplanarModel`), dataset loader, losses, training and inference scripts. |
| `data_factory/` | Turns CT scans from the CADS dataset into paired (X-ray, voxel) training samples. |
| `notebooks/` | Scratch notebooks for data exploration. |

## Technical insights

A few things I found interesting while building this:

- **Point-based occupancy beats a voxel grid for memory.** Because the decoder is
  queried at arbitrary 3D points, GPU memory scales with the number of sampled
  points rather than with output resolution cubed. You train on 2048 points and
  only pay for the dense 64³ grid at inference time.
- **Class imbalance is the whole game.** Bone is a few percent of the volume, so
  balanced near-surface sampling matters far more than the exact network depth.
- **Conditional batch norm is doing the conditioning.** Rather than concatenating
  image features onto every point, the encoder features modulate the decoder's
  normalisation layers, which keeps the point MLP small.
- **DRRs vs real X-rays is the hard boundary.** The model trains on clean
  synthetic projections; real radiographs have scatter, collimation and different
  intensity curves, which is why the preprocessing step exists and why results on
  real images are hit and miss.

## References

- X2BR: *High-Fidelity 3D Bone Reconstruction from Biplanar X-rays* (2025), the
  implicit-occupancy approach this model is based on.
- ConvNeXt, used as the image encoder.
- [CADS dataset](https://huggingface.co/datasets/CADS-dataset) for the CT volumes
  and bone segmentations.
- [TotalSegmentator](https://github.com/wasserth/TotalSegmentator), used in the
  data pipeline.

## Acknowledgements

Early work on the data pipeline and experiments was done together with
[Saurabh](https://github.com/Saurabh-66). Thanks for the help.

## License

MIT. See [LICENSE](LICENSE).
