# ClaimVen image V5 research benchmark

The existing detectors remain unchanged. This experiment evaluates a frozen
[Detectra OpenFake checkpoint](https://huggingface.co/s-gehring/detectra-openfake)
for noncommercial research (CC BY-NC 4.0). The model trained on OpenFake, so
OpenFake results describe performance within a known source. Pretraining
overlap with other sources is unknown. No training or release took place.

## Results on matching images

| Source | Images | V4 accuracy | Specialist accuracy | Generated detected | Photos flagged |
| --- | ---: | ---: | ---: | ---: | ---: |
| CIFAKE | 256 | 87.50% | 50.00% | 0/128 | 0/128 |
| OpenFake | 128 | 54.69% | 82.81% | 44/64 | 2/64 |
| GenImage subset | 128 | 86.72% | 90.63% | 52/64 | 0/64 |
| Extra OpenFake previews | 32 | unavailable | 84.38% | 15/19 | 1/13 |

GenImage uses 64 photos, 32 Midjourney and 32 Wukong images from one validation
shard in the previously reviewed V4 holdout. The last two rows are separate
diagnostics. On the original 384 images the specialist alone scored 60.94%.
It detected 23 of the 42 generated OpenFake images missed by both V3 and V4.
V3 CPU replay reproduced the original aggregate confusion matrix. Individual
scores may differ from the Colab run.

## Resolution hypothesis

Use V3 for images with a shortest side of 64 pixels or less and the specialist
otherwise. The 384-image estimate adds the original V3 CIFAKE confusion matrix
to the specialist OpenFake counts after verifying every image size. It yields
352/384 correct, 166/192 generated detected and 6/192 photos flagged. This
post-hoc calculation cannot establish generalization because size perfectly
separates these two datasets. It does not test a running combined detector.

Before considering release, freeze the routing rule and cutoffs, then run both
models on fresh, source-disjoint images at native size and after downscaling,
upscaling and JPEG compression. Keep all variants of an original in the same
group. Report false flags, recall, accuracy and uncertainty by source,
generator and size. Count each original only once for independent sample
counts. Verify licensing before using any external checkpoint in the product.

## Reproduce locally

Requires the original trusted V3 and V4 experiment bundles, V3 data pack,
cached embeddings and DINO weights, local OpenFake previews and V4 validation
shard. The specialist is downloaded on first use and checked by SHA-256.
V4 uses 0.5 and the specialist uses 0.95 throughout.

```powershell
.\.venv\Scripts\python.exe -m evaluation.image_paired_audit
.\.venv\Scripts\python.exe -m evaluation.image_v5
.\.venv\Scripts\python.exe -m evaluation.image_v5_transfer
.\.venv\Scripts\python.exe -m evaluation.image_v5_compare
```

The report is written to `artifacts/experiments/image-v5/comparison.json`.

## Implemented hybrid and external diagnostic

The research router lives in `evaluation/image_v5_hybrid.py`. It runs the V3
fusion pipeline from raw images when the shorter side is at most 64 pixels.
Other images go to Detectra. The decision cutoffs are 0.5 and 0.95 respectively.
The raw branch scores have different meanings. They are not a shared confidence
scale. The V3 scikit-learn artifact was created with 1.6.1 and replayed on
1.9.1. Its confusion matrix was reproduced locally. Use the original version
for a future production export.

The [external collection](https://huggingface.co/datasets/eddyfox8812/ai-vs-real-2k-images)
is pinned to revision `57609fdb2c9d0893f5bdc7181d09fead498e80e5`.
The sample includes files from both of the publisher's partitions because
neither partition was used to fit this router. The manifest uses hash order
within each class to select 500 real and 500 AI files before inference. Labels
follow the publisher's folder names. File identity does not establish author,
generator, original-image or pretraining independence. Treat scores as
agreement with the supplied labels. No checkpoint fitting uses this collection.

Run in the project root with the same artifacts as above and the locally
cached Community Forensics weights. Use the following commands in order.

```powershell
.\.venv\Scripts\python.exe -m evaluation.image_v5_external
.\.venv\Scripts\python.exe -m evaluation.image_v5_overlap
.\.venv\Scripts\python.exe -m evaluation.image_v5_validate
.\.venv\Scripts\python.exe -m evaluation.image_v5_replay
.\.venv\Scripts\python.exe -m evaluation.image_v5_stress
```

The stress test takes the first 12 files per label per source in fixed
iteration order. Each original is evaluated at native resolution, as JPEG
quality 75, with a shorter side of 32 and 384 pixels, and inside a simulated
640-pixel screenshot. The screenshot is a framed rendering, not a physical
device capture. Each column measures the same originals.

### Findings and release decision

The native replay scored 352/384 (91.67%). On the external files the detector
scored 944/1,000 (94.4%), including 493/500 generated images and 451/500
real photos. It falsely flagged 49/500 photos (9.8%), above the 5% target.
All 500 synthetic images were 1024 by 1024. The real images had varying
sizes. All 1,000 used Detectra, so this test covers only the larger-image
branch. No close perceptual hashes were found within the external set or
against the original 384 at Hamming distance 5 or less. This does not
establish independence from pretraining.

| Correct out of 24 | Native | JPEG | 32 px | 384 px | Simulated screen |
| --- | ---: | ---: | ---: | ---: | ---: |
| CIFAKE | 23 | 23 | 23 | 11 | 13 |
| OpenFake | 19 | 19 | 16 | 19 | 18 |
| External | 23 | 23 | 19 | 24 | 23 |

Keep the router in research. For the next experiment, fit on separate
resolution-matched data including real thumbnails, enlarged AI images and
screen captures. Compare a learned combination of both scores with the size
rule. Calibrate a false-positive limit on separate validation data, then
evaluate on new sources and report coverage for any abstention policy.
Keep all results above for regression only.
