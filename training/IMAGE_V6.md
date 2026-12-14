# ClaimVen image detector V6

V6 runs one pretrained, quantized Detectra vision transformer in ONNX Runtime on CPU. The project reuses the pinned preprocessing and crop policy in `evaluation/image_v5.py`. Every crop goes through the same weights. A score at or above 0.95 yields **Likely AI-generated**. A lower score yields **Likely non-AI**. The score is a classifier output. The 0.95 cutoff does not establish 95% confidence in an individual result.

The dedicated image upload runs one generation classifier. News can still request its existing image-edit and paired text–image checks. Publisher hashes, a perceptual image index, and optionally web matches provide sources for the report assistant. The visual decision uses pixels alone. An embedded AI disclosure appears as an unverified declaration. The source assistant can cite a match and explain its limitations.

## Local use

Install the root requirements and ONNX Runtime from `backend/requirements-research.txt`. Provision the pinned weights with `python -c "from evaluation.image_v5 import load; load()"`. The loader verifies the file digest. Local automatic selection uses V6 when the ONNX file exists. Set `CLAIMVEN_IMAGE_PRIMARY=6` to require V6 or `5.3` to restore the previous policy. The model uses a noncommercial license. [Detectra model card](https://huggingface.co/s-gehring/detectra-openfake)

## Measured performance

These evaluations reuse public labels and a fixed cutoff. The rows cover different populations and should be read individually.

| Sample | Result | Detail |
| --- | --- | --- |
| Previously inspected public collection, 500 per class | 953/1,000 | 43 real images flagged, four generated images missed. On identical files V5.3 made 664 correct decisions among 690 answers. Forcing a V5.3 decision at 0.5 yielded 788/1,000. |
| Public art test split, 50 per class | 94/100 | 50/50 human paintings and 44/50 generated artworks correct. |
| DPED camera patches, 16 per phone | 45/48 | 14/16 BlackBerry, 16/16 iPhone, 15/16 Sony. All were 100 × 100 pixel crops. This checks false alarms only. |
| CIFAKE development replay | 128/256 | Accuracy on tiny images reached chance level. |

Use `python -m evaluation.image_v6_compare` with the existing V5.3 corpus for the paired comparison and `python -m evaluation.image_v6_art` for the pinned art sample. Both write reports to `artifacts/experiments/image-v6`. Camera patch results are in `dped.json` in the same directory. Full-resolution phone, screenshot and generator-independent accuracy require broader testing. Overlap with upstream training collections is unknown.
