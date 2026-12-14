# ClaimVen video generation check

The local Video Detector uses the [GPTTrace v8 frame model by nakas](https://huggingface.co/nakas/gpttrace-video-v8/tree/871aa986c6df888d35b6e7747d3d6b5eeac65226) under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). ClaimVen uses the published weights unchanged and adapts frame sampling for CPU inference.

## Setup and controls

Install the root requirements and ONNX Runtime from `backend/requirements-research.txt`. Run `python -m training.provision_video` from the repository root. This downloads a 634 MB ONNX file, verifies its SHA-256 hash and installs it under `data/public/gpttrace-v8`. Restart the local server and open `/#ai/video`.

With `CLAIMVEN_VIDEO_PRIMARY=auto`, a local installation with the weights selects generation detection by default. Set `legacy` to restore the original checks or `generation` to require the new model. Vercel uses the legacy path.

The analysis API accepts `mode=video` and `video_check=auto`, `generation`, or `edits`. The edits option calls the original face and frame-deletion models. The News workflow retains transcript analysis. Saved reports keep their original predictions.

## Interpretation

For generation detection, one model examines the center square at roughly 15%, 50% and 85% of the frame count. Very short clips can have fewer distinct positions. Each crop is resized to 448 × 448 RGB and normalized to the range −1 to 1. The decision uses the median raw logit and the published serving cutoff of 2.0797. Displayed scores use the sigmoid transformation. They describe the classifier response, with no measured probability of authenticity for an individual upload.

The publisher uses 16 frames and a different sampling schedule. ClaimVen's three-frame measurements apply only to its own implementation. Brief edits, edge content, face swaps and audio may escape this check. Seek times are approximate on variable-frame-rate clips. An exact publisher file match adds a citation in the report and assistant. Re-encoding can remove the match.

## Evaluation

The local three-frame run classified 45 of 48 clips correctly (93.75%). It correctly labeled 24 of 24 recorded clips, 10 of 12 Mochi clips and 11 of 12 Sora clips. The three errors all involved generated clips labeled as recorded. The previous face detector classified 27 of these 48 clips correctly. Treat the results as a small development benchmark.

With the existing public FakeParts cache and frozen 48 test IDs in `evaluation/generated_video_trial.json`, run `python -m evaluation.video_generation`. Results go to `artifacts/experiments/gpttrace-v8-3/metrics.json`. The confusion matrix uses recorded then AI-generated for rows and columns. This development sample contains YouTube-VOS, Mochi and Sora clips. Generator and upstream training overlap remain possible.
