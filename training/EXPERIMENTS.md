# ClaimVen development trials

These results use previously inspected public splits. All candidates are unqualified. No research head was activated. Keep artifact directories outside source control. Run commands from the repository root using the training environment and fresh output directories.

## Title and image classification

Run `python -m training.paired_stack artifacts/experiments/stack-v2` with the local Fakeddit pairs. This uses the original duplicate filter. Word and character TF-IDF features feed logistic regression. Image statistics feed extra trees. Five-fold out-of-fold predictions from the training partition feed a logistic combination model. The vocabulary is fit on the full training partition. Validation selects a separate macro-F1 cutoff per classifier. Test labels play no part in selecting thresholds.

| Input | Accuracy | Macro F1 | Balanced accuracy |
|---|---:|---:|---:|
| Title | 77.96% | 67.13% | 68.16% |
| Image | 73.83% | 58.80% | 58.80% |
| Both | 81.60% | 68.66% | 67.37% |

Training used 4,693 pairs, validation 2,381 and regression 1,429. The earlier joint model had 57.8% macro F1. The new joint model still trails title alone on balanced accuracy. A community category includes satire and cannot establish factual truth. Test matched and mismatched captions on a separate benchmark before claiming semantic alignment.

## Image trial

Run `python -m training.image_frequency artifacts/experiments/frequency-v2`. The classifier uses 10,000 balanced CIFAKE training images, excluding exact hashes of calibration and regression images. The representation combines residual statistics, spatial correlations and frequency features. Both training data volume and architecture changed, so their individual effects remain unknown.

| Source | N | Previous accuracy | Trial accuracy | Trial false positives |
|---|---:|---:|---:|---:|
| CIFAKE | 256 | 65.23% | 90.23% | 9.38% |
| OpenFake | 128 | 40.63% | 52.34% | 78.13% |
| Combined | 384 | 57.03% | 77.60% | 32.29% |

Keep OpenFake separate from training. Acquire additional generator families and varied camera sources before the next experiment.

## Audio trial

Run `python -m evaluation.audio_window_trial` with FFmpeg and the previously trained ASVspoof spectral classifier. Of 152 external recordings, 42 supported multiple windows. Both first-window and mean-window predictions labelled every sample synthetic, yielding 43.42% accuracy. Reject both. This experiment uses a different classifier from the 69.08% Colab run.

## Calibration trials

Import each full experiment ZIP with `python -m training.import_candidate video.zip artifacts/experiments/baseline-v1`. Use the matching public.zip, model version and cache. Run `python -m training.threshold_audit artifacts/experiments/baseline-v1/video artifacts/experiments/video-cache --build-cache` with local backbone weights. Replace video with text for text calibration. The selected cutoff retains at least 90% recall on calibration. Reject candidates that increase false positives. The script checks that calibration probabilities can be reconstructed within 0.01 before reporting.

For 32 video calibration clips the selected cutoff was 0.2023. On 48 regression clips accuracy rose from 83.33% to 85.42% while false positives rose from 12.5% to 25%. Rejected.

### Additional text calibration

Run `python -m training.calibration_pack` once, then `python -m training.make_calibration_colab` with the original imported text head. Upload ClaimVen-Calibrate.ipynb to Colab and supply text-supplement.zip at the prompt. Both files are in artifacts/experiments. The experiment derives a separate sigmoid calibration on 500 human passages and 125 each from four generators. It screens normalized opening and closing word sequences against the original pack and SemEval dev and test. Author identity and near-duplicate overlap remain unverified. Results reuse existing regression predictions. An independent holdout is still required.

The original 199 usable text calibration examples yielded a 0.3239 cutoff. On 200 regression passages accuracy fell from 80.5% to 68.5% and false positives rose from 39% to 63%. Rejected. Generated calibration passages came exclusively from BLOOMZ.

The 1,000-passage calibration supplement improved accuracy from 80.5% to 92.5% on the same 200 regression passages. Replaying the saved scores with the downloaded coefficients confirmed 87 of 100 human passages and 98 of 100 generated passages classified correctly. False positives fell from 39 to 13. Two generated passages were missed. ROC-AUC remained 0.9914. The matching report is stored locally in `artifacts/experiments/text-calibration-v2/recalibrated.json`. The candidate remains inactive pending independent testing. The 13% false positive rate exceeds the 5% target.

## Image v2 • resolution and transfer trial

This local candidate remains inactive. It chooses the frequency classifier for a shorter edge of at most 64 pixels and the frozen Community Forensics vision transformer plus logistic regression otherwise. The router never reads source labels. Resolution and dataset are nevertheless confounded in the original benchmark.

The small branch used 30,000 balanced CIFAKE training examples. The large branch used 64 Flickr8k photographs and 64 ELSA-D3 generations. Another 32 examples selected between a single logit, pooled embedding plus logit, and combined embedding with residual and frequency features. The embedding plus logit had the lowest validation log loss. Different sources supply each class, so the model may learn source artifacts. Calibration and validation used only complete balanced blocks after download throttling.

| Evaluation | Samples | Accuracy | False positive rate | AI recall |
|---|---:|---:|---:|---:|
| CIFAKE replay | 256 | 89.45% | 10.94% | 89.84% |
| OpenFake replay | 128 | 61.72% | 0% | 23.44% |
| Combined replay | 384 | 80.21% | 7.29% | 67.71% |
| Extra CIFAKE | 1,000 | 88.60% | 14.20% | 91.40% |
| Fresh OpenFake | 32 | 59.38% | 0% | 31.58% |

On the fresh previews both versions got 19 of 32 correct. V2 missed 13 generated images versus one previously. Converting both sources to 32 x 32 JPEG at quality 80 yielded 87.5% accuracy on CIFAKE and 50% on OpenFake. Do not promote. Collect matched real and synthetic examples at several resolutions from each source. Reserve generator families and a separate camera-photo holdout before further tuning.

### Reproduction

Use a clean experiment output directory. The public pack, local pretrained weights and frequency-v1 baseline are prerequisites. Run these modules from the repository root in order. Dataset versions and exact hashes are recorded in local manifests. No live service is modified.

~~~powershell
python -m training.image_calibration_data
python -m training.image_embeddings
python -m training.image_small
python -m training.image_router
python -m evaluation.image_resolution_trial
python -m evaluation.image_fresh_trial
python -m evaluation.image_fresh_trial --evaluate
~~~

The local directory artifacts/experiments/image-v2 contains both trained heads and the reports report.json, jpeg32.json and fresh.json. The embedding model also requires the frozen backbone. Byte deduplication does not rule out near duplicates or exposure during pretraining.
