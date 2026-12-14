# ClaimVen image review V5.3

## Scope

The research worker reuses the V5.2 pixel specialist, DINOv2 and Community
Forensics V3 fusion, and Detectra. V5.3 changes two decision thresholds
using 400 real and 400 generated calibration files. Scores between thresholds
are inconclusive. Scores are experimental classifier outputs.
The thresholds and pinned model digest are in
`artifacts/experiments/image-v53/policy.json`. The local Image Detector uses
V5.3 as its primary model when the policy is installed. An exact catalog
match retains its publisher attribution. News verdicts still require claim
evidence. Historical reports retain the version used at submission time.
Keep the noncommercial model off production.

## Run locally

Start in the repository root. The existing local V3, V5 and V5.2 artifacts
are required, including the trusted ONNX and safetensors weights, V3 archive
and V5.2 candidate. The V3 migration exports numeric coefficients and tests
1,024 vectors against the old head. Run the migration once for an existing
pinned archive. Its output is checked by digest before inference.

```powershell
.\.venv\Scripts\python.exe -m training.export_image_v3_linear
.\.venv\Scripts\python.exe -m training.image_v53
.\.venv\Scripts\python.exe -m evaluation.image_v53_external
.\.venv\Scripts\python.exe -m evaluation.image_forensic_check
$env:CLAIMVEN_IMAGE_PRIMARY="5.3"
.\.venv\Scripts\python.exe -m uvicorn app:app --app-dir backend --host 127.0.0.1 --port 8163
```

Open http://127.0.0.1:8163/#ai/image. The app uses the shared web report in
a WebView. For a local mobile layout smoke test run
`python scripts/image_v53_smoke.py` in another shell with Playwright and
Edge. This exercises the mobile presentation bridge, not an Android device.
To roll back, set CLAIMVEN_IMAGE_PRIMARY to legacy and restart the server.
The Vercel route always excludes the research worker.

## Evidence boundaries

- Caption lookup uses the existing claim retrieval, comparison and report
  assistant flow. Only enable it when sending a search query is appropriate.
- EXIF checks record dimensions, format and tag presence. No GPS or serial
  numbers are returned by the metadata helper. The existing report may retain
  visual previews. C2PA validation runs offline and distinguishes signer trust.
- The local index contains two hash-pinned publisher examples. Rebuild with
  `python -m training.index_reference_images`. A perceptual match is a lead,
  never proof of authorship. A missing match conveys no authenticity verdict.
- Google Cloud Vision Web Detection is optional. Configure CLAIMVEN_VISION_KEY
  only in a server environment with authenticated Supabase sessions. Restrict
  the key and set provider quotas before enabling. Each search requires the
  image checkbox and sends a resized JPEG stripped of metadata. The provider
  can charge for requests. No page is treated as a confirmed first publication.
- The historical CASIA mask has 4.66% mean overlap on edited test images.
  Treat it as exploratory. A 191-image manipulation replay scored 82.72% on
  originals and 60.73% after JPEG quality 75. The same model failed to detect
  any of five face swaps among ten UADFV middle frames. It cannot support a
  face-swap verdict.

## Benchmark interpretation

V5.3 on 800 previously inspected development images answered 648 and got 632
correct. It flagged 14/400 real images and detected 335/400 generated images.
On enlarged images recall was 43.75%. The additional 1,000 images were
reserved from the other half of eddyfox8812/ai-vs-real-2k-images, using the
same collection as an earlier diagnostic. Its labels lack generator, camera
and author provenance. Distinct files do not establish independent creators
or pretraining separation. The release still needs source-disjoint,
resolution-matched testing, real phone and social uploads, held-out modern
generators and stronger manipulation and localization results.

The 1,000-file run produced 690 decisions, 664 correct and 310 inconclusive.
V5.3 flagged 22/500 photos and identified 447/500 AI images. V5.2 flagged
50/500 photos and identified 461/500 AI images. At a forced 0.5 cutoff the
same underlying classifier scored 78.8% with 202 false flags. No near pairs
were flagged by the 64-bit perceptual hash screen at distance five or less.
The 69% coverage falls short of the 85% target. Do not promote this model.
