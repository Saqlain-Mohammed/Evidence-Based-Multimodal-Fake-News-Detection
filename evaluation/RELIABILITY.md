# ClaimVen detection reliability

## Release assessment

The API can investigate claims and inspect media. Automatic authorship and authenticity verdicts for arbitrary submissions still lack sufficient validation. The most significant error observed was the existing speech model flagging every genuine recording in a 72-recording external sample. Keep the report inconclusive when the only evidence is a classifier output.

## What changed in the active system

The active entry point is FastAPI's `/api/v2/analyze` in `backend/workbench.py`. The older fusion audit describes a different pipeline. The active article classifier learned WELFake article patterns. A high score could trigger a review headline in combined mode even when there was no claim evidence. Combined reports now use the same claim-level findings as news reports. Source reputation, authorship, visual attention, exact reference overlap and factual support each have distinct meanings.

Previously, retrieval used the opening words of a submission, could run stance inference on a headline, and silently swallowed provider failures. The worker now records provider outcomes, considers up to three candidate claims, associates passages with individual claims and reports limited coverage. Only a matching publisher review can supply a factual rating. Failure to fetch a source leaves the claim unresolved. A source's guidance or instructions cannot invoke a tool through the extractive comparison code.

## Architecture by module

```mermaid
flowchart LR
 A[Text or extracted document] --> B[English prose checks] --> C[HC3 document and passage scores] --> D[Authorship findings]
 A --> E[Reference corpus] --> F[Five-word overlap and semantic matches]
```

The text evaluation includes a retrained word and character model calibrated on a separate partition and a frozen RoBERTa detector. Semantic matches point readers to similar passages. Attribution, permission and quotation context require review.

```mermaid
flowchart LR
 A[Validated image] --> B[CIFAKE generation score] --> C[JPEG sensitivity check]
 A --> D[CASIA residual classifier and experimental mask]
 A --> E[Embedded Content Credentials] --> F[Manifest and trust state]
```

Attention and predicted regions are exploratory. An absent credential leaves provenance unknown. A cryptographically valid manifest can have an untrusted signer. Remote manifests and online certificate checks are disabled during analysis.

```mermaid
flowchart LR
 A[Video container] --> B[Timed frame sequence] --> C[Temporal deepfake classifier]
 A --> D[Deletion boundary candidates]
 A --> E[Exact publisher sample lookup]
 B --> F[Research full-synthesis classifier]
```

The full-synthesis trial trained on FakeParts and evaluated two held-out generators. Its candidate checkpoint is research-only. Facial manipulation, full synthesis and frame deletion need separate validation. Lip-sync attribution remains unvalidated.

```mermaid
flowchart LR
 A[Audio] --> B[Sampled speech windows] --> C[Spectral detector]
 B --> D[Optional AASIST waveform detector]
 A --> E[Voice-conversion and partial-edit models]
 C --> F[Window scores and coverage]
```

AASIST has a separate calibration fitted to a balanced development sample. Its score applies to the analyzed window. Speaker identity and consent cannot be inferred from it.

```mermaid
flowchart LR
 A[Submission] --> B[Claim candidates] --> C[Opt-in search]
 C --> D[Publisher pages and permitted passages] --> E[Rank then compare]
 E --> F[Quoted references and experimental relations]
 D --> G[Exact published claim review] --> H[Claim verdict and coverage]
```

Google News supplies discovery links. FactCheck.org supplies recent articles. Wikipedia supplies topical results. Optional Brave and Google Fact Check Tools integrations extend coverage. A local SQLite full-text index can surface historical reviews under AVeriTeC's research terms. A candidate sentence is an approximation to a factual proposition. Compound sentences, relative dates, satire and syndicated paraphrases remain difficult.

## Measurements and selection

- **Text.** On 2,000 balanced SemEval Outfox essays, the high-score human flag rate fell from 19.0% to 0.4% after retraining. Generated-text recall at the same threshold fell from 69.2% to 33.6%. On 50-word excerpts, the candidate flagged 10.7% of human texts. Its full-document improvement did not justify promotion. See [SemEval results](semeval_trial.json) and [pretrained comparisons](pretrained_transfer.json).
- **Images.** On 128 external OpenFake previews, accuracy was 53.9% for the CIFAKE model, 57.0% for the calibrated ResNet probe and 59.4% for the frozen SDXL detector. These measurements include the viewer's image processing. They cover generation only. The CASIA editing checkpoint and its localization outputs have separate historical evaluations. See [OpenFake](openfake_trial.json) and [CIFAKE](image_ai_transfer_trial.json).
- **Video.** Both UADFV candidates classified six of ten clips correctly. On 48 full-synthesis trial clips, the temporal candidate and the face detector each scored 56.25% accuracy. The candidate missed more synthetic clips. Three byte-identical entries were removed before fitting. See [facial manipulation](video_transfer_trial.json) and [full synthesis](generated_video_trial.json).
- **Speech.** On 256 balanced ASVspoof evaluation clips, spectral accuracy was 77.7% and AASIST accuracy was 96.5%. The human false-positive rate fell from 25.8% to 0.8%. On 72 In-the-Wild recordings from 20 speakers, the rates were 100% and 40%. AASIST is an optional secondary measurement. See [calibration-domain results](audio_transfer_trial.json) and [external transfer](wild_speech_trial.json).
- **News.** On 414 AVeriTeC development claims, annotated-source hit rate at rank one was 42.8% lexical, 59.2% semantic and 54.8% with reciprocal rank fusion. The offline pool contained 727 distinct source URLs. On 209 SciFact gold rationale pairs, BART's three-way classification accuracy was 46.4%, versus 34.0% for the earlier lexical stance model. Inferring veracity directly from this output would be unsafe. See [retrieval](averitec_trial.json) and [sentence relations](scifact_trial.json).

Accuracy uses the binary midpoint unless a threshold is specified. Report JSON includes sample counts, confusion matrices, average precision, ROC-AUC, calibration error, Brier score and threshold coverage for binary trials. Class balance in a trial changes predictive values. Development results are identified explicitly. These samples do not establish deployment prevalence, demographic fairness, or a system-wide accuracy figure.

## Research and data choices

GPTZero documents procedural-writing limitations. Turnitin describes reduced reliability on short and non-prose text. Originality.ai identifies mixed authorship and editing as error sources. Copyleaks distinguishes exact, lightly changed and paraphrased matches. This supports separate authorship and source-comparison outputs. Private model architectures and vendor accuracy claims were not independently verified here. [GPTZero](https://gptzero.me/faq) · [Turnitin](https://guides.turnitin.com/hc/en-us/articles/22774058814093-Using-the-AI-Writing-Report) · [Originality.ai](https://originality.ai/terms-and-conditions) · [Copyleaks](https://docs.copyleaks.com/concepts/features/detection-levels/)

Hive and Sightengine document separate generation and manipulation tasks. Sensity exposes face, synthesis, voice and file analyses. Reality Defender describes multimodal ensemble inference. Resemble distinguishes watermark evidence from detector scores. Published Deepfake-Eval-2024 results document large transfer losses across modalities. Benchmarks on arbitrary uploads are essential before adopting an ensemble. [Hive](https://docs.thehive.ai/reference/ai-generated-image-and-video-detection-1) · [Sightengine](https://sightengine.com/docs/ai-generated-video-detection) · [Sensity](https://docs.sensity.ai/) · [Reality Defender](https://www.realitydefender.com/insights/how-deepfake-detection-works) · [Resemble](https://docs.resemble.ai/detect) · [Deepfake-Eval-2024](https://arxiv.org/abs/2503.02857)

RAID and M4 provide generator and domain variation missing from HC3. SemEval supplied accessible official partitions for this run. Question sets with missing author IDs cannot support an author-disjointness guarantee. OpenFake supplies contemporary images while CIFAKE measures historical low-resolution generation. FakeParts distinguishes synthesis from local edits. ASVspoof LA supplies official train, development and evaluation protocols. In-the-Wild provides a separate speech distribution. [RAID](https://github.com/liamdugan/raid) · [M4](https://aclanthology.org/2024.eacl-long.83/) · [OpenFake](https://huggingface.co/datasets/ComplexDataLab/OpenFake) · [FakeParts](https://github.com/hi-paris/FakeParts) · [AASIST](https://github.com/clovaai/aasist)

AVeriTeC evaluates real-world claims with evidence. SciFact supplies specific scientific rationales. These support separate tests for ranking a source and interpreting a passage. Google indexes third-party ClaimReview records and supplies the review publisher. Exact matching preserves numbers and negation. Coverage is limited when a publisher uses a different wording. [AVeriTeC shared task](https://aclanthology.org/2024.fever-1.1/) · [SciFact](https://github.com/allenai/scifact) · [Google claim search](https://developers.google.com/fact-check/tools/api/reference/rest/v1alpha1/claims/search)

Keep OpenFake, AVeriTeC, SciFact and SDXL research uses within the upstream terms. FakeParts metadata has BSD terms, while its third-party media retain their own terms. Deepfake-Eval-2024 requires access approval. Repository labels alone do not establish commercial rights to the underlying media. Dataset revisions, hashes or selected identifiers are in the trial scripts and result files.

## Reproduction and deployment

Use a dedicated inference worker for heavy models. On this workstation PyTorch used CPU. Cached BART and MiniLM revisions occupied approximately 1.63 GB and 92 MB respectively before runtime allocations. Install the repository root requirements and the optional worker dependencies. Download weights once before serving. The lightweight configuration continues to provide lexical comparisons and explicit abstention.

```powershell
python -m pip install -r requirements.txt -r backend/requirements-research.txt
python -m training.provision_evidence retrieval stance speech
python -m training.prepare_review_index
python -m training.transfer_text
python -m training.media_transfer_trial
python -m training.generated_video_trial
python -m evaluation.openfake_trial
python -m evaluation.pretrained_transfer
python -m evaluation.audio_transfer_trial
python -m evaluation.wild_speech_trial
python -m evaluation.scifact_trial
python -m training.calibrate_stance
python -m evaluation.averitec_trial
python -m pytest -q
python -m evaluation.api_reliability_smoke
```

Media trials require the prepared CIFAKE, UADFV and official ASVspoof partitions described in the repository's training scripts. Trained candidates are stored in the ignored artifacts directory. The existing public checkpoints remain available for rollback. Use the environment example for optional keys and the historical index. The live smoke test starts a temporary loopback server, sends actual uploads and requests current reporting. It depends on external publisher availability. [HTTP smoke results](api_reliability_smoke.json)

Clients continue to submit multipart requests to `POST /api/v2/analyze`. Search requires `live_evidence=true`. The report adds claim-level verdicts, query coverage, provider statuses, source retrieval status, matched passages, optional semantic reference matches, speech-window information and embedded credential state. Raw text and uploads are excluded from stage logs. Existing saved reports remain readable.

## Remaining release work

Obtain a consented, independently labeled operational holdout with modern generators, mixed and edited documents, non-native English, genuine mobile recordings and unseen codecs. Verify source independence, temporal validity, atomic claim extraction and whole-verdict accuracy with human reviewers. Measure video lip-sync, attribution of specific cloning methods and per-language performance before exposing those labels. Repeat hosted load, authentication and failure-recovery tests before relaunch. The recorded local API tests establish execution and cited-page retrieval, while deployment-level reliability remains unmeasured.
