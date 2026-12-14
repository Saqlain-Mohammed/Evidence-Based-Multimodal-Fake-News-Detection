# Rebuild from the December 11 analysis report

The controlling reference is the 37-page user-supplied
`Fake_News_Detection_Project_Analysis_Report.pdf`, read on December 12, 2026.
Its roadmap uses phases 0 through 7. Earlier project plans used 12 phases.

## Implementation started

Section 7.1 now has binary numerical diagnostics in `qualification.py`.
Abstentions and failed predictions use -1 and count as misses. Related examples
share a group. The evaluator reports accuracy, coverage, class recall, false
alarms and a 95% interval. Repeated groups trigger deterministic cluster
resampling. The interval conservatively includes the Wilson interval.

The report leaves approximately balanced undefined. This implementation uses
40–60% positive examples. It requires 1,000 independent groups and 200 genuine
groups for its numerical checks. The genuine-content false-alarm ceiling is 5%,
with 2% for human text. These checks alone cannot certify a detector. Separate
review must verify untouched holdouts, high-risk genuine subgroups, high-confidence
false alarms, licenses and label quality. Claim verdicts and localization need
their own task-specific evaluators.

Regression cases cover the report's 87% versus 88% Wilson example,
abstention, derivative inflation, text false alarms and malformed inputs.
The existing CI command discovers these tests automatically.

## Reconcile the report with current code

The report reviewed repository documents rather than the latest source. The
development branch already includes claim-level passage retrieval, optional
pretrained AASIST, MiniLM and BART comparisons, semantic reference matching,
credential inspection, and a research synchronization trial. These are described
in `RELIABILITY.md`. Their existence does not qualify them for reliable verdicts.
The report's claim that every current model is from scratch is outdated for these
optional experiments. Its references to native mobile share intents also need
checking against `mobile/README.md`, which describes a WebView presentation and
report export through the share sheet.

## Remaining implementation order

1. Phase 0. Audit every historical AUDIT.md finding against the active import
   graph. Record known failures and correct the README and report claims.
2. Phase 1. Freeze grouped manifests and model revisions. Add per-example
   prediction exports, calibration-only fixed-FPR threshold selection, scorecards
   and independent audit metadata. Existing evaluated samples are regressions.
3. Phase 2. Verify and reproduce W2V2-AASIST and XLS-R/SLS baselines, then
   DeBERTa text experiments. Add VAD, codec augmentation, transcription and source
   retrieval only with measured comparisons and documented resource needs.
4. Phase 3. Instrument the 16-claim regression set. Add date checks, evidence
   family deduplication, calibrated NLI guards and citation verification. Measure
   retrieval failures separately from insufficient evidence.
5. Phase 4. Verify Community Forensics checkpoint terms and evaluate the frozen
   checkpoint before acquiring large training archives. Benchmark external
   generators and re-encoded images. Keep localization experimental.
6. Phase 5. Reproduce full-frame SigLIP temporal detection and a separate face
   track detector. Expand video development data and report inspected coverage.
7. Phase 6. Integrate optional evidence-envelope fields and job status while
   preserving historical reports. Calibrate each question separately.
8. Phase 7. Lock models and thresholds, evaluate untouched qualification sets,
   publish pass/fail scorecards, then validate the worker deployment and clients.

## Public benchmark continuation

The user selected public benchmarks first. Consented operational samples and
independent human review remain outstanding for final qualification.

Reproduce the new public comparisons with `python -m
evaluation.community_forensics_trial`, `python -m evaluation.w2v2_speech_trial`
and `python -m evaluation.w2v2_calibration_trial`. The speech commands expect the
pinned ONNX checkpoint in the Hugging Face cache under `data/cache`, the existing
ASVspoof development files and the previously cached In-the-Wild regression set.
All commands run on CPU. The speech checkpoint is approximately 1.26 GB.
See `AUDIT_FOLLOWUP.md` for the active-path audit and known-failure ledger.

The pinned Community Forensics 384 checkpoint ran on the same 128 OpenFake
previews as the earlier baseline. Accuracy at 0.5 was 60.94%, with zero false
alarms among 64 genuine images and 14 detections among 64 generated images.
ROC AUC was 0.8782. This sample was already inspected and is a regression set.
See `community_forensics_trial.json` for every prediction and checkpoint hash.
The model remains experimental. Its 278 GB Small training dataset exceeds the
approximately 167 GB free space measured before downloads.

The pinned W2V2-AASIST ONNX checkpoint ran on 72 cached In-the-Wild recordings.
ROC AUC was 0.9709 and interpolated equal-error rate was 9.09%. These measure
ranking over first-window speech. EER uses a retrospective operating point and
cannot be converted into deployed accuracy. There is no calibrated deployment
threshold in this trial. See `w2v2_speech_trial.json` for raw scores, speaker IDs
and the checkpoint hash. The trial took about 70 seconds on CPU.

The follow-up fit a sigmoid calibrator on 256 ASVspoof development recordings
(128 per class). Operating points selected for 1%, 2% and 5% empirical genuine
false alarms all failed on the reused external set: 50/50 genuine recordings
were flagged, alongside 22/22 synthetic recordings. Accuracy was 30.56%.
This is a substantial domain shift despite strong ranking. Neither the threshold
nor the calibrator is eligible for deployment. See `w2v2_calibration_trial.json`.
Representative development data and a separate threshold-selection set are
needed before another external test; the inspected 72 samples remain regressions.

`freeze_manifest.py` rejects cross-split group/hash collisions and duplicate IDs,
requires recorded provenance and emits a canonical manifest with a content hash.
Its CLI refuses to overwrite an existing frozen output. `fixed_fpr_threshold`
selects empirical thresholds using genuine calibration examples and handles tied
scores conservatively. Qualification data must remain separate.

Fetched news evidence now records retrieval time and a content hash. Quotations
must occur in the extracted passages before they are attached. Per-claim provider
outages are distinguished from successful empty searches, and outage explanations
are visible in the existing report. Exact-copy extracted text is grouped into
content families with an explicit warning that ownership and paraphrased
syndication remain unverified. Temporal validity, broader source-family clustering,
reranking and independent citation auditing remain open.

Reports now add `evidence_schema_version: 1` and `evidence_envelopes`, preserving
all legacy report fields. Each model lane exposes its task, experimental status,
raw model output and known sampling locations. Calibrated probabilities,
operating points, OOD scores and coverage fractions remain null when unmeasured.
Unsupported inputs suppress raw scores. Claim verification has a separate
envelope with indexes into the evidence list. The lookup considers up to six
candidate sentences and eight distinct page downloads. Sentence extraction
does not reliably split compound claims. A publication date in the future
blocks a rating. Unknown dates stay unknown. An apparent entailment with
changed quantities or negation is downgraded to inconclusive. These checks
still need event-level temporal reasoning and independent citation review.

## Public regression scorecard

| Experiment | Result | Release decision |
|---|---|---|
| Text, SemEval | 1,711/2,000 correct at the development threshold, 53/1,000 human false alarms, 764/1,000 AI detections | Experimental. False alarms exceed 2% and recall fell from 83.4% |
| Speech, In-the-Wild | 65/72 correct with each of 20 speakers held out in turn | Development only |
| Speech, CVoiceFake | 53/80 correct, 2/36 false alarms and 25/44 missed synthetic recordings | Experimental. Transfer failed |
| Image, OpenFake | 78/128 correct | Experimental. Missed 50/64 generated images |
| Video, FakeParts | 27/48 correct in the earlier temporal experiment | Experimental. New temporal and face models pending |
| News, earlier live lookup | 0/16 binary decisions | Insufficient evidence. Requires a new reviewed run |

Run `python -m evaluation.multisource_text` to reproduce the CPU reference
model. It fits a linear SVM over character and word features on 15,100
SemEval and Ghostbuster examples. It uses the first 2,000 characters,
800 separate calibration documents and 800 more for threshold selection.
Default 0.5 accuracy was 67.45%. Selecting a threshold for 2% empirical
human false alarms on development data produced 85.55% regression accuracy
with 5.3% human false alarms. Prefix filtering cannot rule out shared authors
or prompts. The candidate stays in artifacts/detection-reliability.

Run `python -m evaluation.speech_transfer` after the original speech
trial. It fits a balanced logistic model on W2V2 scores using the inspected
72 recordings and evaluates the fixed multilingual sample. Results and
per-language counts are in speech_transfer.json. No detector was promoted.

For an independent evaluation, run
`python -m evaluation.score_holdout frozen.json run.json`. The run requires
task, model_revision, policy_revision, manifest_sha256 and a predictions
list with id and decision fields. Decisions are 0, 1 or -1 for abstention.
Missing predictions count as misses. The evaluator checks the manifest digest,
rejects duplicate qualification content and reports subgroup counts.

## Local operation

Use `CLAIMVEN_DISABLED_TASKS` with comma-separated model IDs to disable
individual detectors. Reports include checkpoint SHA-256 where available,
sampled frame counts, overlapping speech windows counted once and word
counts relative to the extracted text. The web interface and extension
label experimental scores and show available coverage. Device testing remains open.

On a single persistent local process, authenticated users can submit the
analysis form to POST /api/v2/jobs with history enabled and poll
GET /api/v2/jobs/{id}. Completed jobs return a report_id for the existing
reports endpoint. Status expires after 15 minutes. The queue accepts four
active jobs and does not persist across restarts. Use synchronous analysis
for storage paths, guests, opt-out or serverless use. A job with a failed
history write returns save_failed and requires a synchronous retry.
Durable multi-worker scheduling and isolated media decoding remain open.

The full Python suite passed 85 tests. A local Chrome smoke test rendered
all 12 findings for each of the five modes and checked text report widths
of 375, 768, 1024 and 1440 pixels. JavaScript syntax checks passed.
Python compilation and `git diff --check` passed. The test runner reported one
upstream Starlette/httpx deprecation warning.

No replacement checkpoint has been fine-tuned or promoted in this continuation.
Search credentials, consented operational samples, gated dataset access and
compute availability must be checked before the dependent experiments. Hosting
remains subject to the user's existing pause request.
