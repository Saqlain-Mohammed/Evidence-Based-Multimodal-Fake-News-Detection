
# ClaimVen

ClaimVen investigates news claims and examines text, images, video and speech
for authorship and manipulation signals. A FastAPI service supports the website,
browser extension and Expo Android client. Each detector answers its own question.
News verdicts require claim evidence. Media origin remains uncertain when the
available signals cannot establish it.

## Local use

On Windows, run `Start-Veritas.cmd` from the repository root after preparing the
Python environment described in [the project guide](PROJECT_GUIDE.md). The
workspace opens at `http://127.0.0.1:8000/`. API documentation is at `/docs`.
The legacy launcher and `VERITAS_*` configuration names remain compatibility
interfaces for the ClaimVen product.

## Reliability and research

The [Colab training guide](training/COLAB.md) covers experimental detectors,
public data, optional local comparisons and evidence retrieval.

See [current measured results](evaluation/RELIABILITY.md) and the
[PDF-driven rebuild](evaluation/REPORT_REBUILD.md). High original-dataset
accuracy can fall substantially on unfamiliar generators and real uploads.
Each benchmark records its sample size and target. Research candidates require
independent qualification before they can support a reliable detection claim.

The current rebuild adds grouped qualification checks, fixed-FPR calibration
tools, source retrieval diagnostics and reproducible pretrained-model trials.
The 85–95% target is a qualification objective. It is not a measured platform-wide
result.

## Development

Run `python -m pytest tests -q`. Optional model experiments use the dependencies
in `backend/requirements-research.txt`. Checkpoints and large raw datasets are
provisioned separately. Model downloads use pinned revisions where implemented.
Accounts and history support local SQLite and hosted Supabase configurations.
See [deployment guidance](DEPLOYMENT.md) and [mobile setup](mobile/README.md).
