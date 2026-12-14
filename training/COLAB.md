# ClaimVen training and verification

1. Open [Colab](https://colab.research.google.com/) and upload **training/ClaimVen.ipynb**.
2. In Runtime → Change runtime type, select a free GPU if offered. The first setup cell checks availability.
3. Run the two setup cells. Select **artifacts/colab/bundle/public.zip** when prompted. Its SHA-256 is embedded in the notebook.
4. Run each detector's small check before its full cell. Save the returned ZIP before disconnecting. The runtime caches embeddings on its local disk.
5. To compare your own returned head locally, change the archive and version directory below as appropriate.

~~~powershell
.venv\Scripts\python.exe -m training.cloud_train text --limit 4
.venv\Scripts\python.exe -m training.import_candidate .\text.zip .\artifacts\candidates\v1
$env:CLAIMVEN_RESEARCH_HEADS = (Resolve-Path .\artifacts\candidates\v1).Path
~~~

Start the existing local API from that shell. The smoke command provisions local weights. Remove the environment variable and restart to disable comparisons. Existing primary models remain unchanged. To rebuild from prepared public files run python -m training.pack_colab followed by python -m training.make_colab. The ZIP is ignored by Git. Use the public datasets under their respective terms.

## Experimental scope

Frozen encoders feed trainable classification heads with six epochs, batches of eight and up to four gradient accumulation steps. CUDA enables mixed precision for head training. Separate logistic calibration precedes regression scoring at 0.5. Each report includes sample predictions, coverage, errors and intervals.

| Task | Components | Train | Calibration | Regression |
|---|---|---:|---:|---:|
| Text | DeBERTa-v3-small, first 256 tokens, plus 15 style features | 2,000 | 200 | 200 |
| Image | Community Forensics ViT-384 and pixel residual CNN | 767 | 256 | 384 |
| Video | Eight SigLIP frames, YuNet face crops, presence mask, temporal transformer | 61 | 32 | 48 |
| Speech | XLS-R 300M and W2V2-AASIST | 256 | 96 | 152 |

Text includes SemEval, Ghostbuster, HC3, MAGE and RAID. MAGE label 1 is human and becomes 0. RAID and MAGE use bounded prefixes of training CSVs, limiting diversity. Prefix and byte deduplication cannot establish author or prompt independence. CIFAKE training uses tiny images. OpenFake previews are a separate regression cohort. FakeParts measures full video synthesis. Face crops alone cannot establish face replacement. Speech uses ASVspoof training and calibration with In-the-Wild and CVoiceFake regression, sampling the first 4.04 seconds.

No independent qualification data is packaged. GenImage, full Community Forensics training images, FaceForensics++, Celeb-DF, DFDC and WaveFake are absent. Training on those datasets, testing unseen editing tools and phone recordings, and independent adjudication remain outstanding.

## Local evidence retrieval

~~~powershell
.venv\Scripts\python.exe -m training.provision_evidence retrieval reranker stance
.venv\Scripts\python.exe -m training.build_hybrid
.venv\Scripts\python.exe -m training.prepare_fever
.venv\Scripts\python.exe -m evaluation.hybrid_trial
~~~

Live lookup uses AVeriTeC training passages for SQLite full-text and MiniLM vector search. Reciprocal rank fusion gathers candidates before MS MARCO cross-encoder reranking. FEVER supplies Wikipedia leads. The crawler and NLI checks examine available publisher text. Source discovery alone cannot issue a verdict. The assistant reranks evidence for follow-ups and can generate an answer through a configured local language model. Otherwise it extracts report facts. Attribution uses exact five-word overlap and semantic matches.

The local diagnostic found 8/8 known passages and an annotated URL for 7/24 development claims whose sources existed in the index. Set CLAIMVEN_HYBRID_INDEX or CLAIMVEN_FEVER to 0 to disable the respective provider.
