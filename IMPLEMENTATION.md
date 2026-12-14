# Project objectives and validation

## Verification workflow

The website, extension and mobile source use the same FastAPI analysis and report endpoints. The website supports files, text, article URLs, batch uploads, report export and history. Local mode shares history. Token mode restricts report access to the issuing account. Two analyses can execute concurrently per server process.

The detectors answer separate questions. WELFake models article patterns, HC3 models writing origin, and CIFAKE models historical image generation. CASIA supplies manipulation labels and pixel annotations. UADFV supplies paired original and deepfake clips. ASVspoof 2019 LA supplies bona fide and synthesized or converted speech. Two separate classifiers estimate general spoof risk and human-source voice conversion. A third detector uses PartialSpoof segment annotations to locate inserted synthetic speech in 160 ms windows. Each trained detector and its evaluation report are in `models/public/`.

Text and image inputs provided together invoke a separate Fakeddit classifier. Its macro F1 exceeded title-only and image-only comparisons on the mirror's deduplicated split. It predicts a community-derived benchmark label that includes satire. The final review policy preserves the individual scores instead of interpreting them all as probabilities of false news.

## Evidence and explanations

In **News Detector**, combine a typed claim, one public article URL and one attachment in a single report. A direct media URL can replace the attachment. A URL is fetched even with live search off. If a linked page fails and other inputs exist, the report identifies the missing input. For a silent clip without captions, describe the event in the claim field.

1. Vosk transcribes up to two minutes of English speech. RapidOCR reads up to eight sampled frames or the supplied image. A video can also receive generation, face manipulation, frame editing and synthetic speech checks when the corresponding models and speech are available. These are separate from fact verification.
2. The extractor alternates between the typed text, article, document, speech and frame text to select up to six distinct statements. The report retains their origins and compares the main claim against other submitted wording. A user-supplied comparison is always separate from published evidence.
3. **Search published sources** sends queries derived from claims to public providers. With it off, the report can compare supplied text and suggest local review links. With it on, the retrieval pipeline searches available indexes and online providers. Google News headlines are leads. Factly, Bing News, FactCheck.org and Wikipedia supply candidate pages. An optional local archive can locate older reviews and cite their dated wording offline. See the [retrieval evaluation](evaluation/NEWS_RETRIEVAL.md). Google Fact Check Tools and Brave Search are optional when configured. The local hybrid index combines keyword and embedding searches with reranking. Benchmark labels never determine a verdict.
4. The extractive RAG step matches retrieved passages to claims. A cross-encoder reranks relevant passages. BART MNLI estimates support or contradiction and checks for entailment in both directions when a review uses different wording. An identical passage can establish a wording match. The report quotes retrieved content, links to the page and keeps unresolved matches under related links. Self-links and future publications cannot corroborate a claim. Factual ratings require a matching published review or a supported structured reference. Disagreement, partial coverage and missing evidence remain visible. A rating scoped to the typed claim does not authenticate an attached clip.
5. AI Detector reports focus on model outputs, file signals and limitations. Source search, news comparisons and citations belong to News Detector.

### Direct facts and optional AI review

For simple present-tense capital and continent statements the News backend first identifies the country, retrieves its record and compares the asserted value, including negation. The check requires a recognized city for capital comparisons. It skips ambiguous cases such as multi-capital countries and historical wording. Broader claims continue through the usual evidence search. The local snapshot in `backend/resources/country_facts.json` contains selected fields and city names adapted from [GeoNames](https://www.geonames.org/export/) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Refresh it with `python -m training.build_country_facts`. With live search enabled, the backend checks the public country file, cached for up to six hours. A failed download leaves the dated local record available. A conflicting record triggers general search. The [Telangana government profile](https://www.telangana.gov.in/about/state-profile/) supplies a separate state-capital reference.

ClaimVen uses Ollama locally by default. Start the Ollama desktop app, confirm `ollama list` includes `llama3.2:3b`, and start the backend. If the model is missing, run `ollama pull llama3.2:3b`. Open News Detector and select **Search published sources**. Search providers receive queries. Llama runs on the backend machine and receives up to eight verified claim and passage pairs within a 3,200-byte text budget. The report shows the review status under Verification details. Look under Related links for unresolved comparisons. Direct geographic facts and published ratings skip this step.

The reviewer returns labels keyed by passage ID. The server supplies the actual quotation. Disagreement with a decisive local comparison makes the relation inconclusive. Invalid results or timeouts preserve the original comparisons. Llama cannot issue a factual verdict or add sources. News follow-up questions with claim context use the same local model by default and fall back to report excerpts. The assistant can still misinterpret a source.

Set `CLAIMVEN_NEWS_AI_PROVIDER=off` to disable the reviewer. `CLAIMVEN_OLLAMA_MODEL` selects the local model. Set `CLAIMVEN_OLLAMA_CPU=0` to allow GPU scheduling. Review is disabled by default on Vercel. Only an explicit `CLAIMVEN_NEWS_AI_PROVIDER=openai` with `OPENAI_API_KEY` and `CLAIMVEN_NEWS_AI_MODEL` enables the paid alternative. Restart the backend after changing its environment. Run `python -m pytest tests/test_ollama_news.py tests/test_basic_facts.py` to check provider selection and fallback behavior.

For local setup install the root requirements and `backend/requirements-research.txt`. Run `python training/install_transcription.py` for Vosk. Follow the local evidence retrieval steps in [the training guide](training/COLAB.md#local-evidence-retrieval) for the model cache and optional indexes. Without those resources speech or semantic comparisons may be unavailable. Run `python -m pytest tests/test_news_analysis.py tests/test_claim_evidence.py` for offline regression checks.

The AI-image CNN provides Grad-CAM attention. The CASIA mask model uses actual pixel annotations and reports mean intersection over union. Its low overlap limits the conclusions that can be drawn from highlighted regions. The video CNN/GRU uses temporal information across sampled frames and exposes their timestamps. Its ten-clip held-out test reached chance accuracy. A competing temporal residual classifier performed worse on validation and was not selected. A separate CSVTED frame-deletion detector found a candidate within two frames of the annotated deletion in 17 of 21 edited test clips. Its default clip threshold also flagged all five originals. The application labels these signals experimental.

## Client validation

The web workflow has been exercised on desktop and mobile-width layouts, including two-file submission, opening each report and the model registry. The Edge extension was loaded in a temporary profile and submitted a real analysis with a report link. Chrome/Edge and Firefox packages support selection, whole-page, image and video inputs. The Expo app supports camera, file inputs, microphone recordings, incoming shares, expandable evidence and report sharing. An Android release build, signed with a development key and containing ARM64 and x86-64 libraries, was installed on an x86-64 emulator. The inbound text share reached the form and produced a real server-side report. The iOS JavaScript bundle was exported. Native iOS and physical-device tests remain open.

## Open validation and research work

- Reliable real-world factual adjudication and a jointly labelled four-input text, image, publisher and evidence model. The paired model handles title and image.
- Corpus-wide plagiarism and paraphrase detection. The implemented comparison is reference-scoped.
- Reliable localization and manipulation subtypes across external image datasets, independently validated video tamper intervals, generalization to other audio editing techniques and speaker-specific clone attribution.
- Larger independent video and contemporary generator benchmarks, non-English validation, and external assessments of robustness to recompression and editing.
- Signed native distribution, iOS compilation on macOS and full device/browser compatibility testing.

## Reproduction

Use the acquisition and training commands in [the project guide](PROJECT_GUIDE.md). Media importers retain source groups, reject cross-split byte collisions and preserve the official ASVspoof partitions. Raw corpora, user submissions, local credentials and report history stay outside the repository. The model reports contain split sizes, metrics and protocol-specific caveats.
