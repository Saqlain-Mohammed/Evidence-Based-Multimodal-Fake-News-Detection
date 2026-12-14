# ClaimVen news retrieval evaluation · 15 December 2026

## Findings

The new search improves citation coverage. **The 90% target remains unproven.** Keep the alternative paired model experimental.

| Live test on the same 64 claims | Claims with citations | Definitive answers on 48 binary claims | API errors |
| --- | ---: | ---: | ---: |
| [Expanded search before the archive and stricter filters](news_external.json) | 5 | 0 | 0 |
| [Final combined run](news_external_final.json) | 21 | 3 | 0 |

The final 21 citations include 10 archived ratings, 6 live published ratings, 4 potentially supporting passages and 1 potential contradiction. Citation counts measure retrieval. Their relevance has not been independently reviewed. Median response time was 6.70 seconds and the 95th percentile was 16.19 seconds. Network conditions, concurrency and provider availability varied.

- Of 24 supported claims, 3 received Genuine, 3 received Mostly true and 18 were unresolved. The 24 refuted claims all remained unresolved. The 16 claims labeled insufficient evidence all remained unresolved.
- Binary coverage was 3/48 (6.25%). The three definitive answers agreed with the labels. The sample is too small and one-sided to estimate accuracy. No AVeriTeC case received a citation.
- A separate positive control found a [Factly review](https://factly.in/pm-modis-ai-altered-video-is-falsely-shared-as-an-announcement-of-three-months-of-free-mobile-recharge/) for the original wording and a paraphrase of a three-month recharge offer. Changing the duration to six months left the claim unresolved. This example was used in development and excluded from reported performance.
- [Offline lookup](news_archive_trial.json) found 15 citations in the same 64 cases. Across 2,442 MoCHEG entries it found 688 exact wording matches. For 678 entries a returned URL matched the reference publisher host and path. The publisher archives and historical claims overlap by design. This is a retrieval test.

## Reproduction and limitations

With the backend running locally on port 8163 and the inputs below available, run `python -m evaluation.news_external` for a fresh live run and `python -m evaluation.news_archive_trial` for offline lookup. The live script sends only the public claim, without the label, reference URL or gold evidence. It saves a separate latest report. [Frozen membership](news_external_cases.json) includes 48 MoCHEG claims selected deterministically by ID after excluding duplicate claims and review URLs and checking against the indexed AVeriTeC train and dev records. The other 16 are the prior AVeriTeC development sample.

The final comparison combines a [19-case diagnostic replay](news_replay.json) with the remaining 45 cases. Two ellipsis cases were then rerun to keep quantities with the correct claim. This is a development regression test. Use fresh, independently reviewed claims before release. Re-run with the keyed services enabled and compare the same coverage, false-claim performance and source quality measures. Never tune thresholds on a final holdout.

## Evidence policy

With published sources enabled, ClaimVen queries Factly’s WordPress search and Bing News RSS alongside its existing feeds and indexes. These are discovery services. A result title, RSS summary, submitted link, AI score or image similarity alone cannot establish a factual verdict. The application checks up to six claims and reads up to eight unique pages under the existing public network and publisher access controls.

The local MiniLM embedding model retrieves candidates. A second MiniLM cross-encoder ranks up to five anchored passages per page. BART MNLI estimates agreement or contradiction. Numbers, names, dates, wording and direct quotes constrain these estimates. Estimates can be wrong, particularly for attributed speech, changing events, ambiguous names and unmentioned context.

A published review needs a matching claim and a successful same-publisher page retrieval. Exact matching ignores formatting. For other wording, the local models require cosine similarity of at least 0.82 and entailment of at least 0.94 in both directions. Additional rules compare names, their order, quantities, negation and scope. These conservative cutoffs are experimental. The interface shows the publisher's wording when matching succeeds. The publisher can still be mistaken. A rating on a caption does not authenticate the attached footage.

When search is off, the app can cite the original date and rating from an exact local archive match. This also provides context when a current page cannot be confirmed. An archive record alone leaves the factual verdict unresolved.

## Setup

- The two new discovery feeds work without keys. The backend flags `CLAIMVEN_FACTLY_SEARCH` and `CLAIMVEN_BING_NEWS` can each be set to 0. The backend exposes configuration booleans in `/api/config`. The report shows individual provider request status.
- Optional [Google Fact Check Tools](https://developers.google.com/fact-check/tools/api/reference/rest/v1alpha1/claims/search) and [Brave Web Search](https://api-dashboard.search.brave.com/api-reference/web/search/get) use `FACT_CHECK_TOOLS_KEY` and `BRAVE_SEARCH_API_KEY`. The current local reviewer uses [Ollama](../IMPLEMENTATION.md) by default. The optional OpenAI reviewer needs `CLAIMVEN_NEWS_AI_PROVIDER=openai`, `OPENAI_API_KEY` and `CLAIMVEN_NEWS_AI_MODEL`. Set secrets in the backend process environment and restart. The AI reviewer receives up to eight selected claim and passage pairs when live lookup is enabled. Ollama selects a relation for the original passage. The optional OpenAI reviewer must return a verbatim excerpt for a directional judgment. It cannot create a factual rating. Only mocked responses were tested for these three services.
- For local noncommercial research, run `python -m training.build_claim_archive`. The script verifies the pinned [MisinfoMe ClaimReview download](https://github.com/MartinoMensio/claimreview-data/releases/tag/2026_12_14) and indexes original publisher wording, URL, rating text and date from selected hosts. It excludes the project's own training and evaluation data as inputs. Credit Martino Mensio, [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). The derived SQLite index carries the same license. It stays outside Git and is disabled on Vercel. Set `CLAIMVEN_REVIEW_ARCHIVE=0` to turn it off locally.
- Use `python -m evaluation.news_data` for checksum-verified evaluation downloads. The [MoCHEG test mirror](https://huggingface.co/datasets/vcmt794/mocheg-test) names its data file `train.json`. Treat it as an external sample. We cannot establish independence from model pretraining or publisher archives. The public [DGM4 dataset](https://huggingface.co/datasets/rshaojimmy/DGM4) supplies the separate image-caption benchmark.

## Image and caption transfer

Run `python -m evaluation.news_dgm4`. The [recorded test](news_dgm4.json) includes 3,047 Washington Post pairs with 2,461 unique photos from the DGM4 test split. There are 2,078 original captions, 806 swaps and 163 attribute edits. Pairs sharing an image are correlated. This measures the paired classifier under a change in subject matter and label definition. It does not evaluate the full retrieval system, audio or video.

| Paired classifier | Accuracy | Balanced accuracy | Original captions incorrectly flagged |
| --- | ---: | ---: | ---: |
| Current | 34.1% | 50.8% | 1,976 / 2,078 |
| Experimental | 41.0% | 52.7% | 1,653 / 2,078 |
| Always original | 68.2% | 50.0% | 0 / 2,078 |

Both models fail this transfer test. Keep the alternative experimental and exclude paired classifier scores from factual verdicts.

