# ClaimVen multimodal news check · 14 December 2026

See the [follow-up evaluation](NEWS_RETRIEVAL.md) for the expanded news search and independent caption tests.

## Release decision

The evidence does not support a 90% accuracy claim. Keep the factual verdict restricted to verified references. A correct extraction is only the first step. The verifier also needs evidence about the same event, time and people.

## End-to-end measurements

| Local API suite | Correct / submissions | Unresolved | Median | 95th percentile |
| --- | ---: | ---: | ---: | ---: |
| [Public text](news_public.json) | 0 / 16 | 16 | 11.84 s | 22.49 s |
| [Public uploads](news_uploads.json) | 0 / 8 | 8 | 14.25 s | 18.17 s |
| [Controlled uploads](news_media.json) | 10 / 10 | 0 | 8.89 s | 21.46 s |

All 34 requests returned without an API error. The public runs returned 73 candidate links and 29 page retrievals across requests. None of the public cases produced a verified citation that resolved the claim. Accuracy among decided public claims is undefined. This shows an evidence coverage failure, even though the service returned successfully.

All four extracted image passages reproduced the exact words. One of four speech passages did after the update, up from zero. Across the 64 reference words in [four synthetic speech clips](news_speech.json), the word error rate dropped from 25.0% to 9.38% (16 edits down to 6). This measures transcription only.

The final runs overlapped on the same machine. The earlier text baseline had a 3.57 s median, with fewer page reads and less concurrent work. These measurements do not isolate the cost of any individual change.

- **Public text.** Eight supported and eight refuted English claims from the pinned AVeriTeC development split, selected by SHA-256 order with duplicates removed. The API receives the wording alone. No gold evidence, review URL or label is submitted.
- **Public uploads.** Eight additional short, single-sentence claims with equal label counts, four rendered as text in images and four read by Windows speech synthesis. No typed hint is sent. These use the online lookup path. Exact words ignore punctuation and letter case. A single spelling change counts as a mismatch.
- **Controlled uploads.** Five true and five false geography statements, using two images, two silent videos, two speech recordings, two videos with speech, and two images with typed captions. Offline references enabled. This is a regression suite. The reporting logic and the regional reference list were improved after inspecting failures. It cannot estimate accuracy on unfamiliar news.
- **Interpreting the counts.** Coverage counts binary verdicts including explicitly scoped claim verdicts. Correct over all counts abstentions and request failures as unresolved. Accuracy on decided claims has no value at zero coverage. These are small development samples, with repeated runs, overlapping CPU load and variable live search results. Timing includes request and response on localhost, with history disabled. Each JSON file records individual results and elapsed seconds.

## What the tests exposed

1. A cited speech or screen claim could be correct in the detail panel and still leave the headline unresolved. A single resolved statement now has a scoped headline. No claim about the entire recording follows from that verdict. Duplicate statements across channels share one search.
2. The old eight-page limit could leave later claims with no page reads. The same budget now rotates through claims. Up to three publisher hosts can be read concurrently, with serial reads per host per request. Full Fact and Factly add local discovery over 24,244 article URLs from the initial build. The index contains URL words and links only. The server reads publisher pages before citing them.
3. Auditing five apparent contradictions exposed unrelated events and a publisher repeating the disputed claim. The new checks filter topic-only passages, require matching dates when years are specified, and exclude repeated review claims. An explicit publisher explanation can appear separately without a binary ruling. This conservative policy can miss legitimate paraphrases.
4. The first geography run returned 2/10 correct headlines. The scope fix raised that to 9/10. The remaining failure led to adding United Kingdom constituent capitals using the [British Council's England profile](https://study-uk.britishcouncil.org/why-study/about-uk/uk-nations/england) and [Four Nations](https://learnenglishteens.britishcouncil.org/study-break/video-series/word-street/four-nations).
5. Local speech recognition changed names and quantities in public examples. English news recordings of up to 30 seconds can receive a second pass with Whisper small.en when Vosk detects speech. It falls back if the model is absent, fails, or returns substantially unrelated wording. Longer recordings retain the existing Vosk path with its two-minute limit.

## Separate diagnostic checks

A combined request included typed text, a public article URL, video, and speech. The typed statement contradicted both the on-screen and spoken statements. Both comparisons were flagged, with the headline scoped to the submitted statement. A separate positive control used the wording from an indexed [Factly article](https://factly.in/pm-modis-ai-altered-video-is-falsely-shared-as-an-announcement-of-three-months-of-free-mobile-recharge/). The live lookup retrieved the review and returned the publisher's false rating. An exact-match control is excluded from the accuracy samples.

The title and image classifier was tested separately on 1,429 deduplicated Fakeddit pairs. The active score uses a 0.50 cutoff for this diagnostic. Its accuracy was 81.18%, balanced accuracy 57.00%, and macro F1 0.578. Only 48 of the 283 class-zero examples were correctly recognized. Always predicting the larger class would yield 80.20% accuracy. The alternative stacked classifier trained on 4,693 examples with its threshold selected on 2,381 validation examples. On the same test split it achieved 81.60%, 67.37% balanced accuracy and macro F1 0.687. This is a historical community-label task including satire. Neither model can certify factual truth. The candidate remains separate from the active checkpoint.

## Reproduce locally

Use the project Python environment, local test data and installed detectors. The optional preparation commands require network access. The media tests use Windows System.Speech. Run from the project root with the server on port 8163. The public and uploads tests send benchmark queries to configured providers. Results can change as publishers update their sites.

```powershell
python -m training.build_publisher_index
python -m training.prepare_news_asr
python -m evaluation.news_paired_trial
python -m evaluation.news_trial public
python -m evaluation.news_trial uploads
python -m evaluation.news_trial media
python -m evaluation.news_speech_trial
python -m pytest tests -q
```

For a fresh stacked candidate, run `python -m training.paired_stack artifacts/experiments/paired-new` with an unused output directory. Keep search credentials server-side. The public tests in this report used key-free lookup. Refresh the publisher index by rerunning its preparation command. Set `CLAIMVEN_PUBLISHER_INDEX=0` or `CLAIMVEN_NEWS_WHISPER=0` to disable the optional components.

## Remaining qualification work

Broaden independent publisher retrieval and evaluate exact source hits, event matching and reviewed paraphrases separately. Measure end-to-end decisions on a frozen, source-disjoint collection with real news footage and human speech across accents, compression levels and dates. Publish accuracy over all inputs, decision coverage, class-specific errors, and per-modality latency. Keep abstentions visible and never convert a media-generation score into a factual verdict.

