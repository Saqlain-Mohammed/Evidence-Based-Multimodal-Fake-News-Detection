# ClaimVen speech detection

Run `python -m training.provision_voice` in the project environment with ONNX Runtime installed. This verifies the existing W2V2-AASIST checkpoint or downloads the pinned 1.26 GB file. Start the local server and open AI Detector → Audio → AI-generated speech. The server loads the model on the first usable sample.

`CLAIMVEN_AUDIO_PRIMARY=auto` selects the model when installed locally. Use `voice` to require it or `legacy` to restore the previous checks. Vercel excludes the local model. Select the edits option for separate conversion and splice analysis.

The detector processes up to five evenly spaced windows of 4.0375 seconds each, resampled to mono at 16 kHz. Short usable windows repeat to fill the model input. Silent or very quiet windows and clips under one second receive no score. Audio with sufficient energy can include music or noise. Use clear speech only. M4A decoding covers the first two minutes. A short manipulated section may be missed or outvoted.

The class-balanced calibration from `evaluation/speech_transfer.py` uses 72 public clips. The median usable score at or above 0.5 yields likely synthetic speech. Lower scores yield likely recorded speech. A score cannot authenticate a speaker or prove origin.

## Signed audio declarations

Install `c2pa-python==0.39.1` from the research requirements for offline Content Credential checks. MP3, WAV and M4A uploads are checked using the original bytes. If a signed creation action declares trained algorithmic media and the signature and file binding validate, the speech report shows **AI generation declared**. Signer trust is reported independently. The acoustic score and model verdict remain available in the audio signal. Filenames and unsigned tags cannot trigger this result.

The acoustic model missed a 36-second synthetic voice sample with a 7.5% median score. A signed credential naming ElevenLabs disclosed generation. Removing the credential preserved the decoded waveform. A re-encoded or stripped copy can still be missed. This case does not change the acoustic benchmark.

## Evaluation

Run `python -m evaluation.voice_generation` with the In-the-Wild viewer blocks cached by `evaluation.wild_speech_trial.block` at offsets in `range(542, 33000, 811)`. The script checks file hashes and excludes calibration IDs and matching hashes. Use a fresh results directory when changing weights, calibration or sampling. The current summary is in `evaluation/voice_generation_metrics.json`.

105 of 116 scored clips were correct. One additional file received no score. The new-speaker subset had 17 correct out of 21, with three false alarms among ten genuine recordings. Speakers recur in the benchmark and pretraining overlap is unknown. The earlier first-window multilingual check scored 53 of 80. Treat this release as experimental.
