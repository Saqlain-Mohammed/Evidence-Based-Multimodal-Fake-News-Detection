# ClaimVen detector files

The [model release](https://github.com/Saqlain-Mohammed/Evidence-Based-Multimodal-Fake-News-Detection/releases/tag/claimven-models-v1) contains the five files below. Use the repository at the same tag. Install the root requirements and the optional worker dependencies in `backend/requirements-research.txt`. Check SHA-256 before loading any downloaded file.

| Detector | Release file | Local path or setup |
| --- | --- | --- |
| Text | ai_text.joblib | Already tracked as `models/public/ai_text/model.joblib` |
| Text research | text-head.pt | Already tracked as `training/checkpoints/text/head.pt` with its recalibrated report |
| [Image V6](IMAGE_V6.md) | detectra.onnx | `data/public/image-v5/detectra.onnx` |
| [Video](VIDEO_GENERATION.md) | frames_fp16w.onnx | `data/public/gpttrace-v8/frames_fp16w.onnx` |
| [Audio](VOICE_GENERATION.md) | w2v2-aasist.onnx | Run `python -m training.provision_voice` or place the file under `data/cache/models--SpeechAntiSpoofingBenchmarks--W2V2-AASIST/blobs/` using its SHA-256 as the filename |

For the optional text comparison, cache the pinned Microsoft DeBERTa-v3-small backbone with `python -c "from training.cloud_features import Features; Features('text')"`. Set `CLAIMVEN_RESEARCH_HEADS` to the absolute path of `training/checkpoints` before starting the local server. The comparison is experimental. The primary text model remains unchanged.

## File integrity

```text
449bac006e3159abd3eedfb41cbcfa12b699e8eeea9a77d521cef8d74203a2e3  ai_text.joblib
54f1ac7ff1db5a0e9de5a0ec2afb0d79be4a6b3cf56209af6e0eceb9c7ea09de  text-head.pt
b5bd0fd699469b721b00f6a5626a2616b2b0a34283eece124d90451147ab7fc6  detectra.onnx
ef347d40d026370900653ab707e1dd66087af5686593eecb0b19a6b1c5d90819  frames_fp16w.onnx
837169def567cd68d94f7b5a6bd7ef55a7b64ea9cec61364944bcb66521e92d3  w2v2-aasist.onnx
```

## Model credits

These three ONNX files are unchanged upstream weights. Their licenses apply independently.

- [Detectra by s-gehring](https://huggingface.co/s-gehring/detectra-openfake) uses [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) for noncommercial use.
- [GPTTrace v8 by nakas](https://huggingface.co/nakas/gpttrace-video-v8) uses [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). See the [training data attribution](https://huggingface.co/nakas/gpttrace-video-v8/blob/871aa986c6df888d35b6e7747d3d6b5eeac65226/ATTRIBUTION.md).
- [W2V2-AASIST by SpeechAntiSpoofingBenchmarks](https://huggingface.co/SpeechAntiSpoofingBenchmarks/W2V2-AASIST) includes an [MIT license notice](https://huggingface.co/SpeechAntiSpoofingBenchmarks/W2V2-AASIST/blob/28cd1839f4b5c85ba7c5f09c2e12c3b1a835c4cc/LICENSE.source).
