"""ClaimVen CPU sampling policy for nakas/GPTTrace video v8, CC BY-SA 4.0."""
from functools import lru_cache
from threading import Lock

import cv2
import numpy as np
from scipy.special import expit

from training.provision_video import DIGEST, MODEL, SOURCE, verify

THRESHOLD = 2.0797  # Published served threshold in logit units.
VERSION = 'gpttrace-v8-3'
_lock = Lock()


class VideoInputError(ValueError):
    """A video cannot supply samples for the generation classifier."""


def frame_tensor(frame):
    height, width = frame.shape[:2]
    side = min(height, width)
    y, x = (height - side) // 2, (width - side) // 2
    crop = frame[y:y+side, x:x+side]
    rgb = cv2.cvtColor(cv2.resize(crop, (448, 448), interpolation=cv2.INTER_CUBIC), cv2.COLOR_BGR2RGB)
    return np.ascontiguousarray(rgb.transpose(2, 0, 1)[None], dtype=np.float32) / 127.5 - 1


@lru_cache(maxsize=1)
def session():
    import onnxruntime as ort
    verify(MODEL)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 5
    options.add_session_config_entry('session.intra_op.allow_spinning', '0')
    return ort.InferenceSession(str(MODEL), options, providers=['CPUExecutionProvider'])


def sample(path):
    capture = cv2.VideoCapture(str(path))
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if count < 2 or not np.isfinite(fps) or fps <= 0:
            raise VideoInputError('This video has no readable frame sequence.')
        positions = sorted({round((count - 1) * fraction) for fraction in (.15, .5, .85)})
        frames = []
        for position in positions:
            if position and not capture.set(cv2.CAP_PROP_POS_FRAMES, position):
                raise VideoInputError('Unable to seek in this video. Try exporting it as an MP4.')
            ok, frame = capture.read()
            if not ok:
                raise VideoInputError('A sample could not be decoded. Try exporting the video as an MP4.')
            frames.append(frame_tensor(frame))
        return frames, [round(i / fps, 3) for i in positions], count
    except (cv2.error, ValueError, OverflowError) as exc:
        if isinstance(exc, VideoInputError):
            raise
        raise VideoInputError('Unable to decode this video. Try exporting it as an MP4.') from exc
    finally:
        capture.release()


def classify(path):
    frames, times, count = sample(path)
    with _lock:
        model = session()
        logits = [model.run(['logit'], {'pixel_values': frame})[0].item() for frame in frames]
    if not np.isfinite(logits).all():
        raise RuntimeError('Invalid output from the video detector.')
    median = float(np.median(logits))
    score = float(expit(median))
    verdict = 'Likely AI-generated' if median >= THRESHOLD else 'Likely recorded'
    above = sum(value >= THRESHOLD for value in logits)
    explanation = (f'{above} of {len(times)} sampled frames reached the generation threshold. '
                   'The median score determines the prediction. Short edits, face swaps and synthetic audio can go undetected.')
    return dict(id='video', version=VERSION, name='AI video generation', status='analyzed',
                revision=DIGEST, qualified=False, verdict=verdict, probability=score, model_score=score,
                decision_threshold=float(expit(THRESHOLD)), scope='Fully generated video',
                sampled_seconds=times, frame_scores=expit(logits).tolist(),
                frame_coverage=dict(inspected=len(times), total=count), explanation=explanation,
                model_source=SOURCE)
