# SleepSafe model

Research prototype that classifies a baby's sleep position (supine, side, prone) from a picture.

**Not a medical or safety device. It must not replace adult supervision or safe-sleep practice.**

## Run it
    pip install -r requirements.txt
    python predict.py photo.jpg

## Use it in an app
- One picture: `from predict import predict`
- Live video: send about 2 frames per second to `sleepsafe.video.AlertState`. It smooths the results and applies the alarm timers saved in `model/bundle.json`.
- `model/model.onnx` input: float32, 1 x 3 x 224 x 224, RGB, values 0 to 255. See `model/bundle.json`.

## Known limits
- Test images like the training data: 82.6% position accuracy, 96.1% of prone cases caught, 43.0% false prone alarms.
- In a home not seen in training it raised a prone alarm on every frame (32 frames).
- The airway output is not reliable in video, so `predict.py` leaves it out.

Source run: `20261229-113716_A_continued_air400_369378`
