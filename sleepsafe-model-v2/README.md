# SleepSafe model v2

Looks at a baby in a crib from above and reports:

- **position:** supine (on the back), prone (on the tummy) or side
- **face:** clear, partial or blocked
- **alarms:** `NOT ON BACK` and `FACE NOT CLEAR`

**Research prototype. Not a medical or safety device. It must not replace an adult checking on the baby.**

## Run it

    cd sleepsafe-model-v2
    pip install -r requirements.txt
    python predict.py photo.jpg --head up
    python predict.py video.mp4 --head right --out result.mp4

`--head` is the side of the picture that the baby's head points to: `up`, `right`, `down` or `left`. A wrong value gives wrong results.
If the baby is small in the picture, add a box around it: `--roi x0,y0,x1,y1`.

## Live camera

    python serve/server.py --bundle model --head right --token SECRET
    python serve/client_roi.py --url http://SERVER:8000 --token SECRET --camera 0 --roi 300,120,900,620

`POST /frame` takes a JPEG and answers with the position, the face and the alarms. `GET /status` shows the alarms of every device.

## Cloud server

The model also runs online, as a free web service on [Render](https://render.com) built from this repository.

| Setting on Render | Value |
|---|---|
| Source | this repository, branch `main` |
| Language | Python 3 |
| Plan | Free |
| Build command | `cd sleepsafe-model-v2 && pip install -r requirements.txt gunicorn` |
| Start command | `cd sleepsafe-model-v2 && gunicorn -w 1 --threads 4 --timeout 120 -b 0.0.0.0:$PORT "serve.server:create_app('model', '$HEAD', '$TOKEN')"` |
| Environment variable `HEAD` | side of the picture the baby's head points to: `up`, `right`, `down` or `left` |
| Environment variable `TOKEN` | the access token. Set it on Render only. Never write it in this repository |

Keep `-w 1`: the alarm timers are kept in memory, so there must be only one server process.

- **Check that it is running:** open `/health` at the server address. It should answer `"ok": true`.
- **After changing files in this folder:** in Render, choose Manual Deploy, then Deploy latest commit. A push does not update the server by itself when the service uses the public repository address. A new deploy clears the alarm history.
- **First request after a break:** the free server sleeps after 15 minutes without requests and needs about a minute to wake up.

Tested on 2 January 2027 with a 125-second video sent from Google Colab at one picture per second. Both unsafe periods raised the alarms about 7 seconds after they began, and the safe periods raised none. This shows that the connection and the alarms work. It is not an accuracy result.

## What is different from `sleepsafe-model`

| | `sleepsafe-model` | `sleepsafe-model-v2` |
|---|---|---|
| Source run | `20261229-113716_A_continued_air400_369378` | `20261229-204525_A_upright_bfcf36` |
| Picture | as filmed | turned so that the head is at the top |
| Position alarm | prone only | not on back (prone or side) |
| Face | left out | separate crop of the head, with its own alarm |

Both use MobileNetV3-Small (1.5M parameters, 224 x 224, 6 MB ONNX, no GPU needed).

## Results

Final test, used once:

| Test | Result |
|---|---|
| Position, video of a home not used in training | 48 of 66 right (73%), prone caught 12 of 12 |
| Position, photos | 423 of 512 right (83%), prone caught 199 of 207 |
| Face, photos, head area given | 297 of 339 right (88%), covered faces caught 62 of 67 |
| Face, same video, head area given | 50 of 58 right (86%) |

Alarm levels, chosen on validation pictures (so these are not test results):

| Alarm | Level | Photos: caught / false | Video, one home: caught / false |
|---|---|---|---|
| NOT ON BACK | 0.65 | 195 of 214 / 41 of 210 | 44 of 44 / 0 of 6 |
| FACE NOT CLEAR | 0.60 | 74 of 81 / 24 of 256 | 38 of 38 / 0 of 6 |

An alarm rings about 6 to 7 seconds after the danger starts, and stops about 7 seconds after it ends.

## Known limits

- The video test is one home with few scenes and no side-sleeping. 36 of its 66 position labels were corrected from side to supine and should be confirmed by a second person.
- It does not find the baby or the head by itself. If the baby turns round, `--head` becomes wrong. An empty crib still gets an answer.
- "Partial" and "blocked" are often confused. Use "face not clear".
- Not tested on premature babies, in hospitals, on adult beds or on a live camera.

## Data

Trained on photos from Roboflow Universe datasets and on frames of the [AIR-400](https://github.com/michaelwwan/air-400) infant videos, which are licensed for non-commercial use. No training pictures are in this repository.
