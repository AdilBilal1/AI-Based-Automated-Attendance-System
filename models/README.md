# Pretrained models

This project uses three official, freely available pretrained models. The
weights are **not committed to Git**; they are downloaded by
`scripts/download_models.py` and verified against pinned SHA-256 hashes.

| Model | File | Source | License | Size |
|---|---|---|---|---|
| YuNet face detector | `face_detection_yunet_2023mar.onnx` | [OpenCV Zoo / YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) | MIT | 232,589 B (0.22 MiB) |
| SFace face recognizer | `face_recognition_sface_2021dec.onnx` | [OpenCV Zoo / SFace](https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface) | Apache-2.0 | 38,696,353 B (36.90 MiB) |
| MiniFASNetV2 anti-spoofing | `2.7_80x80_MiniFASNetV2.pth` | [Minivision Silent-Face-Anti-Spoofing](https://github.com/minivision-ai/Silent-Face-Anti-Spoofing/tree/master/resources/anti_spoof_models) | Apache-2.0 | 1,849,453 B (1.76 MiB) |

Pinned checksums:

```text
8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4  face_detection_yunet_2023mar.onnx
0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79  face_recognition_sface_2021dec.onnx
a5eb02e1843f19b5386b953cc4c9f011c3f985d0ee2bb9819eea9a142099bec0  2.7_80x80_MiniFASNetV2.pth
```

The full rationale, compatibility notes and troubleshooting are in
[`docs/MODELS.md`](../docs/MODELS.md).

## Quick verification

From the project root:

```bash
sha256sum -c models/checksums.sha256
python scripts/test_models.py
```

Do not replace a failed download with an unrelated model file.
