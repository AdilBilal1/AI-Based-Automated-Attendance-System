# Deploying on Streamlit Community Cloud

The app is deployed at:

<https://ai-based-automated-attendance-system.streamlit.app/>

## Required repository files

These are committed on `main` and are enough for Community Cloud:

| File | Purpose |
|---|---|
| `app.py` | Main entrypoint (Registration) |
| `pages/` | Recognition, Liveness, Live Attendance, Attendance Admin |
| `requirements.txt` | Python dependencies, including CPU PyTorch |
| `packages.txt` | `libgl1` and `libglib2.0-0` for OpenCV |
| `models/*.onnx`, `models/*.pth` | YuNet, SFace and MiniFASNetV2 weights |
| `.streamlit/config.toml` | Server settings |

`models/` is now tracked intentionally. Earlier it was gitignored, which made
the cloud app fail model verification because the weights were never cloned.

## App settings

- Repository: `AdilBilal1/AI-Based-Automated-Attendance-System`
- Branch: `main`
- Main file path: `app.py`
- Python version: **3.12** (matches the pinned CPU PyTorch wheel)

`requirements.txt` installs `torch==2.15.0+cpu` from
`https://download.pytorch.org/whl/cpu`, so the large CUDA build is avoided.

After a dependency or model change, open the app menu and use **Reboot app**
(or **Clear cache**) so the container reinstalls the environment.

## Webcam limitation

Streamlit Community Cloud runs on a server with **no webcam**. Live camera
pages will show a camera error by design. Use the **browser snapshot fallback**
on the Registration, Recognition, Liveness and Live Attendance pages, or run
the app locally (`streamlit run app.py`) for real live-camera operation.

Active liveness normally needs a live sequence; a single browser snapshot is
not a full liveness proof. This is documented in `PROJECT_DOCUMENTATION.txt`.

## Data persistence

Community Cloud containers are ephemeral:

- `data/attendance.db` and the default encryption key under
  `~/.config/face-attendance/` may disappear on reboot or redeploy.
- Enrollments and attendance are therefore suitable for demonstrations, not
  production record keeping.

For persistent deployment, set `FACE_ATTENDANCE_DB_PATH` and
`FACE_ATTENDANCE_KEY_FILE` to persistent storage and back up the database and
key together. Without the original key, existing embeddings cannot be
decrypted.

## Administrator access

The admin panel keeps the existing development default `admin` / `admin123`.
The UI shows a warning while the default is active. Set a strong passcode with
`FACE_ATTENDANCE_ADMIN_PASSCODE` in the deployment environment before sharing
the app.
