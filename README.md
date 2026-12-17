# MORPHIX

> **Status: prototype.** MORPHIX is an experimental pipeline for generating and
> editing short AI videos on free cloud GPUs. It is not production software: there
> is no test suite, job state is kept in memory (lost on restart), sessions are
> in-memory, and the whole thing has not been validated end-to-end in a clean
> environment. Treat it as a proof of concept.

MORPHIX generates short videos from a text prompt, from one or two photos
(first and last frame), or edits an existing video with a new instruction, optionally
guided by a reference photo. Output is 1080p MP4 with the segments stitched into a
single clip.

## How it works

```mermaid
flowchart LR
    P[Prompt] --> T2V[Wan 2.2 T2V, GGUF Q4_K_M + LightX2V LoRA]
    F[1-2 photos] --> I2V[Wan 2.2 I2V / first-last frame]
    V[Video + instruction] --> VID[Wan 2.2 low-noise refine]
    V2[Video + reference photo] --> VACE[Wan 2.1 VACE 14B]
    T2V --> UP[Real-ESRGAN x2]
    I2V --> UP
    VID --> UP
    VACE --> UP
    UP --> S[Overlapping segments, cross-faded by the Rust tool costura]
    S --> E[ffmpeg H.264 1080p]
```

- **ComfyUI** runs one instance per GPU (`PARALLEL = 2` on a T4 x2). A job queue hands each segment to the first free GPU.
- **Long videos** are split into 81-frame segments with an 8-frame overlap. Segments are generated in parallel, then `costura` blends the overlaps and streams raw frames into ffmpeg.
- **Editing** keeps motion and composition by re-running only the last denoising steps of an existing clip.
- **Web app:** FastAPI with a login page, a single-page UI and a small JSON API. Served through an ngrok tunnel.

## Repository layout

```
morphix/
├── notebooks/morphix_kaggle.ipynb   # Original Kaggle notebook (run-all entry point)
├── src/morphix.py                   # Consolidated backend: setup, ComfyUI workers, pipelines, server
├── web/
│   ├── index.html                   # Main app UI
│   ├── login.html                   # Login page
│   └── bg.jpg                       # Login background
└── rust/costura.rs                  # Segment stitcher (compiled by the notebook)
```

`rust/costura.rs` is compiled at runtime by the notebook with `rustc`. The stitching
step has not been run outside Kaggle.

## Running it (Kaggle)

1. Import `notebooks/morphix_kaggle.ipynb`.
2. Set **Accelerator: GPU T4 x2** and **Internet: On**.
3. In *Add-ons → Secrets* add:
   - `NGROK_AUTHTOKEN`: your ngrok token
   - `MORPHIX_USERNAME` and `MORPHIX_PASSWORD`: the login for the web app
4. Click **Run All**. The first run downloads the Wan 2.1 and 2.2 weights (tens of GB), so it is slow.
5. Open the ngrok URL printed at the end and log in.

Outside Kaggle, `src/morphix.py` reads the same names from environment variables.
You still need the ComfyUI setup, the models and the paths that the script expects under `/kaggle/temp` and `/kaggle/working`.

## Limitations

- Requires two 16 GB GPUs in practice. `PARALLEL = 2` can be lowered to 1 if RAM runs out.
- Generation takes minutes per clip. Videos are capped at 15 seconds in the UI.
- Jobs and sessions are held in memory. Restarting the process drops the job history and logs everyone out.
- The web app has one shared account, no rate limiting, no per-user storage and no upload-size limits.
- The notebook depends on the ComfyUI, GGUF and custom-node versions that were available when it was written. Upstream changes may break it.
- Model licenses (Wan, LightX2V, Real-ESRGAN) apply on top of this repository's license. Check them before any commercial use.

## License

MIT. See [LICENSE](LICENSE).

## Author

Arthur Miyazaki - arthurmiyazaki@blackvoid.dev
