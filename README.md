# DubPad API

This service is the DubPad Rust API. It accepts audio, runs the persistent HTDemucs worker, and stores the original plus four complete synchronized stems under project storage. PostgreSQL stores project/job metadata and stem storage keys; WAV data is stored on disk, not in PostgreSQL. Audio analysis and timeline generation run entirely in the browser. The backend is responsible only for instrument separation and delivery of full-length stems.

## Run locally

Install Rust and PostgreSQL, create an empty development database, copy `.env.example` to `.env`, set `DATABASE_URL`, then run `cargo run` from this directory. On startup the service applies the embedded SQLx migrations, creates the upload directory, removes incomplete `.uploading` files, and requeues jobs left in `RUNNING` state. Do not point development or tests at a production database. `cargo test` never reads `DATABASE_URL` or applies migrations.

### Environment variables

| Variable | Default | Purpose |
| --- | --- | --- |
| `HOST` | `127.0.0.1` | Bind interface |
| `PORT` | `8787` | HTTP port |
| `DATABASE_URL` | required | PostgreSQL connection string |
| `DATABASE_MAX_CONNECTIONS` | `10` | SQLx pool limit |
| `UPLOAD_DIR` | `./data/uploads` | Upload staging directory; project assets are stored in sibling `data/projects` |
| `AUDIO_JOB_TTL_SECS` | `86400` | Retention limit for temporary uploads and terminal job metadata; successful project assets are retained |
| `MAX_UPLOAD_BYTES` | `1073741824` | Maximum streamed upload size (1 GiB) |
| `JOB_CONCURRENCY` | `1` | Must remain one while the single-model worker is enabled |
| `JOB_POLL_INTERVAL_MS` | `500` | Durable job queue poll interval |
| `DEMUCS_PYTHON` | `/home/rizekishimaro/.venvs/demucs/bin/python` | Existing Demucs environment executable |
| `DEMUCS_WORKER_SCRIPT` | `./worker/demucs_worker.py` | Persistent JSON-lines inference worker |
| `DEMUCS_DEVICE` | `auto` | `auto`, `cuda`, or explicit `cpu`; `cuda` fails startup when unavailable |
| `DEMUCS_ALLOW_CPU_FALLBACK` | `false` | Must be explicitly enabled to permit CPU when `auto` cannot see CUDA |
| `DEMUCS_STARTUP_TIMEOUT_SECS` | `600` | Model startup timeout |
| `DEMUCS_CANCEL_TIMEOUT_SECS` | `60` | Grace period for segment-boundary cancellation before killing the child |
| `CORS_ALLOW_ORIGINS` | `http://localhost:5173` | Comma-separated allowed browser origins |
| `RUST_LOG` | `soniclab_backend=info,tower_http=info` | Tracing filter |

`SONICLAB_TEST_DATABASE_URL` is an optional, separate URL used only by the explicit persistence integration test. The test wraps its insert/read in a transaction and rolls it back. It must reference a disposable test database with the migration already applied; the test itself does not run migrations.

## API v1

OpenAPI JSON is served at `/api/v1/openapi.json` and the Swagger UI at `/swagger-ui`.

Errors use `{ "error": { "code": "...", "message": "..." } }`.

| Method and path | Behavior |
| --- | --- |
| `GET /api/v1/health` | Liveness response |
| `POST /api/v1/projects` | Create `{ "name": "...", "description": "..." }` |
| `GET /api/v1/projects/:project_id` | Project, audio/job metadata, and persistent stem availability |
| `GET /api/v1/projects/:project_id/stems/:stem_name` | Stream a complete persistent WAV stem; supports HTTP byte ranges |
| `POST /api/v1/projects/:project_id/audio` | Multipart upload: `file`, `sample_rate`, `channels`, `frame_count` |
| `GET /api/v1/projects/:project_id/audio` | List audio metadata |
| `POST /api/v1/projects/:project_id/jobs` | Create a separate job with `analysis_strategy` (`mix_first` or `drums_first`) and optional `beats_per_bar` (default `4`) |
| `GET /api/v1/jobs/:job_id` | Read durable job state |
| `POST /api/v1/jobs/:job_id/cancel` | Cancel a queued or running job |
| `GET /api/v1/jobs/:job_id/events` | WebSocket; sends current state then matching progress events |
| `GET /api/v1/jobs/:job_id/stems` | List WAV stems and sample metadata for a successful job |
| `GET /api/v1/jobs/:job_id/stems/:stem_name` | Stream `drums`, `bass`, `other`, or `vocals` WAV; supports a single `Range: bytes=start-end` request and returns `206` / `Content-Range` when partial |

Stem listing returns `job_id`, `job_status`, and a `stems` array. Each stem includes `name`, `sample_rate`, `channels`, `frame_count`, `duration_seconds`, `audio_format` (`wav`), and `file_size_bytes`. The project endpoint also exposes persistent stem URLs and frame metadata. Audio routes stream files in 64 KiB blocks and support closed, open-ended, and suffix byte ranges; successful ranges return `206` with `Content-Range`, `Accept-Ranges`, and `Content-Length`. Invalid or unsatisfiable ranges return `416`. Project stem paths are resolved from database storage keys and checked against the project storage root.

Upload size is bounded both at the HTTP body layer and while streaming to a temporary upload file. At inference time the worker checks decoded sample rate, channel count, and frame count against uploaded metadata, rejects channel layouts other than mono or stereo, restores each output to the original sample rate and exact frame count, and records explicit tail adjustment metadata. On successful finalization, each full stem and the original are copied to same-directory temporary files, synced, and published atomically without replacing existing project assets. Stem references, original path and successful job state are committed together. Temporary inference output is removed after commit; failed output remains available for recovery/TTL cleanup. Existing legacy chunk tables and files are left untouched, but no active route or separation code creates new chunk records or WAVs.

The queue is durable in PostgreSQL, not an in-memory work queue. A single Rust supervisor owns one persistent Python child/model and claims jobs using `FOR UPDATE SKIP LOCKED`. Worker crashes fail the active attempt and the supervisor restarts with backoff; queued jobs remain in PostgreSQL. At API restart, interrupted `RUNNING` jobs are requeued. Running cancellation sets `cancel_requested`, sends a command over the worker's JSON-lines stdin, and marks the row `CANCELLED` only after the worker acknowledges cancellation at a Demucs segment callback. If acknowledgement times out, Rust kills the worker and marks the job `FAILED`, never falsely `CANCELLED`. The WebSocket stream is transient; clients can reconnect and fetch durable state.

The worker first verifies the HTDemucs config and every checkpoint file are already present in the Hugging Face cache. It sets Hugging Face offline mode and blocks Demucs' `torch.hub` download fallback. Startup emits the actual device and CUDA visibility. On the current managed shell, the requested venv has CUDA-enabled PyTorch but the process cannot communicate with the NVIDIA driver, so `torch.cuda.is_available()` is false; with the default no-fallback policy the worker correctly refuses readiness. Run the API from the normal terminal where the RTX 4080 is visible, or explicitly configure CPU if that is intended.

## Timing and browser pipeline boundary

`models::audio_asset::InferenceTimingManifest` defines the intended inference boundary. Integer source sample positions are authoritative. `SampleRange` carries exact section core bounds, expanded processing bounds (including overlap), and exact trim offsets back to the core. Seconds are derived from samples and sample rate. Output sample rate/frame count, each stem's source mapping, and measured processing offsets are represented explicitly; offsets remain absent until measured. Implementations must preserve the frontend's overlap/core-region trimming behavior and original sample coordinates, never independently round stem boundaries, stretch audio silently, or invent offsets.

The backend does not run beat or downbeat detection and does not generate beat grids. After separation completes, the browser analyzes the original decoded audio and uses its detected beat/downbeat frame positions to slice all four full-length stems at identical source-frame boundaries. The backend returns the original audio metadata and complete stem URLs; it does not choose section boundaries or shift individual stems. The web app uses `VITE_RUST_API_URL` when the Rust backend is hosted separately from the frontend.
