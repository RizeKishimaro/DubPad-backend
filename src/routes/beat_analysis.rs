use std::{
    io::{BufRead, BufReader, Write},
    path::PathBuf,
    process::{Child, ChildStdin, ChildStdout, Command, Stdio},
    sync::{Mutex, OnceLock},
    thread,
    time::Instant,
};

use axum::{
    Json,
    extract::{Path, Query, State},
    http::StatusCode,
};
use serde_json::{Value, json};
use sqlx::PgPool;
use tokio::sync::{Semaphore, mpsc::UnboundedSender};
use uuid::Uuid;

use crate::{
    error::AppError,
    models::{beat_analysis::BeatAnalysisJob, job::ProcessingJob},
    services::storage,
    state::AppState,
};

static BEAT_ANALYSIS_LIMIT: Semaphore = Semaphore::const_new(1);
#[derive(serde::Deserialize)]
pub struct BeatAnalysisQuery {
    input_stem: Option<String>,
}

struct MadmomWorker {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
    startup_metadata: Value,
}
impl Drop for MadmomWorker {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}
static MADMOM_WORKER: OnceLock<Mutex<Option<MadmomWorker>>> = OnceLock::new();

#[utoipa::path(
    post,
    path = "/api/v1/jobs/{job_id}/beat-analysis",
    params(
        ("job_id" = Uuid, Path, description = "Successful HTDemucs separation job UUID"),
        ("input_stem" = Option<String>, Query, description = "Analysis source: drums (default) or mix")
    ),
    responses(
        (status = 202, description = "Beat analysis queued against the selected audio source", body = BeatAnalysisJob),
        (status = 404, description = "Separation job or selected audio source not found"),
        (status = 409, description = "Separation job has not succeeded")
    )
)]
pub async fn create_beat_analysis(
    State(state): State<AppState>,
    Path(job_id): Path<String>,
    Query(query): Query<BeatAnalysisQuery>,
) -> Result<(StatusCode, Json<BeatAnalysisJob>), AppError> {
    let job_id = parse_uuid(&job_id)?;
    let input_stem = parse_input_stem(query.input_stem)?;

    let job = sqlx::query_as::<_, ProcessingJob>("SELECT * FROM processing_jobs WHERE id = $1")
        .bind(job_id)
        .fetch_optional(&state.db)
        .await?
        .ok_or(AppError::NotFound)?;
    if job.status != "SUCCEEDED" {
        return Err(AppError::Conflict(
            "separation job must succeed before beat analysis".into(),
        ));
    }

    let (path, sample_rate, channels, frame_count) = if input_stem == "mix" {
        let (stored_path, rate, channel_count, frames) =
            sqlx::query_as::<_, (String, i32, i16, i64)>(
                "SELECT stored_path,sample_rate,channels,frame_count FROM audio_assets WHERE id=$1 AND project_id=$2",
            )
            .bind(job.audio_asset_id)
            .bind(job.project_id)
            .fetch_optional(&state.db)
            .await?
            .ok_or(AppError::NotFound)?;
        let path = tokio::fs::canonicalize(stored_path)
            .await
            .map_err(|_| AppError::NotFound)?;
        let upload_root = tokio::fs::canonicalize(&state.config.upload_dir)
            .await
            .map_err(|_| AppError::NotFound)?;
        let project_root =
            crate::services::project_storage::projects_root(&state.config.upload_dir);
        let project_root = tokio::fs::canonicalize(project_root)
            .await
            .map_err(|_| AppError::NotFound)?;
        if !path.starts_with(upload_root) && !path.starts_with(project_root) {
            return Err(AppError::NotFound);
        }
        (path, rate, channel_count, frames)
    } else {
        let project_stem = sqlx::query_as::<_, (String, i32, i16, i64)>(
            "SELECT storage_key,sample_rate,channels,frame_count FROM project_stems WHERE job_id=$1 AND stem_name='drums'",
        )
        .bind(job_id)
        .fetch_optional(&state.db)
        .await?;
        if let Some((key, rate, channel_count, frames)) = project_stem {
            let root = crate::services::project_storage::projects_root(&state.config.upload_dir);
            let path = crate::services::project_storage::resolve_storage_key(&root, &key)
                .map_err(AppError::Internal)?;
            let canonical_root = tokio::fs::canonicalize(root)
                .await
                .map_err(|_| AppError::NotFound)?;
            let path = tokio::fs::canonicalize(path)
                .await
                .map_err(|_| AppError::NotFound)?;
            if !path.starts_with(canonical_root) {
                return Err(AppError::NotFound);
            }
            (path, rate, channel_count, frames)
        } else {
            let drums = job
                .result_metadata
                .get("stems")
                .and_then(|stems| stems.get("drums"))
                .ok_or_else(|| {
                    AppError::Internal("successful separation has no drums metadata".into())
                })?;
            let sample_rate = drums
                .get("sample_rate")
                .and_then(Value::as_u64)
                .and_then(|value| i32::try_from(value).ok())
                .or_else(|| {
                    drums
                        .get("sampleRate")
                        .and_then(Value::as_u64)
                        .and_then(|value| i32::try_from(value).ok())
                })
                .ok_or_else(|| {
                    AppError::Internal("drums metadata has an invalid sample rate".into())
                })?;
            let frame_count = drums
                .get("frame_count")
                .and_then(Value::as_u64)
                .and_then(|value| i64::try_from(value).ok())
                .or_else(|| {
                    drums
                        .get("frames")
                        .and_then(Value::as_u64)
                        .and_then(|value| i64::try_from(value).ok())
                })
                .ok_or_else(|| {
                    AppError::Internal("drums metadata has an invalid frame count".into())
                })?;
            let channels = drums
                .get("channels")
                .and_then(Value::as_u64)
                .and_then(|value| i16::try_from(value).ok())
                .ok_or_else(|| {
                    AppError::Internal("drums metadata has an invalid channel count".into())
                })?;
            let path = storage::jobs_root(&state.config.upload_dir)
                .join(job_id.to_string())
                .join("drums.wav");
            (path, sample_rate, channels, frame_count)
        }
    };
    if sample_rate <= 0 || channels <= 0 || frame_count <= 0 {
        return Err(AppError::Internal(format!(
            "{input_stem} metadata contains non-positive audio dimensions"
        )));
    }
    tokio::fs::metadata(&path)
        .await
        .map_err(|_| AppError::NotFound)?;
    // Project cleanup is coordinated by project ID, not the separation job ID.
    // Hold this lease for the entire asynchronous analysis so expired-project
    // cleanup cannot remove the selected audio file while the detector reads it.
    let audio_lease = storage::acquire_audio_stream(job.project_id).ok_or(AppError::NotFound)?;

    let analysis = sqlx::query_as::<_, BeatAnalysisJob>(
        "INSERT INTO beat_analyses (separation_job_id, input_stem, sample_rate, channels, frame_count, model_version) VALUES ($1, $2, $3, $4, $5, $6) RETURNING *",
    )
    .bind(job_id)
    .bind(&input_stem)
    .bind(sample_rate)
    .bind(channels)
    .bind(frame_count)
    .bind("madmom-infer/0.2.0")
    .fetch_one(&state.db)
    .await?;

    let db = state.db.clone();
    let project_id = job.project_id;
    let beats_per_bar = job
        .request_metadata
        .pointer("/quantization/beats_per_bar")
        .and_then(Value::as_u64)
        .and_then(|value| u8::try_from(value).ok())
        .filter(|value| (2..=12).contains(value))
        .unwrap_or(4);
    let python = state.config.madmom_python.clone();
    let worker_script = state.config.madmom_worker_script.clone();
    let channels = channels as u16;
    tokio::spawn(async move {
        execute_analysis(
            db,
            analysis.id,
            job_id,
            path,
            sample_rate as u32,
            channels,
            frame_count as u64,
            project_id,
            input_stem,
            beats_per_bar,
            python,
            worker_script,
            audio_lease,
        )
        .await;
    });
    Ok((StatusCode::ACCEPTED, Json(analysis)))
}

#[utoipa::path(
    get,
    path = "/api/v1/jobs/{job_id}/beat-analysis",
    params(("job_id" = Uuid, Path, description = "Successful HTDemucs separation job UUID")),
    responses(
        (status = 200, description = "Latest beat analysis state and detector output", body = BeatAnalysisJob),
        (status = 404, description = "Beat analysis not found")
    )
)]
pub async fn get_beat_analysis(
    State(state): State<AppState>,
    Path(job_id): Path<String>,
) -> Result<Json<BeatAnalysisJob>, AppError> {
    let job_id = parse_uuid(&job_id)?;
    let analysis = sqlx::query_as::<_, BeatAnalysisJob>(
        "SELECT * FROM beat_analyses WHERE separation_job_id = $1 ORDER BY created_at DESC LIMIT 1",
    )
    .bind(job_id)
    .fetch_optional(&state.db)
    .await?
    .ok_or(AppError::NotFound)?;
    Ok(Json(analysis))
}

#[utoipa::path(
    get,
    path = "/api/v1/jobs/{job_id}/beat-analyses",
    params(("job_id" = Uuid, Path, description = "Separation job UUID")),
    responses(
        (status = 200, description = "All beat-analysis attempts, newest first", body = [BeatAnalysisJob]),
        (status = 400, description = "Invalid job UUID")
    )
)]
pub async fn list_beat_analyses(
    State(state): State<AppState>,
    Path(job_id): Path<String>,
) -> Result<Json<Vec<BeatAnalysisJob>>, AppError> {
    let job_id = parse_uuid(&job_id)?;
    let analyses = sqlx::query_as::<_, BeatAnalysisJob>(
        "SELECT * FROM beat_analyses WHERE separation_job_id = $1 ORDER BY created_at DESC, id DESC",
    )
    .bind(job_id)
    .fetch_all(&state.db)
    .await?;
    Ok(Json(analyses))
}

#[utoipa::path(
    get,
    path = "/api/v1/jobs/{job_id}/analysis",
    params(("job_id" = Uuid, Path, description = "Separation job UUID")),
    responses((status = 200, description = "Saved, versioned complete beat grid"), (status = 404, description = "Saved analysis not found"))
)]
pub async fn get_job_analysis(
    State(state): State<AppState>,
    Path(job_id): Path<String>,
) -> Result<Json<Value>, AppError> {
    let job_id = parse_uuid(&job_id)?;
    let result = sqlx::query_scalar::<_, Value>("SELECT result FROM beat_analyses WHERE separation_job_id=$1 AND status='SUCCEEDED' AND result IS NOT NULL ORDER BY finished_at DESC NULLS LAST, created_at DESC LIMIT 1")
        .bind(job_id).fetch_optional(&state.db).await?.ok_or(AppError::NotFound)?;
    Ok(Json(result))
}

fn parse_input_stem(value: Option<String>) -> Result<String, AppError> {
    let input_stem = value.unwrap_or_else(|| "drums".into());
    if matches!(input_stem.as_str(), "drums" | "mix") {
        Ok(input_stem)
    } else {
        Err(AppError::BadRequest(
            "input_stem must be either drums or mix".into(),
        ))
    }
}

fn parse_uuid(value: &str) -> Result<Uuid, AppError> {
    Uuid::parse_str(value).map_err(|_| AppError::BadRequest("job_id must be a UUID".into()))
}

async fn execute_analysis(
    db: PgPool,
    analysis_id: Uuid,
    job_id: Uuid,
    audio_path: PathBuf,
    sample_rate: u32,
    channels: u16,
    frame_count: u64,
    project_id: Uuid,
    input_stem: String,
    beats_per_bar: u8,
    python: PathBuf,
    worker_script: PathBuf,
    audio_lease: storage::AudioFileLease,
) {
    let _audio_lease = audio_lease;
    let _permit = match BEAT_ANALYSIS_LIMIT.acquire().await {
        Ok(permit) => permit,
        Err(error) => {
            let message = format!("beat analysis worker is unavailable: {error}");
            tracing::error!(%analysis_id, %message, "could not acquire beat analysis slot");
            if let Err(update_error) = sqlx::query(
                "UPDATE beat_analyses SET status='FAILED', error_message=$2, finished_at=now(), updated_at=now() WHERE id=$1",
            )
            .bind(analysis_id)
            .bind(&message)
            .execute(&db)
            .await
            {
                tracing::error!(%analysis_id, %update_error, "could not persist beat analysis failure");
            }
            return;
        }
    };
    let _ = sqlx::query(
        "UPDATE beat_analyses SET status = 'RUNNING', updated_at = now() WHERE id = $1",
    )
    .bind(analysis_id)
    .execute(&db)
    .await;

    let inference_started = Instant::now();
    let analysis_input_stem = input_stem.clone();
    let work = tokio::task::spawn_blocking(move || {
        analyze_wav(
            &audio_path,
            sample_rate,
            channels,
            frame_count,
            &analysis_input_stem,
            &python,
            &worker_script,
            None,
        )
    })
    .await;

    match work {
        Ok(Ok((result, decode_and_inference_ms))) => {
            tracing::info!(%analysis_id, input_stem = %input_stem, analysis_ms = decode_and_inference_ms, total_ms = inference_started.elapsed().as_millis(), stages = %result["analysis_metadata"]["worker"], "beat analysis complete");
            match crate::services::job_manager::build_beat_grid(
                job_id,
                project_id,
                sample_rate,
                channels,
                frame_count,
                beats_per_bar,
                &result,
            ) {
                Ok(beat_grid) => {
                    let _ = sqlx::query("UPDATE beat_analyses SET status = 'SUCCEEDED', result = $2, error_message = NULL, finished_at = now(), updated_at = now() WHERE id = $1")
                        .bind(analysis_id).bind(beat_grid).execute(&db).await;
                }
                Err(message) => {
                    let _ = sqlx::query("UPDATE beat_analyses SET status = 'FAILED', error_message = $2, finished_at = now(), updated_at = now() WHERE id = $1")
                        .bind(analysis_id).bind(message).execute(&db).await;
                }
            }
        }
        Ok(Err(message)) => {
            tracing::warn!(%analysis_id, %message, "beat analysis failed");
            let _ = sqlx::query("UPDATE beat_analyses SET status = 'FAILED', error_message = $2, finished_at = now(), updated_at = now() WHERE id = $1")
                .bind(analysis_id).bind(message).execute(&db).await;
        }
        Err(error) => {
            tracing::error!(%analysis_id, %error, "beat analysis task panicked");
            let _ = sqlx::query("UPDATE beat_analyses SET status = 'FAILED', error_message = 'analysis worker failed', finished_at = now(), updated_at = now() WHERE id = $1")
                .bind(analysis_id).execute(&db).await;
        }
    }
}

pub(crate) fn analyze_wav(
    path: &std::path::Path,
    sample_rate: u32,
    channels: u16,
    frame_count: u64,
    input_stem: &str,
    python: &std::path::Path,
    worker_script: &std::path::Path,
    progress: Option<UnboundedSender<String>>,
) -> Result<(Value, u128), String> {
    let started = Instant::now();
    let validation_started = Instant::now();
    validate_wav_metadata(path, sample_rate, channels, frame_count)?;
    let validation_ms = validation_started.elapsed().as_millis();
    if !python.is_file() {
        return Err(format!(
            "madmom-infer Python interpreter is missing: {}",
            python.display()
        ));
    }
    if !worker_script.is_file() {
        return Err(format!(
            "madmom-infer worker is missing: {}",
            worker_script.display()
        ));
    }
    let lock_started = Instant::now();
    let lock = MADMOM_WORKER.get_or_init(|| Mutex::new(None));
    let mut worker = lock
        .lock()
        .map_err(|_| "madmom-infer worker lock was poisoned".to_string())?;
    let worker_lock_wait_ms = lock_started.elapsed().as_millis();
    if worker
        .as_mut()
        .is_some_and(|worker| worker.child.try_wait().ok().flatten().is_some())
    {
        *worker = None;
    }
    if worker.is_none() {
        *worker = Some(start_madmom_worker(python, worker_script)?);
    }
    let worker_request = json!({
        "type":"analyze",
        "path":path,
        "input_stem":input_stem,
        "sample_rate":sample_rate,
        "channels":channels,
        "frame_count":frame_count
    });
    let startup_metadata = worker
        .as_ref()
        .expect("worker initialized")
        .startup_metadata
        .clone();
    let mut worker_result = match worker
        .as_mut()
        .expect("worker initialized")
        .analyze(&worker_request, progress.as_ref())
    {
        Ok(value) => value,
        Err(error) => {
            *worker = None;
            return Err(error);
        }
    };
    if let Some(metadata) = worker_result
        .get_mut("analysis_metadata")
        .and_then(Value::as_object_mut)
    {
        metadata.insert(
            "rust_worker_lock_wait_ms".into(),
            json!(worker_lock_wait_ms),
        );
        metadata.insert("worker_startup".into(), startup_metadata);
    }
    let beats = worker_result
        .get("beats")
        .and_then(Value::as_array)
        .ok_or("madmom-infer result has no beats array")?;
    let downbeats = worker_result
        .get("downbeats")
        .and_then(Value::as_array)
        .ok_or("madmom-infer result has no downbeats array")?;
    for event in beats.iter().chain(downbeats) {
        let time = event
            .get("time_seconds")
            .and_then(Value::as_f64)
            .ok_or("madmom-infer event has no numeric timestamp")?;
        let sample = timestamp_to_sample(time, sample_rate)?;
        if sample > frame_count {
            return Err(format!(
                "madmom-infer timestamp {time:.6}s exceeds source duration"
            ));
        }
    }
    let elapsed_ms = started.elapsed().as_millis();
    let stages = worker_result
        .get("analysis_metadata")
        .cloned()
        .unwrap_or(Value::Null);
    Ok((
        json!({
            "bpm": worker_result.get("bpm").cloned().unwrap_or(Value::Null),
            "beats": beats,
            "downbeats": downbeats,
            "input_stem": input_stem,
            "sample_rate": sample_rate,
            "channels": channels,
            "source_frame_count": frame_count,
            "detection_engine": "madmom-infer",
            "engine_version": worker_result.get("engine_version").cloned().unwrap_or(Value::Null),
            "model_version": worker_result.get("model_version").cloned().unwrap_or(Value::Null),
            "analysis_metadata": {
                "detector_output_time_unit": "seconds",
                "sample_position_policy": "round(timestamp_seconds * original_sample_rate)",
                "source_sample_rate": sample_rate,
                "source_frame_count": frame_count,
                "wav_validation_ms": validation_ms,
                "request_wall_ms": elapsed_ms,
                "worker": stages
            }
        }),
        elapsed_ms,
    ))
}

impl MadmomWorker {
    fn analyze(
        &mut self,
        request: &Value,
        progress: Option<&UnboundedSender<String>>,
    ) -> Result<Value, String> {
        let request_started = Instant::now();
        let request_json = serde_json::to_vec(request)
            .map_err(|error| format!("could not encode madmom-infer request: {error}"))?;
        let request_bytes = request_json.len() + 1;
        self.stdin
            .write_all(&request_json)
            .and_then(|_| self.stdin.write_all(b"\n"))
            .and_then(|_| self.stdin.flush())
            .map_err(|error| format!("could not send madmom-infer request: {error}"))?;
        let request_write_ms = request_started.elapsed().as_millis();
        let mut response_wait_ms = 0u128;
        let mut response_parse_ms = 0u128;
        let mut response_bytes = 0usize;

        loop {
            let mut line = String::new();
            let read_started = Instant::now();
            let read = self
                .stdout
                .read_line(&mut line)
                .map_err(|error| format!("could not read madmom-infer response: {error}"))?;
            response_wait_ms += read_started.elapsed().as_millis();
            if read == 0 {
                return Err("madmom-infer worker closed its output unexpectedly".into());
            }
            let parse_started = Instant::now();
            let mut response: Value = serde_json::from_str(&line)
                .map_err(|error| format!("madmom-infer worker returned invalid JSON: {error}"))?;
            response_parse_ms += parse_started.elapsed().as_millis();
            response_bytes += line.len();
            match response.get("type").and_then(Value::as_str) {
                Some("progress") => {
                    if let Some(stage) = response.get("stage").and_then(Value::as_str) {
                        if let Some(progress) = progress {
                            let _ = progress.send(stage.to_owned());
                        }
                        tracing::info!(
                            stage,
                            elapsed_ms = request_started.elapsed().as_millis(),
                            "madmom-infer worker stage"
                        );
                    }
                }
                Some("result") => {
                    let result = response
                        .get_mut("result")
                        .and_then(Value::as_object_mut)
                        .ok_or_else(|| "madmom-infer worker omitted result data".to_string())?;
                    if let Some(metadata) = result
                        .get_mut("analysis_metadata")
                        .and_then(Value::as_object_mut)
                    {
                        metadata
                            .insert("rust_ipc_request_write_ms".into(), json!(request_write_ms));
                        metadata.insert(
                            "rust_worker_response_wait_ms".into(),
                            json!(response_wait_ms),
                        );
                        metadata.insert(
                            "rust_ipc_response_parse_ms".into(),
                            json!(response_parse_ms),
                        );
                        metadata.insert("rust_ipc_request_bytes".into(), json!(request_bytes));
                        metadata.insert("rust_ipc_response_bytes".into(), json!(response_bytes));
                        let worker_stage_ms: u128 = [
                            "wav_decode_ms",
                            "mono_conversion_ms",
                            "resample_to_model_rate_ms",
                            "rnn_feature_and_model_ms",
                            "dbn_decode_ms",
                            "event_mapping_ms",
                            "result_json_encode_ms",
                        ]
                        .iter()
                        .filter_map(|key| metadata.get(*key).and_then(Value::as_u64))
                        .map(u128::from)
                        .sum();
                        metadata.insert(
                            "rust_worker_unaccounted_ms".into(),
                            json!(response_wait_ms.saturating_sub(worker_stage_ms)),
                        );
                    }
                    return Ok(Value::Object(std::mem::take(result)));
                }
                Some("error") => {
                    return Err(response
                        .get("error")
                        .and_then(Value::as_str)
                        .unwrap_or("madmom-infer failed without an error message")
                        .to_owned());
                }
                other => return Err(format!("unexpected madmom-infer response type: {other:?}")),
            }
        }
    }
}

fn start_madmom_worker(
    python: &std::path::Path,
    script: &std::path::Path,
) -> Result<MadmomWorker, String> {
    let mut child = Command::new(python)
        .arg(script)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|error| format!("could not start madmom-infer worker: {error}"))?;
    let stdin = child
        .stdin
        .take()
        .ok_or("madmom-infer worker stdin unavailable")?;
    let stdout = child
        .stdout
        .take()
        .ok_or("madmom-infer worker stdout unavailable")?;
    if let Some(stderr) = child.stderr.take() {
        thread::spawn(move || {
            for line in BufReader::new(stderr).lines().map_while(Result::ok) {
                tracing::warn!(target: "madmom_infer_worker", message = %line, "madmom-infer worker stderr");
            }
        });
    }
    let mut worker = MadmomWorker {
        child,
        stdin,
        stdout: BufReader::new(stdout),
        startup_metadata: Value::Null,
    };
    let mut line = String::new();
    worker
        .stdout
        .read_line(&mut line)
        .map_err(|error| format!("could not read madmom-infer worker readiness: {error}"))?;
    let ready: Value = serde_json::from_str(&line)
        .map_err(|error| format!("madmom-infer worker failed during startup: {line}: {error}"))?;
    if ready.get("type").and_then(Value::as_str) != Some("ready") {
        return Err(ready
            .get("error")
            .and_then(Value::as_str)
            .unwrap_or("madmom-infer worker did not report ready")
            .to_owned());
    }
    let version = ready
        .get("version")
        .and_then(Value::as_str)
        .unwrap_or("unknown");
    if version != "0.2.0" {
        return Err(format!(
            "madmom-infer worker version {version} is incompatible; expected 0.2.0"
        ));
    }
    worker.startup_metadata = ready.clone();
    tracing::info!(
        startup_ms = ready.get("startup_ms").and_then(|value| value.as_u64()).unwrap_or_default(),
        python_import_ms = ready.get("python_import_ms").and_then(|value| value.as_u64()).unwrap_or_default(),
        activation_processor_init_ms = ready.get("activation_processor_init_ms").and_then(|value| value.as_u64()).unwrap_or_default(),
        decoder_init_ms = ready.get("decoder_init_ms").and_then(|value| value.as_u64()).unwrap_or_default(),
        meter_candidates = %ready.get("meter_candidates_beats_per_bar").map(ToString::to_string).unwrap_or_default(),
        "madmom-infer persistent worker ready"
    );
    Ok(worker)
}

fn timestamp_to_sample(time_seconds: f64, sample_rate: u32) -> Result<u64, String> {
    if !time_seconds.is_finite() || time_seconds < 0.0 {
        return Err("detector returned an invalid timestamp".into());
    }
    let sample = (time_seconds * f64::from(sample_rate)).round();
    if sample > u64::MAX as f64 {
        return Err("detector timestamp exceeds sample-position range".into());
    }
    Ok(sample as u64)
}

fn validate_wav_metadata(
    path: &std::path::Path,
    expected_sample_rate: u32,
    expected_channels: u16,
    expected_frames: u64,
) -> Result<(), String> {
    let (actual_sample_rate, actual_channels, actual_frames) = read_wav_metadata(path)?;
    if actual_sample_rate != expected_sample_rate
        || actual_channels != expected_channels
        || actual_frames != expected_frames
    {
        return Err(format!(
            "drums WAV header ({actual_sample_rate}, {actual_channels} channels, {actual_frames} frames) differs from separation metadata ({expected_sample_rate}, {expected_channels} channels, {expected_frames} frames)"
        ));
    }
    Ok(())
}

/// Read actual WAV source metadata for analysis paths that run before HTDemucs.
pub(crate) fn read_wav_metadata(path: &std::path::Path) -> Result<(u32, u16, u64), String> {
    let wav = hound::WavReader::open(path)
        .map_err(|error| format!("source WAV header could not be read: {error}"))?;
    let spec = wav.spec();
    let actual_frames = u64::from(wav.duration());
    if !(8_000..=384_000).contains(&spec.sample_rate)
        || !(1..=2).contains(&spec.channels)
        || actual_frames == 0
    {
        return Err(format!(
            "source WAV has unsupported metadata: {} Hz, {} channels, {actual_frames} frames",
            spec.sample_rate, spec.channels,
        ));
    }
    Ok((spec.sample_rate, spec.channels, actual_frames))
}

#[cfg(test)]
mod tests {
    use super::{parse_input_stem, timestamp_to_sample, validate_wav_metadata};
    use uuid::Uuid;

    #[test]
    fn beat_analysis_source_defaults_to_drums_and_accepts_original_mix() {
        assert_eq!(parse_input_stem(None).unwrap(), "drums");
        assert_eq!(parse_input_stem(Some("drums".into())).unwrap(), "drums");
        assert_eq!(parse_input_stem(Some("mix".into())).unwrap(), "mix");
        assert!(parse_input_stem(Some("vocals".into())).is_err());
        assert!(parse_input_stem(Some("../outside".into())).is_err());
    }

    #[test]
    fn detector_times_map_to_integer_samples_at_source_rate() {
        assert_eq!(timestamp_to_sample(1.25, 48_000).unwrap(), 60_000);
        assert_eq!(timestamp_to_sample(0.000_01, 48_000).unwrap(), 0);
        assert_eq!(
            timestamp_to_sample(f64::NAN, 48_000),
            Err("detector returned an invalid timestamp".into())
        );
    }

    #[test]
    fn stereo_wav_header_rate_channels_and_frame_count_are_verified() {
        let path = std::env::temp_dir().join(format!("dubpad-beats-{}.wav", Uuid::new_v4()));
        let spec = hound::WavSpec {
            channels: 2,
            sample_rate: 48_000,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let mut writer = hound::WavWriter::create(&path, spec).unwrap();
        for _ in 0..16 {
            writer.write_sample(0_i16).unwrap();
            writer.write_sample(0_i16).unwrap();
        }
        writer.finalize().unwrap();
        assert!(validate_wav_metadata(&path, 48_000, 2, 16).is_ok());
        assert!(validate_wav_metadata(&path, 44_100, 2, 16).is_err());
        assert!(validate_wav_metadata(&path, 48_000, 1, 16).is_err());
        assert!(validate_wav_metadata(&path, 48_000, 2, 15).is_err());
        let _ = std::fs::remove_file(path);
    }

    /// Opt-in full-model benchmark; set MADMOM_BENCH_WAV to a fixed local fixture.
    #[test]
    #[ignore = "downloads madmom weights on first use and runs full inference on a local audio fixture"]
    fn benchmark_madmom_infer_fixture() {
        let path = std::path::PathBuf::from(std::env::var("MADMOM_BENCH_WAV").unwrap());
        let reader = hound::WavReader::open(&path).unwrap();
        let spec = reader.spec();
        let frames = u64::from(reader.duration());
        drop(reader);
        let (result, elapsed_ms) = super::analyze_wav(
            &path,
            spec.sample_rate,
            spec.channels,
            frames,
            "benchmark",
            &std::path::PathBuf::from(std::env::var("MADMOM_PYTHON").unwrap()),
            &std::path::PathBuf::from("worker/madmom_analysis_worker.py"),
            None,
        )
        .unwrap();
        if let Ok(output) = std::env::var("MADMOM_DIAGNOSTIC_JSON") {
            std::fs::write(output, serde_json::to_vec_pretty(&result).unwrap()).unwrap();
        }
        if let Ok(path) = std::env::var("BEAT_DIAGNOSTIC_JSON") {
            std::fs::write(path, serde_json::to_vec_pretty(&result).unwrap()).unwrap();
        }
        println!(
            "elapsed_ms={elapsed_ms} timing={} beat_count={} downbeat_count={}",
            result["analysis_metadata"]["worker"],
            result["beats"].as_array().map_or(0, Vec::len),
            result["downbeats"].as_array().map_or(0, Vec::len),
        );
    }
}
