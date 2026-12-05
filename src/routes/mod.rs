pub mod audio;
pub mod health;
pub mod jobs;
pub mod projects;
pub mod segments;
pub mod stems;

use axum::{
    Router,
    extract::DefaultBodyLimit,
    routing::{get, post},
};
use tower_http::trace::TraceLayer;
use utoipa::OpenApi;

use crate::{services::job_manager::JobEvent, state::AppState};

#[derive(OpenApi)]
#[openapi(
    info(
        title = "DubPad API",
        version = "1.0.0",
        description = "API for DubPad projects, local audio uploads, and HTDemucs stem separation."
    ),
    paths(
        health::health,
        health::hardware,
        projects::create_project,
        projects::list_projects,
        projects::get_project,
        projects::save_project_state,
        projects::get_project_analysis,
        segments::list_project_segments,
        segments::get_project_segment,
        audio::upload_audio,
        audio::list_audio,
        audio::get_original_audio,
        jobs::create_job,
        jobs::get_job,
        jobs::cancel_job,
        jobs::job_events,
        stems::list_stems,
        stems::get_stem,
        stems::get_partial_stem,
        stems::get_project_stem
    )
)]
pub struct ApiDoc;

pub fn router(state: AppState, max_upload_bytes: usize) -> Router {
    let upload_limit = max_upload_bytes.saturating_add(128 * 1024);
    Router::new()
        .route("/health", get(health::health))
        .route("/system/hardware", get(health::hardware))
        .route(
            "/projects",
            get(projects::list_projects).post(projects::create_project),
        )
        .route(
            "/projects/{project_id}",
            get(projects::get_project).put(projects::save_project_state),
        )
        .route(
            "/projects/{project_id}/analysis",
            get(projects::get_project_analysis),
        )
        .route(
            "/projects/{project_id}/stems/{stem_name}",
            get(stems::get_project_stem),
        )
        .route(
            "/projects/{project_id}/audio",
            post(audio::upload_audio)
                .get(audio::list_audio)
                .layer(DefaultBodyLimit::max(upload_limit)),
        )
        .route(
            "/projects/{project_id}/audio/{asset_id}",
            get(audio::get_original_audio),
        )
        .route(
            "/projects/{project_id}/segments",
            get(segments::list_project_segments),
        )
        .route(
            "/projects/{project_id}/segments/{segment_id}/{stem_name}",
            get(segments::get_project_segment),
        )
        .route("/projects/{project_id}/jobs", post(jobs::create_job))
        .route("/jobs/{job_id}", get(jobs::get_job))
        .route("/jobs/{job_id}/cancel", post(jobs::cancel_job))
        .route("/jobs/{job_id}/events", get(jobs::job_events))
        .route("/jobs/{job_id}/stems", get(stems::list_stems))
        .route("/jobs/{job_id}/stems/{stem_name}", get(stems::get_stem))
        .route(
            "/jobs/{job_id}/stems/{stem_name}/partial",
            get(stems::get_partial_stem),
        )
        .with_state(state)
        .layer(TraceLayer::new_for_http())
}

pub fn event_channel() -> tokio::sync::broadcast::Sender<JobEvent> {
    let (sender, _) = tokio::sync::broadcast::channel(256);
    sender
}

#[cfg(test)]
mod tests {
    use super::ApiDoc;
    use utoipa::OpenApi;

    #[test]
    fn openapi_has_dubpad_branding_and_stem_routes_without_job_analysis_routes() {
        let document = ApiDoc::openapi();
        assert_eq!(document.info.title, "DubPad API");
        assert!(
            !document
                .paths
                .paths
                .contains_key("/api/v1/jobs/{job_id}/beat-analysis")
        );
        assert!(
            !document
                .paths
                .paths
                .contains_key("/api/v1/jobs/{job_id}/analysis")
        );
        assert!(
            !document
                .paths
                .paths
                .contains_key("/api/v1/jobs/{job_id}/beat-analyses")
        );
        assert!(
            document
                .paths
                .paths
                .contains_key("/api/v1/projects/{project_id}/analysis")
        );
        assert!(
            document
                .paths
                .paths
                .contains_key("/api/v1/projects/{project_id}/stems/{stem_name}")
        );
        assert!(
            document
                .paths
                .paths
                .contains_key("/api/v1/jobs/{job_id}/stems/{stem_name}/partial")
        );
        assert!(
            !document
                .paths
                .paths
                .contains_key("/api/v1/jobs/{job_id}/chunks")
        );
    }
}
