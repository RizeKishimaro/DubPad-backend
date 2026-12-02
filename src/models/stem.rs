use chrono::{DateTime, Utc};
use serde::Serialize;
use sqlx::FromRow;
use utoipa::ToSchema;
use uuid::Uuid;

#[derive(Clone, Debug, Serialize, ToSchema)]
pub struct StemMetadata {
    /// One of drums, bass, other, or vocals.
    pub name: String,
    pub sample_rate: u32,
    pub channels: u16,
    /// Inclusive source origin of this full-track stem, in frames.
    pub source_sample_start: u64,
    /// Exclusive source end of this full-track stem, in frames.
    pub source_sample_end: u64,
    pub frame_count: u64,
    pub duration_seconds: f64,
    pub audio_format: String,
    pub file_size_bytes: Option<u64>,
}

#[derive(Clone, Debug, Serialize, ToSchema)]
pub struct StemListResponse {
    pub job_id: Uuid,
    /// Only successful jobs can return stems.
    pub job_status: String,
    pub stems: Vec<StemMetadata>,
}

#[derive(Clone, Debug, Serialize, FromRow)]
pub struct ProjectStem {
    pub project_id: Uuid,
    pub job_id: Uuid,
    pub stem_name: String,
    pub storage_key: String,
    pub sample_rate: i32,
    pub channels: i16,
    pub frame_count: i64,
    pub file_size_bytes: i64,
    pub created_at: DateTime<Utc>,
}


#[cfg(test)]
mod tests {
    use super::StemMetadata;

    #[test]
    fn stem_metadata_serializes_half_open_source_frame_range() {
        let metadata = StemMetadata {
            name: "drums".into(),
            sample_rate: 48_000,
            channels: 2,
            source_sample_start: 0,
            source_sample_end: 96_000,
            frame_count: 96_000,
            duration_seconds: 2.0,
            audio_format: "wav".into(),
            file_size_bytes: Some(384_044),
        };
        let value = serde_json::to_value(metadata).expect("serialize stem metadata");
        assert_eq!(value["source_sample_start"], 0);
        assert_eq!(value["source_sample_end"], 96_000);
        assert_eq!(value["frame_count"], 96_000);
    }
}
