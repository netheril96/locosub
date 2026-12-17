use std::path::PathBuf;
use std::time::Duration;

use thiserror::Error;

use crate::domain::{CueIndex, PromptId, SubtitleFormat};

/// Validation errors for strongly typed domain primitives.
#[derive(Debug, Error, Clone, PartialEq)]
pub enum DomainError {
    #[error("value must not be empty or whitespace-only")]
    EmptyString,

    #[error("prompt id must be >= 1, got {0}")]
    InvalidPromptId(usize),

    #[error("batch size must be >= 1")]
    InvalidBatchSize,

    #[error("max tokens must be >= 1")]
    InvalidMaxTokens,

    #[error("idle timeout must be >= 1 and fit within supported duration bounds")]
    InvalidIdleTimeout,

    #[error("temperature must be finite and within [0.0, 2.0], got {0}")]
    InvalidTemperature(f32),

    #[error("invalid SHA-256 hex digest: {0}")]
    InvalidSha256Hex(String),

    #[error("unsupported subtitle extension {}; expected .srt, .ssa, or .ass", ext.as_deref().unwrap_or("<none>"))]
    UnsupportedExtension { ext: Option<String> },

    #[error(
        "unsupported input extension {}; expected a subtitle (.srt, .ssa, .ass) or supported video file",
        ext.as_deref().unwrap_or("<none>")
    )]
    UnsupportedInputExtension { ext: Option<String> },

    #[error(
        "invalid base URL '{0}': expected an http:// or https:// URL with a host and no query or fragment"
    )]
    InvalidBaseUrl(String),

    #[error("extra_body is not valid JSON: {0}")]
    ExtraBodyInvalidJson(String),

    #[error("extra_body must be a JSON object")]
    ExtraBodyNotObject,

    #[error("extra_body must not contain reserved key '{0}'")]
    ExtraBodyReservedKey(String),

    #[error("API key must not be empty or whitespace-only")]
    EmptyApiKey,
}

/// Errors encountered when loading, decoding, parsing, or serializing subtitles.
#[derive(Debug, Error)]
pub enum SubtitleError {
    #[error(transparent)]
    Domain(#[from] DomainError),

    #[error("failed to read/write subtitle file '{}': {source}", path.display())]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    #[error("subtitle file '{}' exceeds maximum allowed size of {max_bytes} bytes", path.display())]
    FileTooLarge { path: PathBuf, max_bytes: u64 },

    #[error("unknown text encoding label '{0}'")]
    UnknownEncoding(String),

    #[error("failed to decode input strictly as '{label}' (specify --encoding <LABEL> if needed)")]
    InvalidEncoding { label: String },

    #[error("failed to parse {format} subtitle: {reason}")]
    Parse {
        format: SubtitleFormat,
        reason: String,
    },

    #[error("failed to serialize {format} subtitle: {reason}")]
    Serialize {
        format: SubtitleFormat,
        reason: String,
    },

    #[error("subtitle file is empty")]
    EmptyFile,

    #[error("unsupported control character in cue {cue_index}")]
    ControlCharacterInCue { cue_index: CueIndex },

    #[error("subtitle contains zero translatable cues")]
    NoTranslatableCues,

    #[error("missing translation for cue index {cue_index}")]
    MissingTranslation { cue_index: CueIndex },

    #[error("cue index {cue_index} is out of bounds for subtitle document")]
    InvalidCueIndex { cue_index: CueIndex },

    #[error("output parent directory does not exist: '{}'", .0.display())]
    MissingParentDirectory(PathBuf),
}

/// Errors encountered when atomically writing a file to disk.
#[derive(Debug, Error)]
pub enum AtomicWriteError {
    #[error("parent directory does not exist: '{}'", .0.display())]
    MissingParentDirectory(PathBuf),

    #[error("failed to write file '{}': {source}", path.display())]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
}

impl From<AtomicWriteError> for SubtitleError {
    fn from(err: AtomicWriteError) -> Self {
        match err {
            AtomicWriteError::MissingParentDirectory(path) => Self::MissingParentDirectory(path),
            AtomicWriteError::Io { path, source } => Self::Io { path, source },
        }
    }
}

impl From<AtomicWriteError> for CheckpointError {
    fn from(err: AtomicWriteError) -> Self {
        match err {
            AtomicWriteError::MissingParentDirectory(path) => Self::MissingParentDirectory(path),
            AtomicWriteError::Io { path, source } => Self::Io { path, source },
        }
    }
}

/// Errors encountered when reading, validating, or persisting JSONL checkpoints.
#[derive(Debug, Error)]
pub enum CheckpointError {
    #[error("checkpoint I/O error at '{}': {source}", path.display())]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    #[error("checkpoint file not found at '{}'", .0.display())]
    NotFound(PathBuf),

    #[error("unsupported checkpoint schema version {0}")]
    UnsupportedVersion(u32),

    #[error("corrupt checkpoint header: {0}")]
    CorruptHeader(String),

    #[error("corrupt checkpoint record at line {line}: {reason}")]
    CorruptLine { line: usize, reason: String },

    #[error(
        "checkpoint {field} mismatch: expected '{expected}', found '{actual}' (use --no-resume or matching flags)"
    )]
    FingerprintMismatch {
        field: String,
        expected: String,
        actual: String,
    },

    #[error("checkpoint parent directory does not exist: '{}'", .0.display())]
    MissingParentDirectory(PathBuf),

    #[error("checkpoint cue index {idx} out of bounds (document has {len} events)")]
    OutOfBoundsCueIndex { idx: CueIndex, len: usize },

    #[error("checkpoint cue index {0} refers to a non-translatable event")]
    NonTranslatableCueIndex(CueIndex),

    #[error("checkpoint source hash mismatch at cue index {idx}")]
    SourceHashMismatch { idx: CueIndex },

    #[error("checkpoint is incomplete: {missing_count} translatable cue(s) missing")]
    IncompleteCheckpoint { missing_count: usize },
}

/// Errors from LLM HTTP transport, SSE streaming, or response parsing/validation.
#[derive(Debug, Error)]
pub enum LlmError {
    #[error("LLM request cancelled")]
    Cancelled,

    #[error("LLM stream idle timeout after {0:?}")]
    IdleTimeout(Duration),

    #[error("LLM SSE response exceeded maximum size of {max_bytes} bytes")]
    ResponseSizeExceeded { max_bytes: usize },

    #[error("LLM SSE line exceeded maximum size of {max_bytes} bytes")]
    LineSizeExceeded { max_bytes: usize },

    #[error("LLM stream ended prematurely before completion")]
    IncompleteStream,

    #[error("LLM exhausted max tokens while still reasoning (empty translation output)")]
    TruncatedThinking,

    #[error("LLM output truncated at token limit (finish_reason=length)")]
    TruncatedOutput,

    #[error("LLM endpoint rejected credentials (HTTP {status}): {body}")]
    HttpUnauthorized { status: u16, body: String },

    #[error("LLM endpoint not found (HTTP {status}): {body}")]
    HttpNotFound { status: u16, body: String },

    #[error("LLM endpoint rejected request (HTTP {status}): {body}")]
    HttpRejected { status: u16, body: String },

    #[error("LLM endpoint rate limited request (HTTP {status}): {body}")]
    HttpRateLimited { status: u16, body: String },

    #[error("LLM endpoint server error (HTTP {status}): {body}")]
    HttpServer { status: u16, body: String },

    #[error("LLM network transport error: {0}")]
    Network(String),

    #[error("failed to parse LLM translation output: {0}")]
    ParseError(String),

    #[error("LLM output had empty answer or unclosed <think> block: {0}")]
    EmptyOrUnclosedThinking(String),

    #[error("failed to parse LLM line format: {0}")]
    LineFormatError(String),

    #[error("LLM output contained out-of-batch or duplicate prompt IDs: {0}")]
    IdShiftOrDuplicate(String),
}

/// Errors from CLI, TOML configuration loading, and path validation.
#[derive(Debug, Error)]
pub enum ConfigError {
    #[error(transparent)]
    Domain(#[from] DomainError),

    #[error("failed to read config/context file '{}': {source}", path.display())]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    #[error("file '{}' exceeds maximum allowed size of {max_bytes} bytes", path.display())]
    FileTooLarge { path: PathBuf, max_bytes: u64 },

    #[error("file '{}' is not valid UTF-8", .0.display())]
    InvalidUtf8(PathBuf),

    #[error("failed to parse config '{}': {reason}", path.display())]
    ParseToml { path: PathBuf, reason: String },

    #[error("missing target language (--target / config target)")]
    MissingTarget,

    #[error("--preset custom requires --base-url")]
    MissingBaseUrl,

    #[error("--bilingual-output is only valid when --output-mode is 'both'")]
    InvalidBilingualOutputFlag,

    #[error("export requires either --checkpoint or --target")]
    MissingExportSelector,

    #[error("output parent directory does not exist: '{}'", .0.display())]
    OutputParentMissing(PathBuf),

    #[error("path collision ({kind}): '{}'", path.display())]
    PathCollision { kind: String, path: PathBuf },
}

/// Errors encountered when probing or extracting subtitles from video containers.
#[derive(Debug, Error)]
pub enum MediaError {
    #[error("media extraction cancelled")]
    Cancelled,

    #[error(
        "required media tool '{tool}' is not available (install ffmpeg/ffprobe and ensure it is on PATH): {reason}"
    )]
    ToolUnavailable { tool: String, reason: String },

    #[error("media I/O error at '{}': {source}", path.display())]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    #[error("input media path is not a regular file: '{}'", .0.display())]
    NotRegularFile(PathBuf),

    #[error("{tool} output exceeded maximum allowed size of {max_bytes} bytes")]
    OutputTooLarge { tool: String, max_bytes: u64 },

    #[error("invalid ffprobe output for '{}': {reason}", path.display())]
    InvalidProbeOutput { path: PathBuf, reason: String },

    #[error("video file '{}' contains no subtitle streams", .0.display())]
    NoSubtitleStream(PathBuf),

    #[error(
        "first subtitle stream in '{}' uses unsupported codec '{}' (supported: subrip/srt, ass, ssa, mov_text)",
        path.display(),
        codec
    )]
    UnsupportedSubtitleCodec { path: PathBuf, codec: String },

    #[error(
        "{tool} failed for '{}' ({}): {detail}",
        path.display(),
        format_exit_status(*status)
    )]
    FfmpegFailed {
        tool: String,
        path: PathBuf,
        status: Option<i32>,
        detail: String,
    },
}

fn format_exit_status(status: Option<i32>) -> String {
    status.map_or_else(
        || "terminated by signal".to_owned(),
        |code| format!("exit code {code}"),
    )
}

/// Errors from the translation pipeline orchestration.
#[derive(Debug, Error)]
pub enum PipelineError {
    #[error(transparent)]
    Subtitle(#[from] SubtitleError),

    #[error(transparent)]
    Media(#[from] MediaError),

    #[error(transparent)]
    Checkpoint(#[from] CheckpointError),

    #[error(transparent)]
    Llm(#[from] LlmError),

    #[error(transparent)]
    Config(#[from] ConfigError),

    #[error("translation interrupted by signal")]
    Interrupted,

    #[error("no models loaded on endpoint; load a model or specify --model")]
    NoModelsLoaded,

    #[error("multiple models available ({}); specify --model", .0.join(", "))]
    AmbiguousModels(Vec<String>),

    #[error("failed to translate cue {prompt_id}: {reason}")]
    UnrecoverableCue { prompt_id: PromptId, reason: String },
}

/// Top-level error type for the `locosub` library and binary.
#[derive(Debug, Error)]
pub enum LocoSubError {
    #[error(transparent)]
    Domain(#[from] DomainError),

    #[error(transparent)]
    Subtitle(#[from] SubtitleError),

    #[error(transparent)]
    Media(#[from] MediaError),

    #[error(transparent)]
    Checkpoint(#[from] CheckpointError),

    #[error(transparent)]
    Llm(#[from] LlmError),

    #[error(transparent)]
    Config(#[from] ConfigError),

    #[error(transparent)]
    Pipeline(#[from] PipelineError),
}

impl LocoSubError {
    /// Returns the process exit code corresponding to this error.
    #[must_use]
    pub const fn exit_code(&self) -> i32 {
        match self {
            Self::Pipeline(
                PipelineError::Interrupted
                | PipelineError::Llm(LlmError::Cancelled)
                | PipelineError::Media(MediaError::Cancelled),
            )
            | Self::Llm(LlmError::Cancelled)
            | Self::Media(MediaError::Cancelled) => 130,
            _ => 1,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exit_code_maps_interrupted_and_cancelled_to_130() {
        assert_eq!(
            LocoSubError::Pipeline(PipelineError::Interrupted).exit_code(),
            130
        );
        assert_eq!(LocoSubError::Llm(LlmError::Cancelled).exit_code(), 130);
        assert_eq!(
            LocoSubError::Pipeline(PipelineError::Llm(LlmError::Cancelled)).exit_code(),
            130
        );
        assert_eq!(LocoSubError::Media(MediaError::Cancelled).exit_code(), 130);
        assert_eq!(
            LocoSubError::Pipeline(PipelineError::Media(MediaError::Cancelled)).exit_code(),
            130
        );
        assert_eq!(
            LocoSubError::Media(MediaError::NoSubtitleStream(PathBuf::from("movie.mkv")))
                .exit_code(),
            1
        );
        assert_eq!(
            LocoSubError::Domain(DomainError::EmptyString).exit_code(),
            1
        );
        assert_eq!(
            LocoSubError::Checkpoint(CheckpointError::NotFound(PathBuf::from("missing.jsonl")))
                .exit_code(),
            1
        );
    }
}
