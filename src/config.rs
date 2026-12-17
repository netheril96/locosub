use std::ffi::OsStr;
use std::fs::File;
use std::io::{ErrorKind, Read};
use std::path::{Path, PathBuf};
use std::time::Duration;

use serde::{Deserialize, Deserializer, Serialize};

use crate::domain::{
    BatchSize, BilingualConfig, BilingualLineBreaks, BilingualOrder, DEFAULT_BATCH_SIZE,
    DEFAULT_GAP_MS, DEFAULT_IDLE_TIMEOUT_SECS, DEFAULT_LOOKAHEAD, DEFAULT_PREV_CONTEXT, DurationMs,
    ExtraBody, IdleTimeout, InputKind, MAX_CONFIG_FILE_BYTES, MAX_CONTEXT_FILE_BYTES, MaxTokens,
    ModelId, OutputMode, Preset, RetryGuidance, SkipStyles, SourceLang, SubtitleFormat, TargetLang,
    Temperature, ThinkingMode,
};
use crate::error::ConfigError;
use crate::llm::OpenAiClientConfig;
use crate::pipeline::chunker::ChunkConfig;
use crate::pipeline::runner::DEFAULT_TRANSPORT_RETRY_BACKOFF;
use crate::pipeline::{ExportRequest, OutputTargets, TranslateRequest};

/// Environment variable name checked for API key fallback (below CLI, above `config.toml`).
pub const API_KEY_ENV_VAR: &str = "LOCOSUB_API_KEY";

/// Named endpoint preset selectable in `config.toml` or CLI.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PresetChoice {
    #[serde(rename = "lmstudio")]
    LmStudio,
    Ollama,
    #[default]
    Strata,
    Custom,
}

/// Output mode selector in `config.toml` or CLI.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum OutputModeChoice {
    #[default]
    Replace,
    Bilingual,
    Both,
}

/// Deserialized non-empty API key value stored in [`FileConfig`], redacting `Debug`
/// and forbidding `Display` and `Serialize`.
pub type ApiKeyConfigValue = crate::domain::ApiKey;

/// Optional configuration overrides loaded from `config.toml`.
#[derive(Debug, Clone, PartialEq, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FileConfig {
    pub preset: Option<PresetChoice>,
    pub base_url: Option<String>,
    pub api_key: Option<ApiKeyConfigValue>,
    pub model: Option<ModelId>,
    pub target: Option<TargetLang>,
    pub source: Option<SourceLang>,
    pub encoding: Option<String>,
    pub thinking: Option<ThinkingMode>,
    pub temperature: Option<Temperature>,
    pub max_tokens: Option<MaxTokens>,
    pub idle_timeout: Option<u64>,
    pub extra_body: Option<ExtraBody>,
    pub batch_size: Option<BatchSize>,
    pub prev_context: Option<usize>,
    pub lookahead: Option<usize>,
    pub gap_ms: Option<u64>,
    pub output_mode: Option<OutputModeChoice>,
    pub bilingual_order: Option<BilingualOrder>,
    pub bilingual_line_breaks: Option<BilingualLineBreaks>,
    #[serde(default, deserialize_with = "deserialize_skip_styles")]
    pub skip_styles: Option<SkipStyles>,
    pub keep_checkpoint: Option<bool>,
    pub guidance: Option<bool>,
}

fn deserialize_skip_styles<'de, D>(deserializer: D) -> Result<Option<SkipStyles>, D::Error>
where
    D: Deserializer<'de>,
{
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum SkipStylesToml {
        List(Vec<String>),
        Csv(String),
    }

    Option::<SkipStylesToml>::deserialize(deserializer).map(|opt| {
        opt.map(|val| match val {
            SkipStylesToml::List(items) => SkipStyles::from_names(items),
            SkipStylesToml::Csv(csv) => SkipStyles::from_csv(&csv),
        })
    })
}

/// Returns the default per-user configuration file path (`<config_dir>/locosub/config.toml`).
#[must_use]
pub fn default_config_path() -> Option<PathBuf> {
    dirs::config_dir().map(|dir| dir.join("locosub").join("config.toml"))
}

/// Loads and validates a TOML configuration file.
///
/// - When `explicit_path` is `Some(path)`, missing files fail fast alongside unreadable,
///   oversized (`> MAX_CONFIG_FILE_BYTES`), non-UTF-8, malformed TOML, or unknown-key configs.
/// - When `explicit_path` is `None`, a missing `default_path` returns [`FileConfig::default()`],
///   while any other error (permission/I/O, oversized, invalid UTF-8, malformed TOML, unknown keys)
///   fails fast.
///
/// # Errors
/// Returns [`ConfigError`] on I/O, size limit, UTF-8, or TOML parsing failures.
pub fn load_file_config(
    explicit_path: Option<&Path>,
    default_path: Option<&Path>,
) -> Result<FileConfig, ConfigError> {
    let (path, missing_ok) = match explicit_path {
        Some(path) => (path, false),
        None => match default_path {
            Some(path) => (path, true),
            None => return Ok(FileConfig::default()),
        },
    };

    let file = match File::open(path) {
        Ok(file) => file,
        Err(source) if missing_ok && source.kind() == ErrorKind::NotFound => {
            return Ok(FileConfig::default());
        }
        Err(source) => {
            return Err(ConfigError::Io {
                path: path.to_path_buf(),
                source,
            });
        }
    };

    let raw = read_bounded_utf8_opened(file, path, MAX_CONFIG_FILE_BYTES)?;
    toml::from_str::<FileConfig>(&raw).map_err(|err| ConfigError::ParseToml {
        path: path.to_path_buf(),
        reason: err.to_string(),
    })
}

/// Loads a `--context-file` with bounded reading (`<= MAX_CONTEXT_FILE_BYTES`) and strict UTF-8.
///
/// # Errors
/// Returns [`ConfigError`] if the file cannot be opened/read, exceeds 1 MiB, or is invalid UTF-8.
pub fn load_context_file(path: &Path) -> Result<String, ConfigError> {
    let file = File::open(path).map_err(|source| ConfigError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    read_bounded_utf8_opened(file, path, MAX_CONTEXT_FILE_BYTES)
}

fn read_bounded_utf8_opened(
    mut file: File,
    path: &Path,
    max_bytes: u64,
) -> Result<String, ConfigError> {
    let meta = file.metadata().map_err(|source| ConfigError::Io {
        path: path.to_path_buf(),
        source,
    })?;

    if meta.len() > max_bytes {
        return Err(ConfigError::FileTooLarge {
            path: path.to_path_buf(),
            max_bytes,
        });
    }

    let mut buf = Vec::new();
    let limit = max_bytes.saturating_add(1);
    file.by_ref()
        .take(limit)
        .read_to_end(&mut buf)
        .map_err(|source| ConfigError::Io {
            path: path.to_path_buf(),
            source,
        })?;

    if u64::try_from(buf.len()).unwrap_or(u64::MAX) > max_bytes {
        return Err(ConfigError::FileTooLarge {
            path: path.to_path_buf(),
            max_bytes,
        });
    }

    String::from_utf8(buf).map_err(|_| ConfigError::InvalidUtf8(path.to_path_buf()))
}

/// CLI overrides for `locosub translate`.
#[derive(Debug, Clone, Default)]
pub struct TranslateOverrides {
    pub input_path: PathBuf,
    pub target: Option<String>,
    pub source: Option<String>,
    pub encoding: Option<String>,
    pub preset: Option<PresetChoice>,
    pub base_url: Option<String>,
    pub api_key: Option<String>,
    pub model: Option<String>,
    pub thinking: Option<ThinkingMode>,
    pub temperature: Option<f32>,
    pub max_tokens: Option<u32>,
    pub idle_timeout: Option<u64>,
    pub extra_body: Option<String>,
    pub context: Option<String>,
    pub context_file: Option<PathBuf>,
    pub batch_size: Option<usize>,
    pub prev_context: Option<usize>,
    pub lookahead: Option<usize>,
    pub gap_ms: Option<u64>,
    pub output_mode: Option<OutputModeChoice>,
    pub output: Option<PathBuf>,
    pub bilingual_output: Option<PathBuf>,
    pub bilingual_order: Option<BilingualOrder>,
    pub bilingual_line_breaks: Option<BilingualLineBreaks>,
    pub skip_styles: Option<Vec<String>>,
    pub checkpoint: Option<PathBuf>,
    pub no_resume: bool,
    pub keep_checkpoint: Option<bool>,
    pub retry_guidance: Option<RetryGuidance>,
}

/// CLI overrides for `locosub export`.
#[derive(Debug, Clone, Default)]
pub struct ExportOverrides {
    pub input_path: PathBuf,
    pub checkpoint: Option<PathBuf>,
    pub target: Option<String>,
    pub output_mode: Option<OutputModeChoice>,
    pub output: Option<PathBuf>,
    pub bilingual_output: Option<PathBuf>,
    pub bilingual_order: Option<BilingualOrder>,
    pub bilingual_line_breaks: Option<BilingualLineBreaks>,
}

/// CLI overrides for `locosub models`.
#[derive(Debug, Clone, Default)]
pub struct ModelsOverrides {
    pub preset: Option<PresetChoice>,
    pub base_url: Option<String>,
    pub api_key: Option<String>,
    pub idle_timeout: Option<u64>,
}

/// Stage-1 validated output mode and optional explicit override paths.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OutputPlan {
    pub output_mode: OutputMode,
    pub output_override: Option<PathBuf>,
    pub bilingual_output_override: Option<PathBuf>,
}

/// Stage-1 validated client configuration and translation parameters for `locosub translate`.
///
/// Call [`finalize_translate_request`] once the effective subtitle path and format are known.
#[derive(Debug, Clone, PartialEq)]
pub struct ResolvedTranslate {
    pub client_config: OpenAiClientConfig,
    pub input_path: PathBuf,
    pub input_kind: InputKind,
    pub explicit_encoding: Option<String>,
    pub checkpoint_path: PathBuf,
    pub no_resume: bool,
    pub keep_checkpoint: bool,
    pub retry_guidance: RetryGuidance,
    pub output_plan: OutputPlan,
    pub model: Option<ModelId>,
    pub target: TargetLang,
    pub source: Option<SourceLang>,
    pub user_context: Option<String>,
    pub skip_styles: SkipStyles,
    pub chunk_config: ChunkConfig,
    pub prev_context_count: usize,
    pub lookahead_count: usize,
    pub thinking_mode: ThinkingMode,
    pub temperature: Temperature,
    pub max_tokens: Option<MaxTokens>,
    pub extra_body: Option<ExtraBody>,
    pub transport_retry_backoff: Duration,
}

/// Pre-header validated configuration for `locosub export`.
///
/// Output paths depend on the subtitle format and the target language stored inside the
/// checkpoint header; call [`finalize_export_request`] once both are known.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedExport {
    pub input_path: PathBuf,
    pub input_kind: InputKind,
    pub checkpoint_path: PathBuf,
    pub output_plan: OutputPlan,
}

/// Fully validated client configuration for `locosub models`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedModels {
    pub client_config: OpenAiClientConfig,
}

/// Resolves `locosub translate` parameters with precedence:
/// CLI > env (`LOCOSUB_API_KEY`) > `FileConfig` > `domain.rs` defaults.
///
/// # Errors
/// Returns [`ConfigError`] on invalid values, missing required `--target` / `--base-url`,
/// missing parent directories, or path collisions.
pub fn resolve_translate(
    overrides: TranslateOverrides,
    file_config: &FileConfig,
    env_get: impl Fn(&str) -> Option<String>,
) -> Result<ResolvedTranslate, ConfigError> {
    let input_kind = InputKind::from_path_extension(&overrides.input_path)?;

    let client_config = resolve_client_config(
        overrides.preset,
        overrides.base_url.as_deref(),
        overrides.api_key.as_deref(),
        overrides.idle_timeout,
        file_config,
        &env_get,
    )?;

    let llm_params = resolve_llm_params(&overrides, file_config)?;
    let (chunk_config, prev_context_count, lookahead_count) =
        resolve_chunk_and_context(&overrides, file_config)?;

    let target = match overrides.target {
        Some(raw) => TargetLang::new(raw)?,
        None => file_config
            .target
            .clone()
            .ok_or(ConfigError::MissingTarget)?,
    };

    let source = match overrides.source {
        Some(raw) => Some(SourceLang::new(raw)?),
        None => file_config.source.clone(),
    };

    let explicit_encoding = overrides.encoding.or_else(|| file_config.encoding.clone());

    let model = match overrides.model {
        Some(raw) => Some(ModelId::new(raw)?),
        None => file_config.model.clone(),
    };

    let user_context = resolve_user_context(overrides.context, overrides.context_file)?;

    let skip_styles = match overrides.skip_styles {
        Some(names) => SkipStyles::from_names(names),
        None => file_config.skip_styles.clone().unwrap_or_default(),
    };

    let output_mode = resolve_output_mode(
        overrides.output_mode,
        overrides.bilingual_order,
        overrides.bilingual_line_breaks,
        file_config,
    );
    let output_plan = OutputPlan {
        output_mode,
        output_override: overrides.output,
        bilingual_output_override: overrides.bilingual_output,
    };

    let checkpoint_path = overrides
        .checkpoint
        .unwrap_or_else(|| default_checkpoint_path(&overrides.input_path, &target));

    validate_stage1_paths(&overrides.input_path, &output_plan, &checkpoint_path)?;

    let keep_checkpoint = overrides
        .keep_checkpoint
        .or(file_config.keep_checkpoint)
        .unwrap_or(false);

    let retry_guidance = resolve_retry_guidance(overrides.retry_guidance, file_config);

    Ok(ResolvedTranslate {
        client_config,
        input_path: overrides.input_path,
        input_kind,
        explicit_encoding,
        checkpoint_path,
        no_resume: overrides.no_resume,
        keep_checkpoint,
        retry_guidance,
        output_plan,
        model,
        target,
        source,
        user_context,
        skip_styles,
        chunk_config,
        prev_context_count,
        lookahead_count,
        thinking_mode: llm_params.thinking_mode,
        temperature: llm_params.temperature,
        max_tokens: llm_params.max_tokens,
        extra_body: llm_params.extra_body,
        transport_retry_backoff: DEFAULT_TRANSPORT_RETRY_BACKOFF,
    })
}

fn resolve_chunk_and_context(
    overrides: &TranslateOverrides,
    file_config: &FileConfig,
) -> Result<(ChunkConfig, usize, usize), ConfigError> {
    let batch_size = match overrides.batch_size {
        Some(val) => BatchSize::new(val)?,
        None => file_config
            .batch_size
            .unwrap_or(BatchSize::new(DEFAULT_BATCH_SIZE)?),
    };
    let prev_context_count = overrides
        .prev_context
        .or(file_config.prev_context)
        .unwrap_or(DEFAULT_PREV_CONTEXT);
    let lookahead_count = overrides
        .lookahead
        .or(file_config.lookahead)
        .unwrap_or(DEFAULT_LOOKAHEAD);
    let gap_ms = DurationMs::new(
        overrides
            .gap_ms
            .or(file_config.gap_ms)
            .unwrap_or(DEFAULT_GAP_MS),
    );
    Ok((
        ChunkConfig { batch_size, gap_ms },
        prev_context_count,
        lookahead_count,
    ))
}

fn resolve_retry_guidance(
    cli_override: Option<RetryGuidance>,
    file_config: &FileConfig,
) -> RetryGuidance {
    cli_override
        .or_else(|| {
            file_config.guidance.map(|enabled| {
                if enabled {
                    RetryGuidance::Enabled
                } else {
                    RetryGuidance::Disabled
                }
            })
        })
        .unwrap_or_default()
}

/// Completes a [`ResolvedTranslate`] into a [`TranslateRequest`] once the effective subtitle
/// path and [`SubtitleFormat`] are known, deriving default outputs and validating collisions.
///
/// # Errors
/// Returns [`ConfigError`] if `--bilingual-output` is invalid for the output mode, an output
/// parent directory is missing, or any path collision is detected.
pub fn finalize_translate_request(
    resolved: &ResolvedTranslate,
    effective_subtitle_path: &Path,
    subtitle_format: SubtitleFormat,
) -> Result<TranslateRequest, ConfigError> {
    let output_targets = finalize_output_targets(
        &resolved.input_path,
        effective_subtitle_path,
        subtitle_format,
        &resolved.target,
        &resolved.output_plan,
        &resolved.checkpoint_path,
    )?;

    Ok(TranslateRequest {
        input_path: effective_subtitle_path.to_path_buf(),
        explicit_encoding: resolved.explicit_encoding.clone(),
        checkpoint_path: resolved.checkpoint_path.clone(),
        no_resume: resolved.no_resume,
        keep_checkpoint: resolved.keep_checkpoint,
        retry_guidance: resolved.retry_guidance,
        output_targets,
        model: resolved.model.clone(),
        target: resolved.target.clone(),
        source: resolved.source.clone(),
        user_context: resolved.user_context.clone(),
        skip_styles: resolved.skip_styles.clone(),
        chunk_config: resolved.chunk_config,
        prev_context_count: resolved.prev_context_count,
        lookahead_count: resolved.lookahead_count,
        thinking_mode: resolved.thinking_mode,
        temperature: resolved.temperature,
        max_tokens: resolved.max_tokens,
        extra_body: resolved.extra_body.clone(),
        transport_retry_backoff: resolved.transport_retry_backoff,
    })
}

struct ResolvedLlmParams {
    thinking_mode: ThinkingMode,
    temperature: Temperature,
    max_tokens: Option<MaxTokens>,
    extra_body: Option<ExtraBody>,
}

fn resolve_llm_params(
    overrides: &TranslateOverrides,
    file_config: &FileConfig,
) -> Result<ResolvedLlmParams, ConfigError> {
    let thinking_mode = overrides
        .thinking
        .or(file_config.thinking)
        .unwrap_or_default();
    let temperature = match overrides.temperature {
        Some(val) => Temperature::new(val)?,
        None => file_config.temperature.unwrap_or_default(),
    };
    let max_tokens = match overrides.max_tokens {
        Some(val) => Some(MaxTokens::new(val)?),
        None => file_config.max_tokens,
    };
    let extra_body = match overrides.extra_body.as_deref() {
        Some(raw) => Some(ExtraBody::from_json_str(raw)?),
        None => file_config.extra_body.clone(),
    };

    Ok(ResolvedLlmParams {
        thinking_mode,
        temperature,
        max_tokens,
        extra_body,
    })
}

fn resolve_user_context(
    context: Option<String>,
    context_file: Option<PathBuf>,
) -> Result<Option<String>, ConfigError> {
    match (context, context_file) {
        (Some(_), Some(path)) => Err(ConfigError::Io {
            path,
            source: std::io::Error::new(
                ErrorKind::InvalidInput,
                "--context and --context-file cannot be used together",
            ),
        }),
        (Some(text), None) => Ok(Some(text)),
        (None, Some(path)) => Ok(Some(load_context_file(&path)?)),
        (None, None) => Ok(None),
    }
}

/// Resolves pre-header `locosub export` parameters.
///
/// # Errors
/// Returns [`ConfigError`] if the input extension is invalid, neither `--checkpoint` nor
/// `--target` is provided (or both are), `--bilingual-output` is invalid for the mode,
/// or the checkpoint path collides with the input path or lacks an existing parent directory.
pub fn resolve_export(
    overrides: ExportOverrides,
    file_config: &FileConfig,
) -> Result<ResolvedExport, ConfigError> {
    let input_kind = InputKind::from_path_extension(&overrides.input_path)?;

    let output_mode = resolve_output_mode(
        overrides.output_mode,
        overrides.bilingual_order,
        overrides.bilingual_line_breaks,
        file_config,
    );
    let output_plan = OutputPlan {
        output_mode,
        output_override: overrides.output,
        bilingual_output_override: overrides.bilingual_output,
    };

    let checkpoint_path = match (overrides.checkpoint, overrides.target) {
        (Some(path), None) => path,
        (None, Some(raw_target)) => {
            let target = TargetLang::new(raw_target)?;
            default_checkpoint_path(&overrides.input_path, &target)
        }
        (Some(path), Some(_)) => {
            return Err(ConfigError::Io {
                path,
                source: std::io::Error::new(
                    ErrorKind::InvalidInput,
                    "--checkpoint and --target cannot be used together",
                ),
            });
        }
        (None, None) => return Err(ConfigError::MissingExportSelector),
    };

    validate_stage1_paths(&overrides.input_path, &output_plan, &checkpoint_path)?;

    Ok(ResolvedExport {
        input_path: overrides.input_path,
        input_kind,
        checkpoint_path,
        output_plan,
    })
}

/// Completes a [`ResolvedExport`] into an [`ExportRequest`] once `effective_subtitle_path`,
/// `subtitle_format`, and `header_target` are known, deriving output paths and checking
/// parent directories and path collisions.
///
/// # Errors
/// Returns [`ConfigError`] if `--bilingual-output` is invalid for the output mode, an output
/// parent directory is missing, or any path collision (`output == input`, `replace == bilingual`,
/// `checkpoint == input`, `checkpoint == output`) is detected.
pub fn finalize_export_request(
    resolved: &ResolvedExport,
    effective_subtitle_path: &Path,
    subtitle_format: SubtitleFormat,
    header_target: &TargetLang,
) -> Result<ExportRequest, ConfigError> {
    let output_targets = finalize_output_targets(
        &resolved.input_path,
        effective_subtitle_path,
        subtitle_format,
        header_target,
        &resolved.output_plan,
        &resolved.checkpoint_path,
    )?;

    Ok(ExportRequest {
        input_path: effective_subtitle_path.to_path_buf(),
        checkpoint_path: resolved.checkpoint_path.clone(),
        output_targets,
    })
}

/// Resolves `locosub models` endpoint configuration with precedence:
/// CLI > env (`LOCOSUB_API_KEY`) > `FileConfig` > `domain.rs` defaults.
///
/// # Errors
/// Returns [`ConfigError`] on invalid base URL, missing `--base-url` with `--preset custom`,
/// empty `--api-key`, or `idle_timeout == 0`.
pub fn resolve_models(
    overrides: &ModelsOverrides,
    file_config: &FileConfig,
    env_get: impl Fn(&str) -> Option<String>,
) -> Result<ResolvedModels, ConfigError> {
    let client_config = resolve_client_config(
        overrides.preset,
        overrides.base_url.as_deref(),
        overrides.api_key.as_deref(),
        overrides.idle_timeout,
        file_config,
        &env_get,
    )?;

    Ok(ResolvedModels { client_config })
}

fn resolve_client_config(
    cli_preset: Option<PresetChoice>,
    cli_base_url: Option<&str>,
    cli_api_key: Option<&str>,
    cli_idle_timeout: Option<u64>,
    file_config: &FileConfig,
    env_get: &impl Fn(&str) -> Option<String>,
) -> Result<OpenAiClientConfig, ConfigError> {
    let preset = resolve_preset(cli_preset, cli_base_url, file_config)?;

    let api_key = match cli_api_key {
        Some(raw) => Some(ApiKeyConfigValue::new(raw)?),
        None => match env_get(API_KEY_ENV_VAR) {
            Some(raw) if !raw.trim().is_empty() => Some(ApiKeyConfigValue::new(raw)?),
            _ => file_config.api_key.clone(),
        },
    };

    let idle_secs = cli_idle_timeout
        .or(file_config.idle_timeout)
        .unwrap_or(DEFAULT_IDLE_TIMEOUT_SECS);
    let idle_timeout = IdleTimeout::from_secs(idle_secs)?;

    Ok(OpenAiClientConfig {
        preset,
        api_key,
        idle_timeout,
    })
}

fn resolve_preset(
    cli_preset: Option<PresetChoice>,
    cli_base_url: Option<&str>,
    file_config: &FileConfig,
) -> Result<Preset, ConfigError> {
    if let Some(url) = cli_base_url {
        return Preset::custom(url).map_err(ConfigError::from);
    }

    match cli_preset {
        Some(PresetChoice::LmStudio) => Ok(Preset::LmStudio),
        Some(PresetChoice::Ollama) => Ok(Preset::Ollama),
        Some(PresetChoice::Strata) => Ok(Preset::Strata),
        Some(PresetChoice::Custom) => match file_config.base_url.as_deref() {
            Some(url) => Preset::custom(url).map_err(ConfigError::from),
            None => Err(ConfigError::MissingBaseUrl),
        },
        None => {
            if let Some(url) = file_config.base_url.as_deref() {
                return Preset::custom(url).map_err(ConfigError::from);
            }
            match file_config.preset.unwrap_or_default() {
                PresetChoice::LmStudio => Ok(Preset::LmStudio),
                PresetChoice::Ollama => Ok(Preset::Ollama),
                PresetChoice::Strata => Ok(Preset::Strata),
                PresetChoice::Custom => Err(ConfigError::MissingBaseUrl),
            }
        }
    }
}

fn resolve_output_mode(
    cli_mode: Option<OutputModeChoice>,
    cli_order: Option<BilingualOrder>,
    cli_line_breaks: Option<BilingualLineBreaks>,
    file_config: &FileConfig,
) -> OutputMode {
    let mode = cli_mode.or(file_config.output_mode).unwrap_or_default();
    let bilingual = BilingualConfig {
        order: cli_order
            .or(file_config.bilingual_order)
            .unwrap_or_default(),
        line_breaks: cli_line_breaks
            .or(file_config.bilingual_line_breaks)
            .unwrap_or_default(),
    };

    match mode {
        OutputModeChoice::Replace => OutputMode::Replace,
        OutputModeChoice::Bilingual => OutputMode::Bilingual(bilingual),
        OutputModeChoice::Both => OutputMode::Both(bilingual),
    }
}

/// Derives the default checkpoint path `<input_dir>/<input_filename>.<target_slug>.locosub.jsonl`.
#[must_use]
pub fn default_checkpoint_path(input_path: &Path, target: &TargetLang) -> PathBuf {
    let parent = input_path.parent().unwrap_or_else(|| Path::new(""));
    let mut out_name = input_path.file_name().map_or_default(OsStr::to_os_string);
    out_name.push(format!(".{}.locosub.jsonl", target.target_slug()));
    parent.join(out_name)
}

fn derive_output_with_suffix(input_path: &Path, suffix: &str) -> PathBuf {
    let parent = input_path.parent().unwrap_or_else(|| Path::new(""));
    let mut name = input_path.file_stem().map_or_default(OsStr::to_os_string);
    name.push(suffix);
    parent.join(name)
}

fn insert_bi_before_ext(path: &Path) -> PathBuf {
    let parent = path.parent().unwrap_or_else(|| Path::new(""));
    let mut name = path.file_stem().map_or_default(OsStr::to_os_string);
    name.push(".bi");
    if let Some(ext) = path.extension() {
        name.push(".");
        name.push(ext);
    }
    parent.join(name)
}

fn derive_and_validate_outputs(
    input_path: &Path,
    format: SubtitleFormat,
    target: &TargetLang,
    output_mode: OutputMode,
    output_override: Option<PathBuf>,
    bilingual_output_override: Option<PathBuf>,
) -> Result<OutputTargets, ConfigError> {
    if bilingual_output_override.is_some() && !matches!(output_mode, OutputMode::Both(_)) {
        return Err(ConfigError::InvalidBilingualOutputFlag);
    }

    let slug = target.target_slug();
    let ext = format.extension();

    match output_mode {
        OutputMode::Replace => {
            let path = output_override.unwrap_or_else(|| {
                derive_output_with_suffix(input_path, &format!(".{slug}.{ext}"))
            });
            Ok(OutputTargets::Replace(path))
        }
        OutputMode::Bilingual(config) => {
            let path = output_override.unwrap_or_else(|| {
                derive_output_with_suffix(input_path, &format!(".{slug}.bi.{ext}"))
            });
            Ok(OutputTargets::Bilingual { path, config })
        }
        OutputMode::Both(config) => {
            let replace = output_override.unwrap_or_else(|| {
                derive_output_with_suffix(input_path, &format!(".{slug}.{ext}"))
            });
            let bilingual =
                bilingual_output_override.unwrap_or_else(|| insert_bi_before_ext(&replace));
            Ok(OutputTargets::Both {
                replace,
                bilingual,
                config,
            })
        }
    }
}

fn normalize_parent_dir(path: &Path) -> &Path {
    match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    }
}

/// Canonicalizes `path`'s existing parent directory and joins `path`'s filename component.
///
/// Bare filenames normalize to `.`; missing or non-directory parents fail fast with
/// [`ConfigError::OutputParentMissing`].
fn canonicalize_parent_and_join(path: &Path) -> Result<PathBuf, ConfigError> {
    let Some(file_name) = path.file_name() else {
        return Err(ConfigError::Io {
            path: path.to_path_buf(),
            source: std::io::Error::new(ErrorKind::InvalidInput, "path must specify a file name"),
        });
    };

    let parent = normalize_parent_dir(path);
    let canon_parent = parent.canonicalize().map_err(|err| {
        if matches!(err.kind(), ErrorKind::NotFound | ErrorKind::NotADirectory) {
            ConfigError::OutputParentMissing(parent.to_path_buf())
        } else {
            ConfigError::Io {
                path: parent.to_path_buf(),
                source: err,
            }
        }
    })?;

    if !canon_parent.is_dir() {
        return Err(ConfigError::OutputParentMissing(parent.to_path_buf()));
    }

    Ok(canon_parent.join(file_name))
}

fn canonical_input_candidates(input_path: &Path) -> Vec<PathBuf> {
    let mut candidates = Vec::with_capacity(2);
    if let Ok(canon) = input_path.canonicalize() {
        candidates.push(canon);
    }
    if let Ok(parent_joined) = canonicalize_parent_and_join(input_path)
        && !candidates.contains(&parent_joined)
    {
        candidates.push(parent_joined);
    }
    if candidates.is_empty() {
        candidates.push(input_path.to_path_buf());
    }
    candidates
}

fn validate_stage1_paths(
    input_path: &Path,
    output_plan: &OutputPlan,
    checkpoint_path: &Path,
) -> Result<(), ConfigError> {
    if output_plan.bilingual_output_override.is_some()
        && !matches!(output_plan.output_mode, OutputMode::Both(_))
    {
        return Err(ConfigError::InvalidBilingualOutputFlag);
    }

    let input_candidates = canonical_input_candidates(input_path);
    let checkpoint_canon = canonicalize_parent_and_join(checkpoint_path)?;
    if input_candidates.contains(&checkpoint_canon) {
        return Err(ConfigError::PathCollision {
            kind: "checkpoint == input".to_owned(),
            path: checkpoint_path.to_path_buf(),
        });
    }

    let out_canon = output_plan
        .output_override
        .as_deref()
        .map(canonicalize_parent_and_join)
        .transpose()?;
    if let (Some(path), Some(canon)) = (output_plan.output_override.as_deref(), out_canon.as_ref())
    {
        if input_candidates.contains(canon) {
            return Err(ConfigError::PathCollision {
                kind: "output == input".to_owned(),
                path: path.to_path_buf(),
            });
        }
        if *canon == checkpoint_canon {
            return Err(ConfigError::PathCollision {
                kind: "checkpoint == output".to_owned(),
                path: checkpoint_path.to_path_buf(),
            });
        }
    }

    let bi_canon = output_plan
        .bilingual_output_override
        .as_deref()
        .map(canonicalize_parent_and_join)
        .transpose()?;
    if let (Some(path), Some(canon)) = (
        output_plan.bilingual_output_override.as_deref(),
        bi_canon.as_ref(),
    ) {
        if input_candidates.contains(canon) {
            return Err(ConfigError::PathCollision {
                kind: "output == input".to_owned(),
                path: path.to_path_buf(),
            });
        }
        if *canon == checkpoint_canon {
            return Err(ConfigError::PathCollision {
                kind: "checkpoint == output".to_owned(),
                path: checkpoint_path.to_path_buf(),
            });
        }
    }

    if let (Some(out_c), Some(bi_c), Some(out_path)) =
        (out_canon, bi_canon, output_plan.output_override.as_deref())
        && out_c == bi_c
    {
        return Err(ConfigError::PathCollision {
            kind: "replace == bilingual".to_owned(),
            path: out_path.to_path_buf(),
        });
    }

    Ok(())
}

fn finalize_output_targets(
    original_input_path: &Path,
    effective_subtitle_path: &Path,
    subtitle_format: SubtitleFormat,
    target: &TargetLang,
    output_plan: &OutputPlan,
    checkpoint_path: &Path,
) -> Result<OutputTargets, ConfigError> {
    let output_targets = derive_and_validate_outputs(
        original_input_path,
        subtitle_format,
        target,
        output_plan.output_mode,
        output_plan.output_override.clone(),
        output_plan.bilingual_output_override.clone(),
    )?;

    validate_paths_and_collisions(
        original_input_path,
        effective_subtitle_path,
        &output_targets,
        checkpoint_path,
    )?;

    Ok(output_targets)
}

fn validate_paths_and_collisions(
    original_input_path: &Path,
    effective_subtitle_path: &Path,
    output_targets: &OutputTargets,
    checkpoint_path: &Path,
) -> Result<(), ConfigError> {
    let mut input_candidates = canonical_input_candidates(original_input_path);
    if effective_subtitle_path != original_input_path {
        for candidate in canonical_input_candidates(effective_subtitle_path) {
            if !input_candidates.contains(&candidate) {
                input_candidates.push(candidate);
            }
        }
    }
    let checkpoint_canon = canonicalize_parent_and_join(checkpoint_path)?;

    if input_candidates.contains(&checkpoint_canon) {
        return Err(ConfigError::PathCollision {
            kind: "checkpoint == input".to_owned(),
            path: checkpoint_path.to_path_buf(),
        });
    }

    match output_targets {
        OutputTargets::Replace(path) | OutputTargets::Bilingual { path, .. } => {
            let out_canon = canonicalize_parent_and_join(path)?;
            if input_candidates.contains(&out_canon) {
                return Err(ConfigError::PathCollision {
                    kind: "output == input".to_owned(),
                    path: path.clone(),
                });
            }
            if out_canon == checkpoint_canon {
                return Err(ConfigError::PathCollision {
                    kind: "checkpoint == output".to_owned(),
                    path: checkpoint_path.to_path_buf(),
                });
            }
        }
        OutputTargets::Both {
            replace, bilingual, ..
        } => {
            let replace_canon = canonicalize_parent_and_join(replace)?;
            let bilingual_canon = canonicalize_parent_and_join(bilingual)?;

            if input_candidates.contains(&replace_canon) {
                return Err(ConfigError::PathCollision {
                    kind: "output == input".to_owned(),
                    path: replace.clone(),
                });
            }
            if input_candidates.contains(&bilingual_canon) {
                return Err(ConfigError::PathCollision {
                    kind: "output == input".to_owned(),
                    path: bilingual.clone(),
                });
            }
            if replace_canon == bilingual_canon {
                return Err(ConfigError::PathCollision {
                    kind: "replace == bilingual".to_owned(),
                    path: replace.clone(),
                });
            }
            if checkpoint_canon == replace_canon || checkpoint_canon == bilingual_canon {
                return Err(ConfigError::PathCollision {
                    kind: "checkpoint == output".to_owned(),
                    path: checkpoint_path.to_path_buf(),
                });
            }
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::fs;
    use std::io::Write as _;

    use tempfile::TempDir;

    use super::*;
    use crate::domain::{ApiKey, DEFAULT_TEMPERATURE};
    use crate::error::DomainError;

    fn no_env(_key: &str) -> Option<String> {
        None
    }

    fn map_env<'a>(pairs: &'a [(&'a str, &'a str)]) -> impl Fn(&str) -> Option<String> + 'a {
        let map: HashMap<&'a str, &'a str> = pairs.iter().copied().collect();
        move |key| map.get(key).map(|v| (*v).to_owned())
    }

    fn base_translate(input_path: PathBuf, target: &str) -> TranslateOverrides {
        TranslateOverrides {
            input_path,
            target: Some(target.to_owned()),
            ..TranslateOverrides::default()
        }
    }

    fn finalize_subtitle_translate(
        resolved: &ResolvedTranslate,
    ) -> Result<TranslateRequest, ConfigError> {
        let InputKind::Subtitle(format) = resolved.input_kind else {
            panic!("expected subtitle InputKind");
        };
        finalize_translate_request(resolved, &resolved.input_path, format)
    }

    #[test]
    fn defaults_apply_when_config_is_empty() {
        let dir = TempDir::new().expect("temp dir");
        let input = dir.path().join("ep01.srt");
        fs::write(&input, "1\n00:00:01,000 --> 00:00:02,000\nHi\n").expect("write input");

        let resolved = resolve_translate(
            base_translate(input, "Spanish"),
            &FileConfig::default(),
            no_env,
        )
        .expect("defaults resolve");
        let request = finalize_subtitle_translate(&resolved).expect("finalize");

        assert_eq!(PresetChoice::default(), PresetChoice::Strata);
        assert_eq!(resolved.client_config.preset, Preset::Strata);
        assert_eq!(
            resolved.client_config.preset.base_url().as_str(),
            "http://127.0.0.1:47831/v1/"
        );
        assert_eq!(resolved.client_config.api_key, None);
        assert_eq!(
            resolved.client_config.idle_timeout.as_duration(),
            std::time::Duration::from_secs(300)
        );
        assert_eq!(request.chunk_config.batch_size.get(), DEFAULT_BATCH_SIZE);
        assert_eq!(request.prev_context_count, DEFAULT_PREV_CONTEXT);
        assert_eq!(request.lookahead_count, DEFAULT_LOOKAHEAD);
        assert_eq!(request.chunk_config.gap_ms.get(), DEFAULT_GAP_MS);
        assert_eq!(request.temperature.get(), DEFAULT_TEMPERATURE);
        assert_eq!(request.thinking_mode, ThinkingMode::Default);
        assert_eq!(
            request.output_targets,
            OutputTargets::Replace(dir.path().join("ep01.spanish.srt"))
        );
        assert!(!request.keep_checkpoint);
        assert_eq!(resolved.retry_guidance, RetryGuidance::Enabled);
        assert_eq!(request.retry_guidance, RetryGuidance::Enabled);
    }

    fn load_sample_file_config(dir: &Path) -> FileConfig {
        let cfg_toml = r#"
preset = "ollama"
api_key = "cfg-key"
model = "qwen3"
target = "French"
source = "Japanese"
encoding = "shift_jis"
thinking = "high"
temperature = 0.7
max_tokens = 2048
idle_timeout = 600
extra_body = { top_p = 0.9, seed = 7 }
batch_size = 12
prev_context = 2
lookahead = 1
gap_ms = 1200
output_mode = "both"
bilingual_order = "original-first"
bilingual_line_breaks = "preserve"
skip_styles = ["OP", "ED", "op"]
keep_checkpoint = true
"#;
        let cfg_path = dir.join("config.toml");
        fs::write(&cfg_path, cfg_toml).expect("write config");
        load_file_config(Some(&cfg_path), None).expect("parse config")
    }

    #[test]
    fn config_toml_overrides_defaults_and_supports_csv_skip_styles() {
        let dir = TempDir::new().expect("temp dir");
        let input = dir.path().join("ep01.srt");
        fs::write(&input, "1\n00:00:01,000 --> 00:00:02,000\nHi\n").expect("write input");

        let file_cfg = load_sample_file_config(dir.path());
        let resolved_cfg = resolve_translate(
            TranslateOverrides {
                input_path: input,
                ..TranslateOverrides::default()
            },
            &file_cfg,
            no_env,
        )
        .expect("config resolve");
        let req_cfg = finalize_subtitle_translate(&resolved_cfg).expect("finalize");

        assert_eq!(resolved_cfg.client_config.preset, Preset::Ollama);
        assert_eq!(
            resolved_cfg
                .client_config
                .api_key
                .as_ref()
                .map(ApiKey::expose),
            Some("cfg-key")
        );
        assert_eq!(
            resolved_cfg.client_config.idle_timeout.as_duration(),
            std::time::Duration::from_secs(600)
        );
        assert_eq!(req_cfg.model.as_ref().map(ModelId::as_str), Some("qwen3"));
        assert_eq!(req_cfg.target.as_str(), "French");
        assert_eq!(
            req_cfg.source.as_ref().map(SourceLang::as_str),
            Some("Japanese")
        );
        assert_eq!(req_cfg.explicit_encoding.as_deref(), Some("shift_jis"));
        assert_eq!(req_cfg.thinking_mode, ThinkingMode::High);
        assert_eq!(req_cfg.temperature.get(), 0.7);
        assert_eq!(req_cfg.max_tokens.map(MaxTokens::get), Some(2048));
        assert_eq!(
            req_cfg
                .extra_body
                .as_ref()
                .and_then(|e| e.as_map().get("seed")),
            Some(&serde_json::json!(7))
        );
        assert_eq!(req_cfg.chunk_config.batch_size.get(), 12);
        assert_eq!(req_cfg.prev_context_count, 2);
        assert_eq!(req_cfg.lookahead_count, 1);
        assert_eq!(req_cfg.chunk_config.gap_ms.get(), 1200);
        assert_eq!(req_cfg.skip_styles.as_slice(), &["ed", "op"]);
        assert!(req_cfg.keep_checkpoint);
        assert_eq!(
            req_cfg.output_targets,
            OutputTargets::Both {
                replace: dir.path().join("ep01.french.srt"),
                bilingual: dir.path().join("ep01.french.bi.srt"),
                config: BilingualConfig {
                    order: BilingualOrder::OriginalFirst,
                    line_breaks: BilingualLineBreaks::Preserve,
                },
            }
        );

        let csv_cfg_path = dir.path().join("csv.toml");
        fs::write(
            &csv_cfg_path,
            "preset = \"lmstudio\"\nskip_styles = \"Signs, OP, signs\"\n",
        )
        .expect("write");
        let csv_cfg = load_file_config(Some(&csv_cfg_path), None).expect("parse csv skip_styles");
        assert_eq!(csv_cfg.preset, Some(PresetChoice::LmStudio));
        assert_eq!(
            csv_cfg.skip_styles.as_ref().map(SkipStyles::as_slice),
            Some(&["op".to_owned(), "signs".to_owned()][..])
        );
    }

    #[test]
    fn precedence_cli_overrides_env_and_config() {
        let dir = TempDir::new().expect("temp dir");
        let input = dir.path().join("ep01.srt");
        fs::write(&input, "1\n00:00:01,000 --> 00:00:02,000\nHi\n").expect("write input");
        let file_cfg = load_sample_file_config(dir.path());

        let resolved_env = resolve_translate(
            TranslateOverrides {
                input_path: input.clone(),
                ..TranslateOverrides::default()
            },
            &file_cfg,
            map_env(&[(API_KEY_ENV_VAR, "env-key")]),
        )
        .expect("env resolve");
        assert_eq!(
            resolved_env
                .client_config
                .api_key
                .as_ref()
                .map(ApiKey::expose),
            Some("env-key")
        );

        let resolved_blank_env = resolve_translate(
            TranslateOverrides {
                input_path: input.clone(),
                ..TranslateOverrides::default()
            },
            &file_cfg,
            map_env(&[(API_KEY_ENV_VAR, "   ")]),
        )
        .expect("blank env falls back");
        assert_eq!(
            resolved_blank_env
                .client_config
                .api_key
                .as_ref()
                .map(ApiKey::expose),
            Some("cfg-key")
        );

        let resolved_cli_lm = resolve_translate(
            TranslateOverrides {
                input_path: input.clone(),
                target: Some("German".to_owned()),
                preset: Some(PresetChoice::LmStudio),
                ..TranslateOverrides::default()
            },
            &file_cfg,
            no_env,
        )
        .expect("cli lmstudio resolve");
        assert_eq!(resolved_cli_lm.client_config.preset, Preset::LmStudio);

        let resolved_cli = resolve_translate(
            TranslateOverrides {
                input_path: input,
                target: Some("German".to_owned()),
                preset: Some(PresetChoice::Strata),
                api_key: Some("cli-key".to_owned()),
                idle_timeout: Some(45),
                batch_size: Some(5),
                temperature: Some(0.1),
                output_mode: Some(OutputModeChoice::Replace),
                ..TranslateOverrides::default()
            },
            &file_cfg,
            map_env(&[(API_KEY_ENV_VAR, "env-key")]),
        )
        .expect("cli resolve");
        let req_cli = finalize_subtitle_translate(&resolved_cli).expect("finalize cli");
        assert_eq!(resolved_cli.client_config.preset, Preset::Strata);
        assert_eq!(
            resolved_cli
                .client_config
                .api_key
                .as_ref()
                .map(ApiKey::expose),
            Some("cli-key")
        );
        assert_eq!(
            resolved_cli.client_config.idle_timeout.as_duration(),
            std::time::Duration::from_secs(45)
        );
        assert_eq!(req_cli.target.as_str(), "German");
        assert_eq!(req_cli.chunk_config.batch_size.get(), 5);
        assert_eq!(req_cli.temperature.get(), 0.1);
        assert_eq!(
            req_cli.output_targets,
            OutputTargets::Replace(dir.path().join("ep01.german.srt"))
        );

        assert!(default_config_path().is_none_or(|p| p.ends_with("locosub/config.toml")));
    }

    #[test]
    fn config_loading_missing_default_vs_explicit_and_error_cases() {
        let dir = TempDir::new().expect("temp dir");
        let missing_default = dir.path().join("nonexistent-default.toml");
        let missing_explicit = dir.path().join("nonexistent-explicit.toml");

        // Missing default config succeeds with defaults
        let cfg = load_file_config(None, Some(&missing_default)).expect("missing default ok");
        assert_eq!(cfg, FileConfig::default());
        assert_eq!(
            load_file_config(None, None).expect("no default path ok"),
            FileConfig::default()
        );

        // Missing explicit config fails fast
        assert!(matches!(
            load_file_config(Some(&missing_explicit), Some(&missing_default)),
            Err(ConfigError::Io { .. })
        ));

        // Malformed TOML fails fast on both explicit and default
        let malformed = dir.path().join("bad.toml");
        fs::write(&malformed, "preset = [unclosed").expect("write");
        assert!(matches!(
            load_file_config(Some(&malformed), None),
            Err(ConfigError::ParseToml { .. })
        ));
        assert!(matches!(
            load_file_config(None, Some(&malformed)),
            Err(ConfigError::ParseToml { .. })
        ));

        // Unknown keys rejected via deny_unknown_fields
        let unknown_key = dir.path().join("unknown.toml");
        fs::write(&unknown_key, "bogus_option = 42\n").expect("write");
        assert!(matches!(
            load_file_config(Some(&unknown_key), None),
            Err(ConfigError::ParseToml { .. })
        ));

        // Invalid UTF-8 rejected
        let bad_utf8 = dir.path().join("utf8.toml");
        fs::write(&bad_utf8, [0xFF_u8, 0xFE, 0x00]).expect("write");
        assert!(matches!(
            load_file_config(Some(&bad_utf8), None),
            Err(ConfigError::InvalidUtf8(_))
        ));

        // Oversized (> 1 MiB) rejected; exact 1 MiB succeeds
        let exact_ok = dir.path().join("exact.toml");
        let padding = "#".repeat(usize::try_from(MAX_CONFIG_FILE_BYTES).expect("fits"));
        fs::write(&exact_ok, &padding).expect("write exact");
        assert_eq!(
            load_file_config(Some(&exact_ok), None).expect("1 MiB ok"),
            FileConfig::default()
        );

        let oversized = dir.path().join("oversized.toml");
        let mut f = fs::File::create(&oversized).expect("create");
        f.write_all(padding.as_bytes()).expect("write");
        f.write_all(b"#").expect("write 1 byte over");
        assert!(matches!(
            load_file_config(Some(&oversized), None),
            Err(ConfigError::FileTooLarge { .. })
        ));
    }

    #[test]
    fn context_file_validation_and_bounds() {
        let dir = TempDir::new().expect("temp dir");

        let missing = dir.path().join("missing.txt");
        assert!(matches!(
            load_context_file(&missing),
            Err(ConfigError::Io { .. })
        ));

        let bad_utf8 = dir.path().join("bad.txt");
        fs::write(&bad_utf8, [0x80_u8, 0x81]).expect("write");
        assert!(matches!(
            load_context_file(&bad_utf8),
            Err(ConfigError::InvalidUtf8(_))
        ));

        let oversized = dir.path().join("big.txt");
        let over_len = usize::try_from(MAX_CONTEXT_FILE_BYTES).expect("fits") + 1;
        fs::write(&oversized, vec![b'a'; over_len]).expect("write");
        assert!(matches!(
            load_context_file(&oversized),
            Err(ConfigError::FileTooLarge { .. })
        ));

        let good = dir.path().join("ctx.txt");
        fs::write(&good, "Series glossary: Shinji -> Shinji").expect("write");
        assert_eq!(
            load_context_file(&good).expect("valid"),
            "Series glossary: Shinji -> Shinji"
        );
    }

    #[test]
    fn output_and_checkpoint_path_derivation_including_unicode_and_symbol_slugs() {
        let dir = TempDir::new().expect("temp dir");
        let out_dir = dir.path().join("out");
        fs::create_dir(&out_dir).expect("mkdir out");

        let ass_input = dir.path().join("ep 01.ass");

        // Replace default
        let r1 = resolve_translate(
            base_translate(ass_input.clone(), "Japanese"),
            &FileConfig::default(),
            no_env,
        )
        .expect("replace");
        let req1 = finalize_subtitle_translate(&r1).expect("finalize r1");
        assert_eq!(
            req1.output_targets,
            OutputTargets::Replace(dir.path().join("ep 01.japanese.ass"))
        );
        assert_eq!(
            req1.checkpoint_path,
            dir.path().join("ep 01.ass.japanese.locosub.jsonl")
        );

        // Bilingual default
        let mut o2 = base_translate(ass_input.clone(), "日本語");
        o2.output_mode = Some(OutputModeChoice::Bilingual);
        let r2 = resolve_translate(o2, &FileConfig::default(), no_env).expect("bilingual");
        let req2 = finalize_subtitle_translate(&r2).expect("finalize r2");
        assert_eq!(
            req2.output_targets,
            OutputTargets::Bilingual {
                path: dir.path().join("ep 01.日本語.bi.ass"),
                config: BilingualConfig::default(),
            }
        );
        assert_eq!(
            req2.checkpoint_path,
            dir.path().join("ep 01.ass.日本語.locosub.jsonl")
        );

        // Symbol-only target falls back to "translated"
        let r_sym = resolve_translate(
            base_translate(ass_input.clone(), "🚀✨"),
            &FileConfig::default(),
            no_env,
        )
        .expect("symbol fallback");
        let req_sym = finalize_subtitle_translate(&r_sym).expect("finalize r_sym");
        assert_eq!(
            req_sym.output_targets,
            OutputTargets::Replace(dir.path().join("ep 01.translated.ass"))
        );
        assert_eq!(
            req_sym.checkpoint_path,
            dir.path().join("ep 01.ass.translated.locosub.jsonl")
        );

        // Both mode with -o out/ep01.ass inserts .bi before .ass
        let mut o3 = base_translate(ass_input.clone(), "Spanish");
        o3.output_mode = Some(OutputModeChoice::Both);
        o3.output = Some(out_dir.join("ep01.ass"));
        let r3 = resolve_translate(o3, &FileConfig::default(), no_env).expect("both with -o");
        let req3 = finalize_subtitle_translate(&r3).expect("finalize r3");
        assert_eq!(
            req3.output_targets,
            OutputTargets::Both {
                replace: out_dir.join("ep01.ass"),
                bilingual: out_dir.join("ep01.bi.ass"),
                config: BilingualConfig::default(),
            }
        );

        // Both mode with explicit --bilingual-output
        let mut o4 = base_translate(ass_input.clone(), "Spanish");
        o4.output_mode = Some(OutputModeChoice::Both);
        o4.output = Some(out_dir.join("rep.ass"));
        o4.bilingual_output = Some(out_dir.join("bi.ass"));
        let r4 = resolve_translate(o4, &FileConfig::default(), no_env).expect("both custom");
        let req4 = finalize_subtitle_translate(&r4).expect("finalize r4");
        assert_eq!(
            req4.output_targets,
            OutputTargets::Both {
                replace: out_dir.join("rep.ass"),
                bilingual: out_dir.join("bi.ass"),
                config: BilingualConfig::default(),
            }
        );

        // --bilingual-output rejected for replace and bilingual
        for mode in [OutputModeChoice::Replace, OutputModeChoice::Bilingual] {
            let mut bad = base_translate(ass_input.clone(), "Spanish");
            bad.output_mode = Some(mode);
            bad.bilingual_output = Some(out_dir.join("bi.ass"));
            assert!(matches!(
                resolve_translate(bad, &FileConfig::default(), no_env),
                Err(ConfigError::InvalidBilingualOutputFlag)
            ));
        }
    }

    #[test]
    fn canonicalized_collision_checks_and_missing_parent_dir() {
        let dir = TempDir::new().expect("temp dir");
        let input = dir.path().join("ep01.srt");
        fs::write(&input, "1\n00:00:01,000 --> 00:00:02,000\nHi\n").expect("write");

        // ./ep01.srt vs ep01.srt collision (output == input)
        let mut dot_out = base_translate(input.clone(), "es");
        dot_out.output = Some(dir.path().join(".").join("ep01.srt"));
        assert!(matches!(
            resolve_translate(dot_out, &FileConfig::default(), no_env),
            Err(ConfigError::PathCollision { ref kind, .. }) if kind == "output == input"
        ));

        // replace == bilingual collision
        let mut same_both = base_translate(input.clone(), "es");
        same_both.output_mode = Some(OutputModeChoice::Both);
        same_both.output = Some(dir.path().join("out.srt"));
        same_both.bilingual_output = Some(dir.path().join(".").join("out.srt"));
        assert!(matches!(
            resolve_translate(same_both, &FileConfig::default(), no_env),
            Err(ConfigError::PathCollision { ref kind, .. }) if kind == "replace == bilingual"
        ));

        // checkpoint == input collision
        let mut cp_in = base_translate(input.clone(), "es");
        cp_in.checkpoint = Some(dir.path().join(".").join("ep01.srt"));
        assert!(matches!(
            resolve_translate(cp_in, &FileConfig::default(), no_env),
            Err(ConfigError::PathCollision { ref kind, .. }) if kind == "checkpoint == input"
        ));

        // checkpoint == output collision
        let mut cp_out = base_translate(input.clone(), "es");
        cp_out.output = Some(dir.path().join("out.srt"));
        cp_out.checkpoint = Some(dir.path().join(".").join("out.srt"));
        assert!(matches!(
            resolve_translate(cp_out, &FileConfig::default(), no_env),
            Err(ConfigError::PathCollision { ref kind, .. }) if kind == "checkpoint == output"
        ));

        // Missing output parent directory fails fast
        let mut missing_out_parent = base_translate(input.clone(), "es");
        missing_out_parent.output = Some(dir.path().join("no_such_dir").join("out.srt"));
        assert!(matches!(
            resolve_translate(missing_out_parent, &FileConfig::default(), no_env),
            Err(ConfigError::OutputParentMissing(_))
        ));

        // Missing checkpoint parent directory fails fast
        let mut missing_cp_parent = base_translate(input, "es");
        missing_cp_parent.checkpoint = Some(dir.path().join("no_such_dir").join("cp.jsonl"));
        assert!(matches!(
            resolve_translate(missing_cp_parent, &FileConfig::default(), no_env),
            Err(ConfigError::OutputParentMissing(_))
        ));
    }

    #[cfg(unix)]
    #[test]
    fn symlinked_dir_and_file_collisions_fail_fast() {
        use std::os::unix::fs::symlink;

        let dir = TempDir::new().expect("temp dir");
        let real_dir = dir.path().join("real");
        let link_dir = dir.path().join("link");
        fs::create_dir(&real_dir).expect("mkdir");
        symlink(&real_dir, &link_dir).expect("symlink dir");

        let real_input = real_dir.join("ep01.srt");
        fs::write(&real_input, "1\n00:00:01,000 --> 00:00:02,000\nHi\n").expect("write");

        // Input in real_dir, output via symlinked link_dir
        let mut sym_dir_out = base_translate(real_input.clone(), "es");
        sym_dir_out.output = Some(link_dir.join("ep01.srt"));
        assert!(matches!(
            resolve_translate(sym_dir_out, &FileConfig::default(), no_env),
            Err(ConfigError::PathCollision { ref kind, .. }) if kind == "output == input"
        ));

        // Symlinked input file pointing to real_input, output targeting real_input
        let sym_file = dir.path().join("alias.srt");
        symlink(&real_input, &sym_file).expect("symlink file");
        let mut sym_file_out = base_translate(sym_file, "es");
        sym_file_out.output = Some(real_input);
        assert!(matches!(
            resolve_translate(sym_file_out, &FileConfig::default(), no_env),
            Err(ConfigError::PathCollision { ref kind, .. }) if kind == "output == input"
        ));
    }

    #[test]
    fn validation_errors_for_preset_url_timeout_batch_temp_and_extra_body() {
        let dir = TempDir::new().expect("temp dir");
        let input = dir.path().join("ep01.srt");

        // Missing target
        assert!(matches!(
            resolve_translate(
                TranslateOverrides {
                    input_path: input.clone(),
                    ..TranslateOverrides::default()
                },
                &FileConfig::default(),
                no_env,
            ),
            Err(ConfigError::MissingTarget)
        ));

        // --preset custom without --base-url
        let mut custom_no_url = base_translate(input.clone(), "es");
        custom_no_url.preset = Some(PresetChoice::Custom);
        assert!(matches!(
            resolve_translate(custom_no_url, &FileConfig::default(), no_env),
            Err(ConfigError::MissingBaseUrl)
        ));

        // --base-url overrides preset into Preset::Custom with trailing slash
        let mut base_url_override = base_translate(input.clone(), "es");
        base_url_override.preset = Some(PresetChoice::Ollama);
        base_url_override.base_url = Some("http://127.0.0.1:9000/v1".to_owned());
        let resolved_url =
            resolve_translate(base_url_override, &FileConfig::default(), no_env).expect("custom");
        assert_eq!(
            resolved_url.client_config.preset.base_url().as_str(),
            "http://127.0.0.1:9000/v1/"
        );

        // Config preset=custom + base_url overridden by CLI --preset ollama
        let cfg_custom = FileConfig {
            preset: Some(PresetChoice::Custom),
            base_url: Some("http://127.0.0.1:9000/v1".to_owned()),
            ..FileConfig::default()
        };
        let models_res = resolve_models(
            &ModelsOverrides {
                preset: Some(PresetChoice::Ollama),
                ..ModelsOverrides::default()
            },
            &cfg_custom,
            no_env,
        )
        .expect("cli preset wins");
        assert_eq!(models_res.client_config.preset, Preset::Ollama);

        // --idle-timeout 0
        let mut zero_timeout = base_translate(input.clone(), "es");
        zero_timeout.idle_timeout = Some(0);
        assert!(matches!(
            resolve_translate(zero_timeout, &FileConfig::default(), no_env),
            Err(ConfigError::Domain(DomainError::InvalidIdleTimeout))
        ));

        // --batch-size 0
        let mut zero_batch = base_translate(input.clone(), "es");
        zero_batch.batch_size = Some(0);
        assert!(matches!(
            resolve_translate(zero_batch, &FileConfig::default(), no_env),
            Err(ConfigError::Domain(DomainError::InvalidBatchSize))
        ));

        // --temperature out of range
        for bad_temp in [-0.01_f32, 2.01, f32::NAN, f32::INFINITY] {
            let mut o = base_translate(input.clone(), "es");
            o.temperature = Some(bad_temp);
            assert!(matches!(
                resolve_translate(o, &FileConfig::default(), no_env),
                Err(ConfigError::Domain(DomainError::InvalidTemperature(_)))
            ));
        }

        // --extra-body invalid JSON / non-object / reserved key
        let mut bad_json = base_translate(input.clone(), "es");
        bad_json.extra_body = Some("{oops".to_owned());
        assert!(matches!(
            resolve_translate(bad_json, &FileConfig::default(), no_env),
            Err(ConfigError::Domain(DomainError::ExtraBodyInvalidJson(_)))
        ));

        let mut non_obj = base_translate(input.clone(), "es");
        non_obj.extra_body = Some("[1,2]".to_owned());
        assert!(matches!(
            resolve_translate(non_obj, &FileConfig::default(), no_env),
            Err(ConfigError::Domain(DomainError::ExtraBodyNotObject))
        ));

        let mut reserved = base_translate(input, "es");
        reserved.extra_body = Some(r#"{"response_format":"text"}"#.to_owned());
        assert!(matches!(
            resolve_translate(reserved, &FileConfig::default(), no_env),
            Err(ConfigError::Domain(DomainError::ExtraBodyReservedKey(ref k))) if k == "response_format"
        ));
    }

    #[test]
    fn export_resolution_and_finalization_with_target_and_checkpoint() {
        let dir = TempDir::new().expect("temp dir");
        let input = dir.path().join("ep01.ass");
        let header_target = TargetLang::new("Spanish").expect("valid");

        // Export via --checkpoint derives output using header_target
        let cp_path = dir.path().join("custom.jsonl");
        let resolved_cp = resolve_export(
            ExportOverrides {
                input_path: input.clone(),
                checkpoint: Some(cp_path.clone()),
                output_mode: Some(OutputModeChoice::Both),
                ..ExportOverrides::default()
            },
            &FileConfig::default(),
        )
        .expect("export resolve");
        let finalized = finalize_export_request(
            &resolved_cp,
            &resolved_cp.input_path,
            SubtitleFormat::Ass,
            &header_target,
        )
        .expect("finalize export");
        assert_eq!(finalized.checkpoint_path, cp_path);
        assert_eq!(
            finalized.output_targets,
            OutputTargets::Both {
                replace: dir.path().join("ep01.spanish.ass"),
                bilingual: dir.path().join("ep01.spanish.bi.ass"),
                config: BilingualConfig::default(),
            }
        );

        // Export via -t derives default checkpoint path
        let resolved_t = resolve_export(
            ExportOverrides {
                input_path: input.clone(),
                target: Some("Japanese".to_owned()),
                ..ExportOverrides::default()
            },
            &FileConfig::default(),
        )
        .expect("export -t resolve");
        assert_eq!(
            resolved_t.checkpoint_path,
            dir.path().join("ep01.ass.japanese.locosub.jsonl")
        );

        // Export rejecting --bilingual-output unless mode=both
        assert!(matches!(
            resolve_export(
                ExportOverrides {
                    input_path: input.clone(),
                    target: Some("Japanese".to_owned()),
                    output_mode: Some(OutputModeChoice::Bilingual),
                    bilingual_output: Some(dir.path().join("bi.ass")),
                    ..ExportOverrides::default()
                },
                &FileConfig::default(),
            ),
            Err(ConfigError::InvalidBilingualOutputFlag)
        ));

        // Export missing selector fails fast
        assert!(matches!(
            resolve_export(
                ExportOverrides {
                    input_path: input,
                    ..ExportOverrides::default()
                },
                &FileConfig::default(),
            ),
            Err(ConfigError::MissingExportSelector)
        ));
    }

    #[test]
    fn config_toml_rejects_removed_format_field() {
        let dir = TempDir::new().expect("temp dir");
        for value in ["lines", "auto", "json-schema"] {
            let cfg_path = dir.path().join(format!("config-{value}.toml"));
            fs::write(&cfg_path, format!("format = \"{value}\"\n")).expect("write config");
            let err = load_file_config(Some(&cfg_path), None)
                .expect_err("removed format key must fail fast");
            assert!(
                matches!(err, ConfigError::ParseToml { .. }),
                "expected ParseToml for format = {value}, got {err:?}"
            );
        }
    }

    #[test]
    fn stage2_finalization_with_distinct_effective_subtitle_path_and_collisions() {
        let dir = TempDir::new().expect("temp dir");
        let original = dir.path().join("My.Movie.srt");
        let temp_sub = dir.path().join(".locosub-extract-123.ass");
        fs::write(&original, "stub").expect("write original");
        fs::write(&temp_sub, "stub").expect("write temp");

        let mut overrides = base_translate(original.clone(), "zh-CN");
        overrides.output_mode = Some(OutputModeChoice::Both);
        let resolved =
            resolve_translate(overrides, &FileConfig::default(), no_env).expect("stage 1");

        let finalized =
            finalize_translate_request(&resolved, &temp_sub, SubtitleFormat::Ass).expect("stage 2");
        assert_eq!(finalized.input_path, temp_sub);
        assert_eq!(
            finalized.checkpoint_path,
            dir.path().join("My.Movie.srt.zh-cn.locosub.jsonl")
        );
        assert_eq!(
            finalized.output_targets,
            OutputTargets::Both {
                replace: dir.path().join("My.Movie.zh-cn.ass"),
                bilingual: dir.path().join("My.Movie.zh-cn.bi.ass"),
                config: BilingualConfig::default(),
            }
        );

        // Stage-2 collision when -o points to effective_subtitle_path.
        let mut out_temp_overrides = base_translate(original.clone(), "zh-CN");
        out_temp_overrides.output = Some(temp_sub.clone());
        let resolved_out_temp =
            resolve_translate(out_temp_overrides, &FileConfig::default(), no_env).expect("stage 1");
        assert!(matches!(
            finalize_translate_request(&resolved_out_temp, &temp_sub, SubtitleFormat::Ass),
            Err(ConfigError::PathCollision { ref kind, .. }) if kind == "output == input"
        ));

        // Stage-2 collision when --checkpoint points to effective_subtitle_path.
        let mut cp_temp_overrides = base_translate(original.clone(), "zh-CN");
        cp_temp_overrides.checkpoint = Some(temp_sub.clone());
        let resolved_cp_temp =
            resolve_translate(cp_temp_overrides, &FileConfig::default(), no_env).expect("stage 1");
        assert!(matches!(
            finalize_translate_request(&resolved_cp_temp, &temp_sub, SubtitleFormat::Ass),
            Err(ConfigError::PathCollision { ref kind, .. }) if kind == "checkpoint == input"
        ));

        // Export Stage 2 uses resolved.input_path stem + effective subtitle format.
        let target = TargetLang::new("zh-CN").expect("valid target");
        let resolved_exp = resolve_export(
            ExportOverrides {
                input_path: original,
                target: Some("zh-CN".to_owned()),
                output_mode: Some(OutputModeChoice::Both),
                ..ExportOverrides::default()
            },
            &FileConfig::default(),
        )
        .expect("export stage 1");
        let finalized_exp =
            finalize_export_request(&resolved_exp, &temp_sub, SubtitleFormat::Ass, &target)
                .expect("export stage 2");
        assert_eq!(finalized_exp.input_path, temp_sub);
        assert_eq!(
            finalized_exp.output_targets,
            OutputTargets::Both {
                replace: dir.path().join("My.Movie.zh-cn.ass"),
                bilingual: dir.path().join("My.Movie.zh-cn.bi.ass"),
                config: BilingualConfig::default(),
            }
        );
    }

    #[test]
    fn video_container_resolution_and_stage2_derivation_and_collisions() {
        let dir = TempDir::new().expect("temp dir");

        for name in ["movie.mkv", "clip.mp4", "Clip.MOV"] {
            let video = dir.path().join(name);
            let res_tr = resolve_translate(
                base_translate(video.clone(), "zh-CN"),
                &FileConfig::default(),
                no_env,
            )
            .expect("video translate stage 1");
            assert_eq!(res_tr.input_kind, InputKind::VideoContainer);

            let res_exp = resolve_export(
                ExportOverrides {
                    input_path: video,
                    target: Some("zh-CN".to_owned()),
                    ..ExportOverrides::default()
                },
                &FileConfig::default(),
            )
            .expect("video export stage 1");
            assert_eq!(res_exp.input_kind, InputKind::VideoContainer);
        }

        // Unsupported extensions fail fast with DomainError::UnsupportedInputExtension.
        for bad in ["ep01.vtt", "no_ext"] {
            let err_tr = resolve_translate(
                base_translate(dir.path().join(bad), "es"),
                &FileConfig::default(),
                no_env,
            )
            .expect_err("bad ext must fail");
            assert!(matches!(
                err_tr,
                ConfigError::Domain(DomainError::UnsupportedInputExtension { .. })
            ));

            let err_exp = resolve_export(
                ExportOverrides {
                    input_path: dir.path().join(bad),
                    target: Some("es".to_owned()),
                    ..ExportOverrides::default()
                },
                &FileConfig::default(),
            )
            .expect_err("bad export ext must fail");
            assert!(matches!(
                err_exp,
                ConfigError::Domain(DomainError::UnsupportedInputExtension { .. })
            ));
        }

        // Stage-1 explicit collisions against video path fail fast.
        let movie = dir.path().join("My.Movie.mkv");
        fs::write(&movie, b"stub").expect("write video");
        let mut out_video = base_translate(movie.clone(), "zh-CN");
        out_video.output = Some(movie.clone());
        assert!(matches!(
            resolve_translate(out_video, &FileConfig::default(), no_env),
            Err(ConfigError::PathCollision { ref kind, .. }) if kind == "output == input"
        ));

        let mut cp_video = base_translate(movie.clone(), "zh-CN");
        cp_video.checkpoint = Some(movie.clone());
        assert!(matches!(
            resolve_translate(cp_video, &FileConfig::default(), no_env),
            Err(ConfigError::PathCollision { ref kind, .. }) if kind == "checkpoint == input"
        ));

        // Stage-2 derives <video_stem>.<target>.<sub_ext> and .bi.<sub_ext>.
        let mut both_tr = base_translate(movie.clone(), "zh-CN");
        both_tr.output_mode = Some(OutputModeChoice::Both);
        let res_both = resolve_translate(both_tr, &FileConfig::default(), no_env).expect("stage 1");
        let temp_ass = dir.path().join(".locosub-extract-abc.ass");
        fs::write(&temp_ass, b"stub").expect("write temp");
        let finalized_both =
            finalize_translate_request(&res_both, &temp_ass, SubtitleFormat::Ass).expect("stage 2");
        assert_eq!(finalized_both.input_path, temp_ass);
        assert_eq!(
            finalized_both.checkpoint_path,
            dir.path().join("My.Movie.mkv.zh-cn.locosub.jsonl")
        );
        assert_eq!(
            finalized_both.output_targets,
            OutputTargets::Both {
                replace: dir.path().join("My.Movie.zh-cn.ass"),
                bilingual: dir.path().join("My.Movie.zh-cn.bi.ass"),
                config: BilingualConfig::default(),
            }
        );

        // Stage-2 rejects -o <video> even if bypassed or aliased, and -o <temp>.
        let mut out_temp = base_translate(movie, "zh-CN");
        out_temp.output = Some(temp_ass.clone());
        let res_out_temp =
            resolve_translate(out_temp, &FileConfig::default(), no_env).expect("stage 1");
        assert!(matches!(
            finalize_translate_request(&res_out_temp, &temp_ass, SubtitleFormat::Ass),
            Err(ConfigError::PathCollision { ref kind, .. }) if kind == "output == input"
        ));
    }

    #[test]
    fn retry_guidance_config_precedence_validation_and_shared_subcommands() {
        let dir = TempDir::new().expect("temp dir");
        let input = dir.path().join("ep01.srt");
        fs::write(&input, "1\n00:00:01,000 --> 00:00:02,000\nHi\n").expect("write input");

        // `guidance = false` in config.toml disables retry guidance by default.
        let false_cfg_path = dir.path().join("guidance-false.toml");
        fs::write(&false_cfg_path, "guidance = false\n").expect("write false config");
        let false_cfg =
            load_file_config(Some(&false_cfg_path), None).expect("parse guidance=false");
        assert_eq!(false_cfg.guidance, Some(false));

        let resolved_false =
            resolve_translate(base_translate(input.clone(), "Spanish"), &false_cfg, no_env)
                .expect("resolve guidance=false");
        assert_eq!(resolved_false.retry_guidance, RetryGuidance::Disabled);
        let req_false = finalize_subtitle_translate(&resolved_false).expect("finalize");
        assert_eq!(req_false.retry_guidance, RetryGuidance::Disabled);

        // CLI `--no-guidance` (`Some(RetryGuidance::Disabled)`) overrides `guidance = true`.
        let true_cfg_path = dir.path().join("guidance-true.toml");
        fs::write(&true_cfg_path, "guidance = true\n").expect("write true config");
        let true_cfg = load_file_config(Some(&true_cfg_path), None).expect("parse guidance=true");
        assert_eq!(true_cfg.guidance, Some(true));

        let resolved_true =
            resolve_translate(base_translate(input.clone(), "Spanish"), &true_cfg, no_env)
                .expect("resolve guidance=true");
        assert_eq!(resolved_true.retry_guidance, RetryGuidance::Enabled);

        let mut cli_disabled = base_translate(input.clone(), "Spanish");
        cli_disabled.retry_guidance = Some(RetryGuidance::Disabled);
        let resolved_cli_override =
            resolve_translate(cli_disabled, &true_cfg, no_env).expect("cli overrides config");
        assert_eq!(
            resolved_cli_override.retry_guidance,
            RetryGuidance::Disabled
        );
        let req_cli_override =
            finalize_subtitle_translate(&resolved_cli_override).expect("finalize");
        assert_eq!(req_cli_override.retry_guidance, RetryGuidance::Disabled);

        // Non-boolean `guidance` fails fast with ConfigError::ParseToml.
        let bad_cfg_path = dir.path().join("guidance-bad.toml");
        fs::write(&bad_cfg_path, "guidance = \"off\"\n").expect("write bad config");
        assert!(matches!(
            load_file_config(Some(&bad_cfg_path), None),
            Err(ConfigError::ParseToml { .. })
        ));

        // Shared `FileConfig` with `guidance = false` is accepted and ignored by `export` and `models`.
        let resolved_export = resolve_export(
            ExportOverrides {
                input_path: input,
                target: Some("Spanish".to_owned()),
                ..ExportOverrides::default()
            },
            &false_cfg,
        )
        .expect("export ignores guidance=false");
        assert_eq!(
            resolved_export.input_kind,
            InputKind::Subtitle(SubtitleFormat::Srt)
        );

        let resolved_models = resolve_models(&ModelsOverrides::default(), &false_cfg, no_env)
            .expect("models ignores guidance=false");
        assert_eq!(resolved_models.client_config.preset, Preset::Strata);
    }
}
