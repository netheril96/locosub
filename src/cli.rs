use std::path::{Path, PathBuf};

use clap::{ArgGroup, Args, Parser, Subcommand, ValueEnum};

use crate::config::{
    ExportOverrides, FileConfig, ModelsOverrides, OutputModeChoice, PresetChoice, ResolvedExport,
    ResolvedModels, ResolvedTranslate, TranslateOverrides, resolve_export, resolve_models,
    resolve_translate,
};
use crate::domain::{BilingualLineBreaks, BilingualOrder, RetryGuidance, ThinkingMode};
use crate::error::ConfigError;

/// Command-line interface for `locosub`.
#[derive(Debug, Clone, Parser)]
#[command(
    name = "locosub",
    version,
    about = "Translate subtitle (.srt, .ssa, .ass) and video files using local OpenAI-compatible LLM servers"
)]
pub struct Cli {
    #[command(subcommand)]
    pub command: Command,
}

/// Top-level `locosub` subcommands.
#[derive(Debug, Clone, Subcommand)]
pub enum Command {
    /// Translate a subtitle (.srt, .ssa, .ass) or video file.
    Translate(Box<TranslateArgs>),
    /// Export subtitle outputs for a subtitle (.srt, .ssa, .ass) or video file from a checkpoint (no LLM calls).
    Export(ExportArgs),
    /// List models currently exposed by the configured OpenAI-compatible endpoint.
    Models(ModelsArgs),
}

impl Command {
    /// Returns any explicit `--config` path passed to the active subcommand.
    #[must_use]
    pub fn config_path(&self) -> Option<&Path> {
        match self {
            Self::Translate(args) => args.config.as_deref(),
            Self::Export(args) => args.config.as_deref(),
            Self::Models(args) => args.config.as_deref(),
        }
    }
}

/// Endpoint preset CLI choices.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum CliPreset {
    #[value(name = "lmstudio")]
    LmStudio,
    Ollama,
    Strata,
    Custom,
}

impl From<CliPreset> for PresetChoice {
    fn from(value: CliPreset) -> Self {
        match value {
            CliPreset::LmStudio => Self::LmStudio,
            CliPreset::Ollama => Self::Ollama,
            CliPreset::Strata => Self::Strata,
            CliPreset::Custom => Self::Custom,
        }
    }
}

/// Reasoning / thinking intensity CLI choices.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum CliThinking {
    Default,
    Off,
    Low,
    Medium,
    High,
}

impl From<CliThinking> for ThinkingMode {
    fn from(value: CliThinking) -> Self {
        match value {
            CliThinking::Default => Self::Default,
            CliThinking::Off => Self::Off,
            CliThinking::Low => Self::Low,
            CliThinking::Medium => Self::Medium,
            CliThinking::High => Self::High,
        }
    }
}

/// Subtitle output mode CLI choices.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum CliOutputMode {
    Replace,
    Bilingual,
    Both,
}

impl From<CliOutputMode> for OutputModeChoice {
    fn from(value: CliOutputMode) -> Self {
        match value {
            CliOutputMode::Replace => Self::Replace,
            CliOutputMode::Bilingual => Self::Bilingual,
            CliOutputMode::Both => Self::Both,
        }
    }
}

/// Line order within bilingual subtitle cues.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum CliBilingualOrder {
    #[value(name = "translated-first")]
    TranslatedFirst,
    #[value(name = "original-first")]
    OriginalFirst,
}

impl From<CliBilingualOrder> for BilingualOrder {
    fn from(value: CliBilingualOrder) -> Self {
        match value {
            CliBilingualOrder::TranslatedFirst => Self::TranslatedFirst,
            CliBilingualOrder::OriginalFirst => Self::OriginalFirst,
        }
    }
}

/// Internal line break handling within bilingual subtitle cues.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum CliBilingualLineBreaks {
    Flatten,
    Preserve,
}

impl From<CliBilingualLineBreaks> for BilingualLineBreaks {
    fn from(value: CliBilingualLineBreaks) -> Self {
        match value {
            CliBilingualLineBreaks::Flatten => Self::Flatten,
            CliBilingualLineBreaks::Preserve => Self::Preserve,
        }
    }
}

/// CLI arguments for `locosub translate`.
#[derive(Debug, Clone, Args)]
pub struct TranslateArgs {
    /// Input subtitle (.srt, .ssa, .ass) or supported video file.
    #[arg(value_name = "INPUT")]
    pub input: PathBuf,

    /// Target language for translation.
    #[arg(short = 't', long, value_name = "LANG")]
    pub target: Option<String>,

    /// Optional source language hint.
    #[arg(short = 's', long, value_name = "LANG")]
    pub source: Option<String>,

    /// Explicit input text encoding label (e.g. `shift_jis`, `windows-1252`).
    #[arg(
        long,
        value_name = "LABEL",
        help = "Explicit input text encoding label (e.g. shift_jis, windows-1252)"
    )]
    pub encoding: Option<String>,

    /// Path to TOML configuration file (overrides default ~/.config/locosub/config.toml).
    #[arg(long, value_name = "PATH")]
    pub config: Option<PathBuf>,

    /// Local OpenAI-compatible server preset (default: strata).
    #[arg(long, value_enum)]
    pub preset: Option<CliPreset>,

    /// Override OpenAI-compatible /v1 base URL (required with --preset custom).
    #[arg(long, value_name = "URL")]
    pub base_url: Option<String>,

    /// Bearer API key for the LLM endpoint (also checks `LOCOSUB_API_KEY`).
    #[arg(
        long,
        value_name = "KEY",
        help = "Bearer API key for the LLM endpoint (also checks LOCOSUB_API_KEY)"
    )]
    pub api_key: Option<String>,

    /// Model identifier exposed by the endpoint (auto-detected if omitted and exactly 1 loaded).
    #[arg(short = 'm', long, value_name = "ID")]
    pub model: Option<String>,

    /// Reasoning / thinking intensity sent to the endpoint (default: default).
    #[arg(long, value_enum)]
    pub thinking: Option<CliThinking>,

    /// Sampling temperature in [0.0, 2.0] (default: 0.3).
    #[arg(long, allow_hyphen_values = true, value_name = "F")]
    pub temperature: Option<f32>,

    /// Optional max completion tokens per request (>= 1).
    #[arg(long, value_name = "N")]
    pub max_tokens: Option<u32>,

    /// Per-chunk SSE stream idle timeout in seconds (default: 300; must be >= 1).
    #[arg(long, value_name = "SECS")]
    pub idle_timeout: Option<u64>,

    /// Additional JSON object merged into chat completion requests.
    #[arg(long, value_name = "JSON")]
    pub extra_body: Option<String>,

    /// Inline project/series context hint injected into the system prompt.
    #[arg(long, value_name = "TEXT", conflicts_with = "context_file")]
    pub context: Option<String>,

    /// UTF-8 file (<= 1 MiB) containing project/series context injected into the system prompt.
    #[arg(long, value_name = "PATH", conflicts_with = "context")]
    pub context_file: Option<PathBuf>,

    /// Maximum cues per LLM batch (>= 1; default: 20).
    #[arg(long, value_name = "N")]
    pub batch_size: Option<usize>,

    /// Number of preceding translated cues included as read-only context (default: 6).
    #[arg(long, value_name = "N")]
    pub prev_context: Option<usize>,

    /// Number of upcoming source cues included as read-only context (default: 4).
    #[arg(long, value_name = "N")]
    pub lookahead: Option<usize>,

    /// Silence gap threshold in milliseconds that splits batches (0 disables; default: 2500).
    #[arg(long, value_name = "MS")]
    pub gap_ms: Option<u64>,

    /// Output artifact mode (default: replace).
    #[arg(long, value_enum)]
    pub output_mode: Option<CliOutputMode>,

    /// Output file path (replace file in `replace`/`both` modes, or bilingual file in `bilingual` mode).
    #[arg(short = 'o', long, value_name = "PATH")]
    pub output: Option<PathBuf>,

    /// Bilingual output file path (valid only with --output-mode both).
    #[arg(long, value_name = "PATH")]
    pub bilingual_output: Option<PathBuf>,

    /// Line order within bilingual cues (default: translated-first).
    #[arg(long, value_enum)]
    pub bilingual_order: Option<CliBilingualOrder>,

    /// Line break handling within each half of a bilingual cue (default: flatten).
    #[arg(long, value_enum)]
    pub bilingual_line_breaks: Option<CliBilingualLineBreaks>,

    /// Comma-separated or repeated SSA/ASS style names to skip during translation.
    #[arg(long, value_delimiter = ',', value_name = "CSV")]
    pub skip_styles: Option<Vec<String>>,

    /// Override JSONL checkpoint file path.
    #[arg(long, value_name = "PATH")]
    pub checkpoint: Option<PathBuf>,

    /// Ignore any existing checkpoint and start a fresh translation run.
    #[arg(long)]
    pub no_resume: bool,

    /// Retain the JSONL checkpoint file after translation succeeds.
    #[arg(long)]
    pub keep_checkpoint: bool,

    /// Disable corrective ### GUIDANCE hints on retry, salvage, or bisection attempts.
    #[arg(long)]
    pub no_guidance: bool,
}

impl TranslateArgs {
    /// Resolves CLI arguments against `file_config`, `env_get`, and defaults.
    ///
    /// # Errors
    /// Returns [`ConfigError`] on invalid values, missing required flags, missing parent
    /// directories, or path collisions.
    pub fn resolve(
        &self,
        file_config: &FileConfig,
        env_get: impl Fn(&str) -> Option<String>,
    ) -> Result<ResolvedTranslate, ConfigError> {
        resolve_translate(
            TranslateOverrides {
                input_path: self.input.clone(),
                target: self.target.clone(),
                source: self.source.clone(),
                encoding: self.encoding.clone(),
                preset: self.preset.map(Into::into),
                base_url: self.base_url.clone(),
                api_key: self.api_key.clone(),
                model: self.model.clone(),
                thinking: self.thinking.map(Into::into),
                temperature: self.temperature,
                max_tokens: self.max_tokens,
                idle_timeout: self.idle_timeout,
                extra_body: self.extra_body.clone(),
                context: self.context.clone(),
                context_file: self.context_file.clone(),
                batch_size: self.batch_size,
                prev_context: self.prev_context,
                lookahead: self.lookahead,
                gap_ms: self.gap_ms,
                output_mode: self.output_mode.map(Into::into),
                output: self.output.clone(),
                bilingual_output: self.bilingual_output.clone(),
                bilingual_order: self.bilingual_order.map(Into::into),
                bilingual_line_breaks: self.bilingual_line_breaks.map(Into::into),
                skip_styles: self.skip_styles.clone(),
                checkpoint: self.checkpoint.clone(),
                no_resume: self.no_resume,
                keep_checkpoint: self.keep_checkpoint.then_some(true),
                retry_guidance: self.no_guidance.then_some(RetryGuidance::Disabled),
            },
            file_config,
            env_get,
        )
    }
}

/// CLI arguments for `locosub export`.
#[derive(Debug, Clone, Args)]
#[command(group(
    ArgGroup::new("selector")
        .args(["checkpoint", "target"])
        .required(true)
))]
pub struct ExportArgs {
    /// Input subtitle (.srt, .ssa, .ass) or supported video file.
    #[arg(value_name = "INPUT")]
    pub input: PathBuf,

    /// Path to an existing JSONL checkpoint file (mutually exclusive with --target).
    #[arg(long, value_name = "PATH", conflicts_with = "target")]
    pub checkpoint: Option<PathBuf>,

    /// Target language used to locate the default checkpoint file (mutually exclusive with --checkpoint).
    #[arg(short = 't', long, value_name = "LANG", conflicts_with = "checkpoint")]
    pub target: Option<String>,

    /// Path to TOML configuration file (overrides default ~/.config/locosub/config.toml).
    #[arg(long, value_name = "PATH")]
    pub config: Option<PathBuf>,

    /// Output artifact mode (default: replace).
    #[arg(long, value_enum)]
    pub output_mode: Option<CliOutputMode>,

    /// Output file path (replace file in `replace`/`both` modes, or bilingual file in `bilingual` mode).
    #[arg(short = 'o', long, value_name = "PATH")]
    pub output: Option<PathBuf>,

    /// Bilingual output file path (valid only with --output-mode both).
    #[arg(long, value_name = "PATH")]
    pub bilingual_output: Option<PathBuf>,

    /// Line order within bilingual cues (default: translated-first).
    #[arg(long, value_enum)]
    pub bilingual_order: Option<CliBilingualOrder>,

    /// Line break handling within each half of a bilingual cue (default: flatten).
    #[arg(long, value_enum)]
    pub bilingual_line_breaks: Option<CliBilingualLineBreaks>,
}

impl ExportArgs {
    /// Resolves pre-header `export` CLI arguments against `file_config`.
    ///
    /// # Errors
    /// Returns [`ConfigError`] on invalid extensions, selector conflicts, invalid
    /// `--bilingual-output` usage, or checkpoint path hazards.
    pub fn resolve(&self, file_config: &FileConfig) -> Result<ResolvedExport, ConfigError> {
        resolve_export(
            ExportOverrides {
                input_path: self.input.clone(),
                checkpoint: self.checkpoint.clone(),
                target: self.target.clone(),
                output_mode: self.output_mode.map(Into::into),
                output: self.output.clone(),
                bilingual_output: self.bilingual_output.clone(),
                bilingual_order: self.bilingual_order.map(Into::into),
                bilingual_line_breaks: self.bilingual_line_breaks.map(Into::into),
            },
            file_config,
        )
    }
}

/// CLI arguments for `locosub models`.
#[derive(Debug, Clone, Args)]
pub struct ModelsArgs {
    /// Local OpenAI-compatible server preset (default: strata).
    #[arg(long, value_enum)]
    pub preset: Option<CliPreset>,

    /// Override OpenAI-compatible /v1 base URL (required with --preset custom).
    #[arg(long, value_name = "URL")]
    pub base_url: Option<String>,

    /// Bearer API key for the LLM endpoint (also checks `LOCOSUB_API_KEY`).
    #[arg(
        long,
        value_name = "KEY",
        help = "Bearer API key for the LLM endpoint (also checks LOCOSUB_API_KEY)"
    )]
    pub api_key: Option<String>,

    /// Path to TOML configuration file (overrides default ~/.config/locosub/config.toml).
    #[arg(long, value_name = "PATH")]
    pub config: Option<PathBuf>,

    /// Request/stream idle timeout in seconds (default: 300; must be >= 1).
    #[arg(long, value_name = "SECS")]
    pub idle_timeout: Option<u64>,
}

impl ModelsArgs {
    /// Resolves `models` CLI arguments against `file_config`, `env_get`, and defaults.
    ///
    /// # Errors
    /// Returns [`ConfigError`] on invalid URL, missing `--base-url`, empty API key, or
    /// `idle_timeout == 0`.
    pub fn resolve(
        &self,
        file_config: &FileConfig,
        env_get: impl Fn(&str) -> Option<String>,
    ) -> Result<ResolvedModels, ConfigError> {
        resolve_models(
            &ModelsOverrides {
                preset: self.preset.map(Into::into),
                base_url: self.base_url.clone(),
                api_key: self.api_key.clone(),
                idle_timeout: self.idle_timeout,
            },
            file_config,
            env_get,
        )
    }
}

#[cfg(test)]
mod tests {
    use clap::CommandFactory;
    use tempfile::TempDir;

    use super::*;
    use crate::domain::{ApiKey, Preset};
    use crate::error::DomainError;

    fn no_env(_key: &str) -> Option<String> {
        None
    }

    #[test]
    fn parse_translate_flags_and_help_contract() {
        let cli = Cli::try_parse_from([
            "locosub",
            "translate",
            "ep01.ass",
            "-t",
            "Spanish",
            "-s",
            "Japanese",
            "--encoding",
            "shift_jis",
            "--preset",
            "ollama",
            "-m",
            "qwen3",
            "--thinking",
            "medium",
            "--temperature",
            "0.4",
            "--max-tokens",
            "1024",
            "--idle-timeout",
            "450",
            "--extra-body",
            r#"{"seed":123}"#,
            "--context",
            "Anime slice-of-life",
            "--batch-size",
            "15",
            "--prev-context",
            "5",
            "--lookahead",
            "3",
            "--gap-ms",
            "2000",
            "--output-mode",
            "both",
            "--bilingual-order",
            "original-first",
            "--bilingual-line-breaks",
            "preserve",
            "--skip-styles",
            "OP,ED",
            "--skip-styles",
            "Sign",
            "--no-resume",
            "--keep-checkpoint",
            "--no-guidance",
        ])
        .expect("valid translate args");

        let Command::Translate(args) = cli.command else {
            panic!("expected translate subcommand");
        };
        assert_eq!(args.input, PathBuf::from("ep01.ass"));
        assert_eq!(args.target.as_deref(), Some("Spanish"));
        assert_eq!(
            args.skip_styles.as_deref(),
            Some(&["OP".to_owned(), "ED".to_owned(), "Sign".to_owned()][..])
        );
        assert!(args.no_resume);
        assert!(args.keep_checkpoint);
        assert!(args.no_guidance);

        let dir = TempDir::new().expect("temp dir");
        let mut args_in_dir = (*args).clone();
        args_in_dir.input = dir.path().join("ep01.ass");
        let resolved = args_in_dir
            .resolve(&FileConfig::default(), no_env)
            .expect("resolve");
        assert_eq!(resolved.client_config.preset, Preset::Ollama);
        assert_eq!(resolved.retry_guidance, RetryGuidance::Disabled);
        let req = crate::config::finalize_translate_request(
            &resolved,
            &resolved.input_path,
            crate::domain::SubtitleFormat::Ass,
        )
        .expect("finalize");
        assert_eq!(req.skip_styles.as_slice(), &["ed", "op", "sign"]);
        assert_eq!(req.retry_guidance, RetryGuidance::Disabled);

        // Verify default preset help text, --format removal, --no-guidance, and --idle-timeout help text.
        let mut cmd = Cli::command();
        let translate_cmd = cmd
            .find_subcommand_mut("translate")
            .expect("translate subcommand");
        let help_text = translate_cmd.render_long_help().to_string();
        assert!(help_text.contains("(default: strata)"));
        assert!(!help_text.contains("(default: lmstudio)"));
        assert!(!help_text.contains("--format"));
        assert!(help_text.contains("--no-guidance"));
        assert!(help_text.contains("300"));
        assert!(help_text.contains("video"));
    }

    #[test]
    fn translate_and_export_accept_video_container_inputs() {
        let tr_cli = Cli::try_parse_from(["locosub", "translate", "My.Movie.mkv", "-t", "es"])
            .expect("translate video cli");
        let Command::Translate(tr_args) = tr_cli.command else {
            panic!("expected translate");
        };
        let resolved_tr = tr_args
            .resolve(&FileConfig::default(), no_env)
            .expect("resolve video translate");
        assert_eq!(
            resolved_tr.input_kind,
            crate::domain::InputKind::VideoContainer
        );

        let exp_cli = Cli::try_parse_from(["locosub", "export", "My.Movie.mp4", "-t", "es"])
            .expect("export video cli");
        let Command::Export(exp_args) = exp_cli.command else {
            panic!("expected export");
        };
        let resolved_exp = exp_args
            .resolve(&FileConfig::default())
            .expect("resolve video export");
        assert_eq!(
            resolved_exp.input_kind,
            crate::domain::InputKind::VideoContainer
        );
    }

    #[test]
    fn translate_defaults_to_strata_and_rejects_removed_format_flag() {
        let dir = TempDir::new().expect("temp dir");

        // Omitting --preset resolves to Preset::Strata by default.
        let default_cli =
            Cli::try_parse_from(["locosub", "translate", "ep01.ass", "-t", "Spanish"])
                .expect("translate defaults parse");
        let Command::Translate(default_args) = default_cli.command else {
            panic!("expected translate subcommand");
        };
        let mut default_args_in_dir = (*default_args).clone();
        default_args_in_dir.input = dir.path().join("ep01.ass");
        let resolved_default = default_args_in_dir
            .resolve(&FileConfig::default(), no_env)
            .expect("resolve default preset");
        assert_eq!(resolved_default.client_config.preset, Preset::Strata);
        assert_eq!(resolved_default.retry_guidance, RetryGuidance::Enabled);

        assert!(
            Cli::try_parse_from([
                "locosub",
                "translate",
                "ep01.ass",
                "-t",
                "Spanish",
                "--format",
                "lines",
            ])
            .is_err()
        );
        assert!(
            Cli::try_parse_from(["locosub", "export", "ep01.srt", "-t", "es", "--no-guidance"])
                .is_err()
        );
        assert!(Cli::try_parse_from(["locosub", "models", "--no-guidance"]).is_err());
    }

    #[test]
    fn context_and_context_file_are_mutually_exclusive() {
        let res = Cli::try_parse_from([
            "locosub",
            "translate",
            "ep01.srt",
            "-t",
            "es",
            "--context",
            "inline",
            "--context-file",
            "ctx.txt",
        ]);
        assert!(res.is_err());
    }

    #[test]
    fn export_requires_exactly_one_of_checkpoint_or_target() {
        // Neither -> error
        assert!(Cli::try_parse_from(["locosub", "export", "ep01.srt"]).is_err());

        // Both -> error
        assert!(
            Cli::try_parse_from([
                "locosub",
                "export",
                "ep01.srt",
                "--checkpoint",
                "cp.jsonl",
                "-t",
                "es",
            ])
            .is_err()
        );

        // Only --checkpoint -> ok
        let cp_cli = Cli::try_parse_from([
            "locosub",
            "export",
            "ep01.srt",
            "--checkpoint",
            "cp.jsonl",
            "--output-mode",
            "bilingual",
        ])
        .expect("export with --checkpoint");
        assert!(matches!(cp_cli.command, Command::Export(_)));

        // Only -t -> ok
        let target_cli = Cli::try_parse_from(["locosub", "export", "ep01.srt", "-t", "es"])
            .expect("export with -t");
        assert!(matches!(target_cli.command, Command::Export(_)));
    }

    #[test]
    fn models_subcommand_and_cli_validation_errors() {
        let mut cmd = Cli::command();
        let models_cmd = cmd
            .find_subcommand_mut("models")
            .expect("models subcommand");
        let models_help = models_cmd.render_long_help().to_string();
        assert!(models_help.contains("(default: strata)"));
        assert!(!models_help.contains("(default: lmstudio)"));

        let default_models_cli =
            Cli::try_parse_from(["locosub", "models"]).expect("default models cli");
        let Command::Models(default_models_args) = default_models_cli.command else {
            panic!("expected models");
        };
        let resolved_default_models = default_models_args
            .resolve(&FileConfig::default(), no_env)
            .expect("resolve default models");
        assert_eq!(resolved_default_models.client_config.preset, Preset::Strata);

        let models_cli = Cli::try_parse_from([
            "locosub",
            "models",
            "--preset",
            "custom",
            "--base-url",
            "http://127.0.0.1:8000/v1",
            "--api-key",
            "secret",
            "--idle-timeout",
            "120",
        ])
        .expect("models cli");
        let Command::Models(models_args) = models_cli.command else {
            panic!("expected models");
        };
        let resolved_models = models_args
            .resolve(&FileConfig::default(), no_env)
            .expect("resolve models");
        assert_eq!(
            resolved_models.client_config.preset.base_url().as_str(),
            "http://127.0.0.1:8000/v1/"
        );
        assert_eq!(
            resolved_models
                .client_config
                .api_key
                .as_ref()
                .map(ApiKey::expose),
            Some("secret")
        );

        // Negative and out-of-range temperatures parse through clap and fail domain validation
        for bad_temp in ["-0.01", "2.01", "NaN", "inf"] {
            let cli = Cli::try_parse_from([
                "locosub",
                "translate",
                "ep01.srt",
                "-t",
                "es",
                "--temperature",
                bad_temp,
            ])
            .expect("clap parses numeric temperature");
            let Command::Translate(args) = cli.command else {
                panic!("expected translate");
            };
            assert!(matches!(
                args.resolve(&FileConfig::default(), no_env),
                Err(ConfigError::Domain(DomainError::InvalidTemperature(_)))
            ));
        }

        // --idle-timeout 0, --batch-size 0, --preset custom without --base-url, --extra-body bad
        for (extra_args, expected_desc) in [
            (vec!["--idle-timeout", "0"], "idle_timeout 0"),
            (vec!["--batch-size", "0"], "batch_size 0"),
            (vec!["--preset", "custom"], "custom without base_url"),
            (vec!["--extra-body", "123"], "extra_body non-object"),
            (
                vec!["--extra-body", r#"{"model":"x"}"#],
                "extra_body reserved",
            ),
        ] {
            let mut cli_tokens = vec!["locosub", "translate", "ep01.srt", "-t", "es"];
            cli_tokens.extend(extra_args);
            let cli = Cli::try_parse_from(cli_tokens).expect("clap syntax valid");
            let Command::Translate(args) = cli.command else {
                panic!("expected translate");
            };
            assert!(
                args.resolve(&FileConfig::default(), no_env).is_err(),
                "expected failure for {expected_desc}"
            );
        }
    }
}
