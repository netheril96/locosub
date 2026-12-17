use std::io::IsTerminal as _;
use std::process::ExitCode;

use clap::Parser as _;
use indicatif::{ProgressBar, ProgressDrawTarget, ProgressStyle};
use tokio_util::sync::CancellationToken;
use tracing_subscriber::EnvFilter;

use locosub::checkpoint::ExportCheckpointData;
use locosub::cli::{Cli, Command};
use locosub::config::{
    default_config_path, finalize_export_request, finalize_translate_request, load_file_config,
};
use locosub::domain::{InputKind, MAX_INPUT_FILE_BYTES, Sha256Hex};
use locosub::error::{DomainError, LocoSubError, SubtitleError};
use locosub::llm::{LlmClient as _, OpenAiClient, StreamEvent};
use locosub::pipeline::{ProgressObserver, Runner, export_from_checkpoint};
use locosub::subtitle::read_bounded_bytes;

struct IndicatifObserver {
    bar: Option<ProgressBar>,
    completed_cues: usize,
    total_cues: usize,
    batch_index: usize,
    thinking_chars: usize,
    content_chars: usize,
}

impl IndicatifObserver {
    fn new() -> Self {
        Self {
            bar: None,
            completed_cues: 0,
            total_cues: 0,
            batch_index: 0,
            thinking_chars: 0,
            content_chars: 0,
        }
    }

    fn update_message(&self) {
        if let Some(bar) = &self.bar {
            bar.set_message(format!(
                "batch {} | think {}ch | out {}ch",
                self.batch_index, self.thinking_chars, self.content_chars
            ));
        }
    }

    fn finish(&mut self) {
        if let Some(bar) = self.bar.take() {
            bar.finish_and_clear();
        }
    }
}

impl ProgressObserver for IndicatifObserver {
    fn on_start(&mut self, total_cues: usize, resumed_cues: usize) {
        self.total_cues = total_cues;
        self.completed_cues = resumed_cues;

        let target = if std::io::stderr().is_terminal() {
            ProgressDrawTarget::stderr()
        } else {
            ProgressDrawTarget::hidden()
        };

        let bar = ProgressBar::with_draw_target(
            Some(u64::try_from(total_cues).unwrap_or(u64::MAX)),
            target,
        );
        let style = ProgressStyle::with_template(
            "{spinner:.green} [{elapsed_precise}] [{bar:32.cyan/blue}] {pos}/{len} cues ({eta}) {msg}",
        )
        .unwrap_or_else(|_| ProgressStyle::default_bar())
        .progress_chars("=>-");
        bar.set_style(style);
        bar.set_position(u64::try_from(resumed_cues).unwrap_or(u64::MAX));
        if resumed_cues > 0 {
            bar.set_message(format!("resumed {resumed_cues}/{total_cues}"));
        }
        self.bar = Some(bar);
    }

    fn on_batch_start(
        &mut self,
        _batch_cue_count: usize,
        completed_cues: usize,
        total_cues: usize,
    ) {
        self.batch_index += 1;
        self.completed_cues = completed_cues;
        self.total_cues = total_cues;
        self.update_message();
    }

    fn on_stream_event(&mut self, event: &StreamEvent) {
        match event {
            StreamEvent::ThinkingDelta(delta) => {
                self.thinking_chars += delta.chars().count();
            }
            StreamEvent::ContentDelta(delta) => {
                self.content_chars += delta.chars().count();
            }
        }
        self.update_message();
    }

    fn on_batch_done(
        &mut self,
        _newly_completed: usize,
        total_completed: usize,
        _total_cues: usize,
    ) {
        self.completed_cues = total_completed;
        if let Some(bar) = &self.bar {
            bar.set_position(u64::try_from(total_completed).unwrap_or(u64::MAX));
        }
        self.update_message();
    }

    fn on_warning(&mut self, message: &str) {
        if let Some(bar) = &self.bar
            && !bar.is_hidden()
        {
            bar.println(format!("warning: {message}"));
        } else {
            eprintln!("warning: {message}");
        }
    }
}

fn init_tracing() {
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("warn"));
    let _ = tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_writer(std::io::stderr)
        .with_target(false)
        .try_init();
}

fn format_output_paths(paths: &[std::path::PathBuf]) -> String {
    paths
        .iter()
        .map(|p| p.display().to_string())
        .collect::<Vec<_>>()
        .join(", ")
}

async fn run() -> Result<(), LocoSubError> {
    init_tracing();

    let cli = Cli::parse();
    let file_config =
        load_file_config(cli.command.config_path(), default_config_path().as_deref())?;

    let cancel = CancellationToken::new();
    let signal_cancel = cancel.clone();
    tokio::spawn(async move {
        if tokio::signal::ctrl_c().await.is_ok() {
            tracing::info!("received Ctrl+C; cancelling active operations");
            signal_cancel.cancel();
        }
    });

    match cli.command {
        Command::Translate(args) => {
            let resolved = args.resolve(&file_config, |key| std::env::var(key).ok())?;
            let format = match resolved.input_kind {
                InputKind::Subtitle(fmt) => fmt,
                InputKind::VideoContainer => {
                    return Err(SubtitleError::from(DomainError::UnsupportedExtension {
                        ext: resolved
                            .input_path
                            .extension()
                            .map(|e| e.to_string_lossy().into_owned()),
                    })
                    .into());
                }
            };
            let translate_req =
                finalize_translate_request(&resolved, &resolved.input_path, format)?;
            let client = OpenAiClient::new(resolved.client_config)?;
            let mut runner = Runner::new(client, IndicatifObserver::new());
            let result = runner.translate(&translate_req, cancel).await;
            runner.observer_mut().finish();
            let summary = result?;

            eprintln!(
                "translated {} cue(s) ({} resumed, {} new) with '{}' -> {}",
                summary.total_cues,
                summary.resumed_cues,
                summary.newly_translated_cues,
                summary.resolved_model,
                format_output_paths(&summary.output_paths),
            );
            if summary.checkpoint_kept {
                eprintln!(
                    "checkpoint kept at '{}'",
                    translate_req.checkpoint_path.display()
                );
            }
        }
        Command::Export(args) => {
            let resolved = args.resolve(&file_config)?;
            let format = match resolved.input_kind {
                InputKind::Subtitle(fmt) => fmt,
                InputKind::VideoContainer => {
                    return Err(SubtitleError::from(DomainError::UnsupportedExtension {
                        ext: resolved
                            .input_path
                            .extension()
                            .map(|e| e.to_string_lossy().into_owned()),
                    })
                    .into());
                }
            };
            let bytes = read_bounded_bytes(&resolved.input_path, MAX_INPUT_FILE_BYTES)?;
            let input_sha256 = Sha256Hex::sha256_bytes(&bytes);
            let cp_data = ExportCheckpointData::load(&resolved.checkpoint_path, &input_sha256)?;
            let export_req =
                finalize_export_request(&resolved, &resolved.input_path, format, &cp_data.target)?;

            let mut observer = IndicatifObserver::new();
            let result = export_from_checkpoint(&export_req, &mut observer);
            observer.finish();
            let summary = result?;

            eprintln!(
                "exported {} cue(s) ({}, target '{}') -> {}",
                summary.total_cues,
                summary.encoding,
                summary.target,
                format_output_paths(&summary.output_paths),
            );
        }
        Command::Models(args) => {
            let resolved = args.resolve(&file_config, |key| std::env::var(key).ok())?;
            let client = OpenAiClient::new(resolved.client_config)?;
            let models = client.list_models(&cancel).await?;

            if models.is_empty() {
                eprintln!("(no models loaded)");
            } else {
                for model in models {
                    println!("{model}");
                }
            }
        }
    }

    Ok(())
}

#[tokio::main]
async fn main() -> ExitCode {
    match run().await {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err}");
            let code = u8::try_from(err.exit_code()).unwrap_or(1);
            ExitCode::from(code)
        }
    }
}
