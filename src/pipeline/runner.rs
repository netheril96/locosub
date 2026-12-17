use std::collections::{HashMap, HashSet, VecDeque};
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::time::Duration;

use tokio_util::sync::CancellationToken;

use crate::checkpoint::{ExportCheckpointData, JsonlCheckpoint, RunFingerprint, write_atomic};
use crate::config::{ResolvedExport, ResolvedTranslate, finalize_translate_request};
use crate::domain::{
    BilingualConfig, CueIndex, ExtraBody, InputKind, MAX_INPUT_FILE_BYTES, MaxTokens, ModelId,
    OutputMode, RetryGuidance, Sha256Hex, SkipStyles, SourceLang, SubtitleFormat, TargetLang,
    Temperature, ThinkingMode,
};
use crate::error::{LlmError, PipelineError, SubtitleError};
use crate::llm::parse::{self, SalvageResult};
use crate::llm::{CompletionRequest, CompletionResponse, LlmClient};
use crate::media::{ExtractedSubtitle, SubtitleExtractor};
use crate::pipeline::ProgressObserver;
use crate::pipeline::chunker::{self, ChunkConfig};
use crate::pipeline::prompt::{self, PromptConfig};
use crate::subtitle::{
    RenderedDocument, SubtitleDocument, TranslatableCue, decode_subtitle_bytes, load_subtitle_file,
    read_bounded_bytes,
};

const MAX_RETRIES: u8 = 2;

/// Default delay before retrying transient LLM transport errors (`500ms`).
pub const DEFAULT_TRANSPORT_RETRY_BACKOFF: Duration = Duration::from_millis(500);

/// Typed output file destination(s) matching [`OutputMode`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OutputTargets {
    Replace(PathBuf),
    Bilingual {
        path: PathBuf,
        config: BilingualConfig,
    },
    Both {
        replace: PathBuf,
        bilingual: PathBuf,
        config: BilingualConfig,
    },
}

impl OutputTargets {
    /// Returns the corresponding [`OutputMode`] for rendering.
    #[must_use]
    pub const fn output_mode(&self) -> OutputMode {
        match self {
            Self::Replace(_) => OutputMode::Replace,
            Self::Bilingual { config, .. } => OutputMode::Bilingual(*config),
            Self::Both { config, .. } => OutputMode::Both(*config),
        }
    }

    fn write_rendered(
        &self,
        rendered: &RenderedDocument,
        format: SubtitleFormat,
    ) -> Result<Vec<PathBuf>, SubtitleError> {
        match (self, rendered) {
            (Self::Replace(path), RenderedDocument::Replace(text))
            | (Self::Bilingual { path, .. }, RenderedDocument::Bilingual(text)) => {
                write_atomic(path, text.as_bytes())?;
                Ok(vec![path.clone()])
            }
            (
                Self::Both {
                    replace, bilingual, ..
                },
                RenderedDocument::Both {
                    replace: replace_text,
                    bilingual: bilingual_text,
                },
            ) => {
                write_atomic(replace, replace_text.as_bytes())?;
                write_atomic(bilingual, bilingual_text.as_bytes())?;
                Ok(vec![replace.clone(), bilingual.clone()])
            }
            _ => Err(SubtitleError::Serialize {
                format,
                reason: "rendered output variant does not match output targets".to_owned(),
            }),
        }
    }
}

/// Strongly typed parameters for running a full translation pipeline.
#[derive(Debug, Clone, PartialEq)]
pub struct TranslateRequest {
    pub input_path: PathBuf,
    pub explicit_encoding: Option<String>,
    pub checkpoint_path: PathBuf,
    pub no_resume: bool,
    pub keep_checkpoint: bool,
    pub retry_guidance: RetryGuidance,
    pub output_targets: OutputTargets,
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

/// Summary of a completed translation pipeline run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TranslateSummary {
    pub total_cues: usize,
    pub resumed_cues: usize,
    pub newly_translated_cues: usize,
    pub resolved_model: ModelId,
    pub output_paths: Vec<PathBuf>,
    pub checkpoint_kept: bool,
}

/// Parameters for exporting subtitle files directly from a completed checkpoint.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExportRequest {
    pub input_path: PathBuf,
    pub checkpoint_path: PathBuf,
    pub output_targets: OutputTargets,
}

/// Summary of a checkpoint export run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExportSummary {
    pub total_cues: usize,
    pub target: TargetLang,
    pub encoding: String,
    pub output_paths: Vec<PathBuf>,
}

/// Prepared subtitle input for `locosub export`, holding any extracted temporary file alive.
#[derive(Debug)]
pub struct PreparedExportInput {
    pub subtitle_path: PathBuf,
    pub format: SubtitleFormat,
    pub extracted: Option<ExtractedSubtitle>,
}

async fn prepare_effective_subtitle(
    input_path: &Path,
    input_kind: InputKind,
    extractor: &impl SubtitleExtractor,
    cancel: &CancellationToken,
) -> Result<(PathBuf, SubtitleFormat, Option<ExtractedSubtitle>), PipelineError> {
    match input_kind {
        InputKind::Subtitle(fmt) => Ok((input_path.to_path_buf(), fmt, None)),
        InputKind::VideoContainer => {
            let extracted = extractor.extract_first_subtitle(input_path, cancel).await?;
            let subtitle_path = extracted.path().to_path_buf();
            let format = extracted.format;
            Ok((subtitle_path, format, Some(extracted)))
        }
    }
}

/// Prepares a [`TranslateRequest`] from Stage-1 `resolved` config, extracting the first
/// subtitle stream via `extractor` when `resolved.input_kind` is a video container.
///
/// # Errors
/// Returns [`PipelineError`] if media extraction fails, is cancelled, or Stage-2 output
/// finalization detects a collision or missing parent directory.
pub async fn prepare_translate_request(
    resolved: &ResolvedTranslate,
    extractor: &impl SubtitleExtractor,
    cancel: &CancellationToken,
) -> Result<(TranslateRequest, Option<ExtractedSubtitle>), PipelineError> {
    let (effective_path, format, extracted) =
        prepare_effective_subtitle(&resolved.input_path, resolved.input_kind, extractor, cancel)
            .await?;
    let req = finalize_translate_request(resolved, &effective_path, format)?;
    Ok((req, extracted))
}

/// Prepares subtitle input path and format for `locosub export`, extracting the first
/// subtitle stream via `extractor` when `resolved.input_kind` is a video container.
///
/// # Errors
/// Returns [`PipelineError`] if media extraction fails or is cancelled.
pub async fn prepare_export_input(
    resolved: &ResolvedExport,
    extractor: &impl SubtitleExtractor,
    cancel: &CancellationToken,
) -> Result<PreparedExportInput, PipelineError> {
    let (subtitle_path, format, extracted) =
        prepare_effective_subtitle(&resolved.input_path, resolved.input_kind, extractor, cancel)
            .await?;
    Ok(PreparedExportInput {
        subtitle_path,
        format,
        extracted,
    })
}

#[derive(Debug, Clone)]
struct WorkItem {
    span: Range<usize>,
    retries_left: u8,
}

struct SessionState {
    active_thinking: ThinkingMode,
    system_prompt: String,
    first_request_settled: bool,
}

/// Sequential translation pipeline runner orchestrating chunking, capability negotiation,
/// checkpointing, partial salvage, retries, bisection, and atomic output rendering.
pub struct Runner<C: LlmClient, O: ProgressObserver> {
    client: C,
    observer: O,
}

impl<C: LlmClient, O: ProgressObserver + Send> Runner<C, O> {
    #[must_use]
    pub const fn new(client: C, observer: O) -> Self {
        Self { client, observer }
    }

    #[must_use]
    pub const fn client(&self) -> &C {
        &self.client
    }

    #[must_use]
    pub const fn observer(&self) -> &O {
        &self.observer
    }

    #[must_use]
    pub const fn observer_mut(&mut self) -> &mut O {
        &mut self.observer
    }

    #[must_use]
    pub fn into_parts(self) -> (C, O) {
        (self.client, self.observer)
    }

    /// Executes the full translation pipeline for `req`, honoring `cancel` immediately.
    ///
    /// # Errors
    /// Returns [`PipelineError`] on cancellation (`Interrupted`), subtitle/checkpoint errors,
    /// ambiguous or missing auto-detected models, fatal LLM errors, or unrecoverable cues.
    pub async fn translate(
        &mut self,
        req: &TranslateRequest,
        cancel: CancellationToken,
    ) -> Result<TranslateSummary, PipelineError> {
        ensure_not_cancelled(&cancel)?;

        let loaded = load_subtitle_file(&req.input_path, req.explicit_encoding.as_deref())?;
        let translatable_cues = loaded
            .document
            .extract_translatable_cues(&req.skip_styles)?;
        let resolved_model = self.resolve_model(req.model.as_ref(), &cancel).await?;

        let trimmed_context = req.user_context.as_deref().map_or("", str::trim);
        let context_sha256 = Sha256Hex::sha256_bytes(trimmed_context.as_bytes());
        let fingerprint = RunFingerprint {
            input_sha256: loaded.input_sha256,
            encoding: loaded.encoding.clone(),
            target: req.target.clone(),
            source: req.source.clone(),
            model: resolved_model.clone(),
            context_sha256,
            skip_styles: req.skip_styles.clone(),
        };

        let loaded_cp = JsonlCheckpoint::open_or_create_resume(
            &req.checkpoint_path,
            &fingerprint,
            &translatable_cues,
            loaded.document.cue_count(),
            req.no_resume,
        )?;
        for warning in &loaded_cp.warnings {
            self.observer.on_warning(warning);
        }

        let mut checkpoint = loaded_cp.checkpoint;
        let mut translations = loaded_cp.translations;
        let resumed_cues = translations.len();
        let mut completed_indices: HashSet<CueIndex> = translations.keys().copied().collect();

        self.observer
            .on_start(translatable_cues.len(), resumed_cues);

        let prompt_config = PromptConfig {
            target: req.target.clone(),
            source: req.source.clone(),
            user_context: req.user_context.clone(),
            prev_context_count: req.prev_context_count,
            lookahead_count: req.lookahead_count,
        };

        let mut work_queue: VecDeque<WorkItem> =
            chunker::plan_batches(&translatable_cues, &completed_indices, req.chunk_config)
                .into_iter()
                .map(|span| WorkItem {
                    span,
                    retries_left: MAX_RETRIES,
                })
                .collect();

        let mut session = init_session(req, &prompt_config);

        self.process_work_queue(
            req,
            &resolved_model,
            loaded.format,
            &translatable_cues,
            &prompt_config,
            &mut session,
            &mut checkpoint,
            &mut translations,
            &mut completed_indices,
            &mut work_queue,
            &cancel,
        )
        .await?;

        let rendered = loaded.document.render_document(
            &translatable_cues,
            &translations,
            req.output_targets.output_mode(),
        )?;
        for warning in &rendered.warnings {
            self.observer.on_warning(warning);
        }

        let output_paths = req
            .output_targets
            .write_rendered(&rendered.document, loaded.format)?;

        if !req.keep_checkpoint {
            checkpoint.remove()?;
        }

        let total_cues = translatable_cues.len();
        Ok(TranslateSummary {
            total_cues,
            resumed_cues,
            newly_translated_cues: total_cues.saturating_sub(resumed_cues),
            resolved_model,
            output_paths,
            checkpoint_kept: req.keep_checkpoint,
        })
    }

    async fn resolve_model(
        &self,
        explicit: Option<&ModelId>,
        cancel: &CancellationToken,
    ) -> Result<ModelId, PipelineError> {
        if let Some(model) = explicit {
            return Ok(model.clone());
        }

        let models = self
            .client
            .list_models(cancel)
            .await
            .map_err(map_llm_error)?;

        match models.len() {
            0 => Err(PipelineError::NoModelsLoaded),
            1 => Ok(models.into_iter().next().expect("len == 1")),
            _ => Err(PipelineError::AmbiguousModels(
                models.into_iter().map(|m| m.as_str().to_owned()).collect(),
            )),
        }
    }

    #[allow(clippy::too_many_arguments)]
    async fn process_work_queue(
        &mut self,
        req: &TranslateRequest,
        model: &ModelId,
        format: SubtitleFormat,
        cues: &[TranslatableCue],
        prompt_config: &PromptConfig,
        session: &mut SessionState,
        checkpoint: &mut JsonlCheckpoint,
        translations: &mut HashMap<CueIndex, String>,
        completed_indices: &mut HashSet<CueIndex>,
        work_queue: &mut VecDeque<WorkItem>,
        cancel: &CancellationToken,
    ) -> Result<(), PipelineError> {
        while let Some(item) = work_queue.pop_front() {
            ensure_not_cancelled(cancel)?;

            let user_prompt = prompt::build_user_prompt(
                cues,
                item.span.clone(),
                translations,
                prompt_config,
                format,
                &[],
            );
            let completion_req = CompletionRequest {
                model: model.clone(),
                messages: prompt::build_messages(&session.system_prompt, user_prompt),
                temperature: req.temperature,
                max_tokens: req.max_tokens,
                thinking: session.active_thinking,
                extra_body: req.extra_body.clone(),
            };

            self.observer
                .on_batch_start(item.span.len(), translations.len(), cues.len());

            let observer = &mut self.observer;
            let response = match self
                .client
                .stream_completion(&completion_req, cancel, |ev| observer.on_stream_event(&ev))
                .await
            {
                Ok(resp) => {
                    session.first_request_settled = true;
                    resp
                }
                Err(err) => {
                    if !session.first_request_settled
                        && matches!(
                            err,
                            LlmError::HttpRejected {
                                status: 400 | 422,
                                ..
                            }
                        )
                        && try_capability_fallback(session, &mut self.observer)
                    {
                        work_queue.push_front(item);
                        continue;
                    }

                    self.handle_llm_error(
                        err,
                        item,
                        cues,
                        work_queue,
                        req.transport_retry_backoff,
                        cancel,
                    )
                    .await?;
                    continue;
                }
            };

            self.handle_response(
                &response,
                item,
                format,
                cues,
                checkpoint,
                translations,
                completed_indices,
                work_queue,
            )?;
        }

        Ok(())
    }

    async fn handle_llm_error(
        &mut self,
        err: LlmError,
        item: WorkItem,
        cues: &[TranslatableCue],
        work_queue: &mut VecDeque<WorkItem>,
        backoff: Duration,
        cancel: &CancellationToken,
    ) -> Result<(), PipelineError> {
        match err {
            LlmError::Cancelled => Err(PipelineError::Interrupted),
            LlmError::IdleTimeout(_)
            | LlmError::IncompleteStream
            | LlmError::Network(_)
            | LlmError::HttpRateLimited { .. }
            | LlmError::HttpServer { .. } => {
                if item.retries_left > 0 {
                    self.observer.on_warning(&format!(
                        "transient LLM transport error ({err}); retrying ({} attempt(s) left)",
                        item.retries_left
                    ));
                    if !backoff.is_zero() {
                        tokio::select! {
                            biased;
                            () = cancel.cancelled() => return Err(PipelineError::Interrupted),
                            () = tokio::time::sleep(backoff) => {}
                        }
                    }
                    work_queue.push_front(WorkItem {
                        span: item.span,
                        retries_left: item.retries_left - 1,
                    });
                    Ok(())
                } else {
                    Err(PipelineError::Llm(err))
                }
            }
            LlmError::TruncatedThinking
            | LlmError::TruncatedOutput
            | LlmError::ResponseSizeExceeded { .. }
            | LlmError::LineSizeExceeded { .. } => {
                self.bisect_or_retry_singleton(item, cues, work_queue, &err.to_string())
            }
            LlmError::ParseError(reason)
            | LlmError::LineFormatError(reason)
            | LlmError::EmptyOrUnclosedThinking(reason)
            | LlmError::IdShiftOrDuplicate(reason) => {
                self.retry_or_bisect_batch(item, cues, work_queue, &reason)
            }
            LlmError::HttpUnauthorized { .. }
            | LlmError::HttpNotFound { .. }
            | LlmError::HttpRejected { .. } => Err(PipelineError::Llm(err)),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn handle_response(
        &mut self,
        response: &CompletionResponse,
        item: WorkItem,
        format: SubtitleFormat,
        cues: &[TranslatableCue],
        checkpoint: &mut JsonlCheckpoint,
        translations: &mut HashMap<CueIndex, String>,
        completed_indices: &mut HashSet<CueIndex>,
        work_queue: &mut VecDeque<WorkItem>,
    ) -> Result<(), PipelineError> {
        let payload = match parse::extract_answer_payload(response) {
            Ok(payload) => payload,
            Err(err @ (LlmError::TruncatedThinking | LlmError::TruncatedOutput)) => {
                return self.bisect_or_retry_singleton(item, cues, work_queue, &err.to_string());
            }
            Err(err) => {
                return self.retry_or_bisect_batch(item, cues, work_queue, &err.to_string());
            }
        };

        let parsed_items = match parse::parse_batch_items(&payload) {
            Ok(items) => items,
            Err(err) => {
                return self.retry_or_bisect_batch(item, cues, work_queue, &err.to_string());
            }
        };

        let batch_refs: Vec<&TranslatableCue> = cues[item.span.clone()].iter().collect();
        let salvage = match parse::validate_and_salvage(&batch_refs, parsed_items, format) {
            Ok(salvage) => salvage,
            Err(err) => {
                return self.retry_or_bisect_batch(item, cues, work_queue, &err.to_string());
            }
        };

        if salvage.valid.is_empty() {
            let reason = summarize_failure(&salvage);
            return self.retry_or_bisect_batch(item, cues, work_queue, &reason);
        }

        persist_and_enqueue_remaining(
            salvage,
            item.span,
            cues,
            checkpoint,
            translations,
            completed_indices,
            work_queue,
            &mut self.observer,
        )
    }

    fn bisect_or_retry_singleton(
        &mut self,
        item: WorkItem,
        cues: &[TranslatableCue],
        work_queue: &mut VecDeque<WorkItem>,
        reason: &str,
    ) -> Result<(), PipelineError> {
        if item.span.len() > 1 {
            self.observer.on_warning(&format!(
                "splitting batch of {} cues after {reason}",
                item.span.len()
            ));
            enqueue_bisect(item.span, work_queue);
            return Ok(());
        }

        if item.retries_left > 0 {
            self.observer.on_warning(&format!(
                "retrying cue {} after {reason} ({} attempt(s) left)",
                cues[item.span.start].prompt_id, item.retries_left
            ));
            work_queue.push_front(WorkItem {
                span: item.span,
                retries_left: item.retries_left - 1,
            });
            return Ok(());
        }

        Err(PipelineError::UnrecoverableCue {
            prompt_id: cues[item.span.start].prompt_id,
            reason: reason.to_owned(),
        })
    }

    fn retry_or_bisect_batch(
        &mut self,
        item: WorkItem,
        cues: &[TranslatableCue],
        work_queue: &mut VecDeque<WorkItem>,
        reason: &str,
    ) -> Result<(), PipelineError> {
        if item.retries_left > 0 {
            self.observer.on_warning(&format!(
                "retrying batch of {} cue(s) after {reason} ({} attempt(s) left)",
                item.span.len(),
                item.retries_left
            ));
            work_queue.push_front(WorkItem {
                span: item.span,
                retries_left: item.retries_left - 1,
            });
            return Ok(());
        }

        if item.span.len() > 1 {
            self.observer.on_warning(&format!(
                "bisecting batch of {} cues after exhausting retries ({reason})",
                item.span.len()
            ));
            enqueue_bisect(item.span, work_queue);
            return Ok(());
        }

        Err(PipelineError::UnrecoverableCue {
            prompt_id: cues[item.span.start].prompt_id,
            reason: reason.to_owned(),
        })
    }
}

/// Exports subtitle output file(s) directly from a completed checkpoint with zero LLM calls.
///
/// # Errors
/// Returns [`PipelineError`] if input loading/decoding/parsing fails, the checkpoint is
/// missing, corrupt, mismatched, or incomplete, or atomic output writing fails.
pub fn export_from_checkpoint(
    req: &ExportRequest,
    observer: &mut impl ProgressObserver,
) -> Result<ExportSummary, PipelineError> {
    let format =
        SubtitleFormat::from_path_extension(&req.input_path).map_err(SubtitleError::from)?;
    let bytes = read_bounded_bytes(&req.input_path, MAX_INPUT_FILE_BYTES)?;
    let input_sha256 = Sha256Hex::sha256_bytes(&bytes);

    let checkpoint_data = ExportCheckpointData::load(&req.checkpoint_path, &input_sha256)?;
    let target = checkpoint_data.target.clone();
    let encoding = checkpoint_data.encoding.clone();

    let decoded = decode_subtitle_bytes(&bytes, Some(&encoding))?;
    let document = SubtitleDocument::parse(&decoded.text, format)?;
    let translatable_cues = document.extract_translatable_cues(&checkpoint_data.skip_styles)?;
    let total_cues = translatable_cues.len();

    let translations =
        checkpoint_data.into_verified_translations(&translatable_cues, document.cue_count())?;

    observer.on_start(total_cues, total_cues);

    let rendered = document.render_document(
        &translatable_cues,
        &translations,
        req.output_targets.output_mode(),
    )?;
    for warning in &rendered.warnings {
        observer.on_warning(warning);
    }

    let output_paths = req
        .output_targets
        .write_rendered(&rendered.document, format)?;

    Ok(ExportSummary {
        total_cues,
        target,
        encoding,
        output_paths,
    })
}

fn init_session(req: &TranslateRequest, prompt_config: &PromptConfig) -> SessionState {
    let active_thinking = req.thinking_mode;
    let system_prompt = prompt::build_system_prompt(prompt_config);

    SessionState {
        active_thinking,
        system_prompt,
        first_request_settled: false,
    }
}

fn try_capability_fallback(
    session: &mut SessionState,
    observer: &mut impl ProgressObserver,
) -> bool {
    if session.active_thinking != ThinkingMode::Default {
        observer.on_warning(
            "endpoint rejected thinking parameters (HTTP 400/422); disabling thinking for this session",
        );
        session.active_thinking = ThinkingMode::Default;
        return true;
    }

    false
}

#[allow(clippy::too_many_arguments)]
fn persist_and_enqueue_remaining(
    salvage: SalvageResult,
    span: Range<usize>,
    cues: &[TranslatableCue],
    checkpoint: &mut JsonlCheckpoint,
    translations: &mut HashMap<CueIndex, String>,
    completed_indices: &mut HashSet<CueIndex>,
    work_queue: &mut VecDeque<WorkItem>,
    observer: &mut impl ProgressObserver,
) -> Result<(), PipelineError> {
    let span_hashes: HashMap<CueIndex, &Sha256Hex> = cues[span.clone()]
        .iter()
        .map(|c| (c.cue_index, &c.raw_sha256))
        .collect();

    let entries: Vec<(CueIndex, &Sha256Hex, &str)> = salvage
        .valid
        .iter()
        .map(|v| {
            let sha = span_hashes
                .get(&v.cue_index)
                .copied()
                .expect("validated cue belongs to span");
            (v.cue_index, sha, v.restored_text.as_str())
        })
        .collect();

    checkpoint.append_cues(&entries)?;

    let newly_completed = salvage.valid.len();
    for valid in salvage.valid {
        completed_indices.insert(valid.cue_index);
        translations.insert(valid.cue_index, valid.restored_text);
    }

    observer.on_batch_done(newly_completed, translations.len(), cues.len());

    if !salvage.failed_ids.is_empty() {
        observer.on_warning(&format!(
            "partially salvaged {newly_completed} cue(s); {} cue(s) failed validation and will be retried",
            salvage.failed_ids.len()
        ));
        let subspans = chunker::contiguous_subspans(span, completed_indices, cues);
        for subspan in subspans.into_iter().rev() {
            work_queue.push_front(WorkItem {
                span: subspan,
                retries_left: MAX_RETRIES,
            });
        }
    }

    Ok(())
}

fn enqueue_bisect(span: Range<usize>, work_queue: &mut VecDeque<WorkItem>) {
    let mid = span.start + span.len() / 2;
    work_queue.push_front(WorkItem {
        span: mid..span.end,
        retries_left: MAX_RETRIES,
    });
    work_queue.push_front(WorkItem {
        span: span.start..mid,
        retries_left: MAX_RETRIES,
    });
}

fn summarize_failure(salvage: &SalvageResult) -> String {
    salvage.failure_reasons.first().map_or_else(
        || "no valid cues returned".to_owned(),
        |f| format!("cue {}: {}", f.prompt_id, f.reason),
    )
}

fn ensure_not_cancelled(cancel: &CancellationToken) -> Result<(), PipelineError> {
    if cancel.is_cancelled() {
        Err(PipelineError::Interrupted)
    } else {
        Ok(())
    }
}

fn map_llm_error(err: LlmError) -> PipelineError {
    match err {
        LlmError::Cancelled => PipelineError::Interrupted,
        other => PipelineError::Llm(other),
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use super::*;
    use crate::domain::{BilingualLineBreaks, BilingualOrder, PromptId};
    use crate::error::CheckpointError;
    use crate::llm::{ChatRole, FinishReason, StreamEvent};
    use crate::pipeline::NoopProgressObserver;

    type CompletionHandler = Box<
        dyn FnMut(
                &CompletionRequest,
                &mut dyn FnMut(StreamEvent),
            ) -> Result<CompletionResponse, LlmError>
            + Send,
    >;

    struct FakeState {
        models_result: Option<Result<Vec<ModelId>, LlmError>>,
        list_models_calls: usize,
        recorded_requests: Vec<CompletionRequest>,
        handlers: VecDeque<CompletionHandler>,
    }

    struct FakeLlmClient {
        state: Mutex<FakeState>,
    }

    impl FakeLlmClient {
        fn with_responses(
            responses: impl IntoIterator<Item = Result<CompletionResponse, LlmError>>,
        ) -> Self {
            let handlers = responses
                .into_iter()
                .map(|res| {
                    let mut opt = Some(res);
                    Box::new(
                        move |_req: &CompletionRequest, _on_ev: &mut dyn FnMut(StreamEvent)| {
                            opt.take().expect("handler invoked once")
                        },
                    ) as CompletionHandler
                })
                .collect();
            Self {
                state: Mutex::new(FakeState {
                    models_result: Some(Ok(vec![ModelId::new("test-model").expect("model")])),
                    list_models_calls: 0,
                    recorded_requests: Vec::new(),
                    handlers,
                }),
            }
        }

        fn with_handlers(handlers: Vec<CompletionHandler>) -> Self {
            Self {
                state: Mutex::new(FakeState {
                    models_result: Some(Ok(vec![ModelId::new("test-model").expect("model")])),
                    list_models_calls: 0,
                    recorded_requests: Vec::new(),
                    handlers: handlers.into_iter().collect(),
                }),
            }
        }

        fn with_models(models_result: Result<Vec<ModelId>, LlmError>) -> Self {
            Self {
                state: Mutex::new(FakeState {
                    models_result: Some(models_result),
                    list_models_calls: 0,
                    recorded_requests: Vec::new(),
                    handlers: VecDeque::new(),
                }),
            }
        }

        fn recorded_requests(&self) -> Vec<CompletionRequest> {
            self.state.lock().expect("lock").recorded_requests.clone()
        }
    }

    impl LlmClient for FakeLlmClient {
        fn list_models(
            &self,
            cancel: &CancellationToken,
        ) -> impl std::future::Future<Output = Result<Vec<ModelId>, LlmError>> + Send {
            if cancel.is_cancelled() {
                return std::future::ready(Err(LlmError::Cancelled));
            }
            let mut guard = self.state.lock().expect("lock");
            guard.list_models_calls += 1;
            std::future::ready(
                guard
                    .models_result
                    .take()
                    .expect("list_models called unexpectedly more than once"),
            )
        }

        fn stream_completion<F>(
            &self,
            req: &CompletionRequest,
            cancel: &CancellationToken,
            mut on_event: F,
        ) -> impl std::future::Future<Output = Result<CompletionResponse, LlmError>> + Send
        where
            F: FnMut(StreamEvent) + Send,
        {
            if cancel.is_cancelled() {
                return std::future::ready(Err(LlmError::Cancelled));
            }
            let mut handler = {
                let mut guard = self.state.lock().expect("lock");
                guard.recorded_requests.push(req.clone());
                guard
                    .handlers
                    .pop_front()
                    .expect("fake client ran out of scripted responses")
            };
            std::future::ready(handler(req, &mut on_event))
        }
    }

    #[derive(Default)]
    struct RecordingObserver {
        started: Option<(usize, usize)>,
        batch_starts: Vec<(usize, usize, usize)>,
        stream_events: Vec<StreamEvent>,
        batch_dones: Vec<(usize, usize, usize)>,
        warnings: Vec<String>,
    }

    impl ProgressObserver for RecordingObserver {
        fn on_start(&mut self, total_cues: usize, resumed_cues: usize) {
            self.started = Some((total_cues, resumed_cues));
        }

        fn on_batch_start(
            &mut self,
            batch_cue_count: usize,
            completed_cues: usize,
            total_cues: usize,
        ) {
            self.batch_starts
                .push((batch_cue_count, completed_cues, total_cues));
        }

        fn on_stream_event(&mut self, event: &StreamEvent) {
            self.stream_events.push(event.clone());
        }

        fn on_batch_done(
            &mut self,
            newly_completed: usize,
            total_completed: usize,
            total_cues: usize,
        ) {
            self.batch_dones
                .push((newly_completed, total_completed, total_cues));
        }

        fn on_warning(&mut self, message: &str) {
            self.warnings.push(message.to_owned());
        }
    }

    fn ok_completion(content: &str) -> CompletionResponse {
        CompletionResponse {
            content: content.to_owned(),
            reasoning: String::new(),
            finish_reason: Some(FinishReason::Stop),
            saw_done: true,
        }
    }

    fn base_translate_req(
        dir: &std::path::Path,
        input_name: &str,
        output_targets: OutputTargets,
    ) -> TranslateRequest {
        TranslateRequest {
            input_path: dir.join(input_name),
            explicit_encoding: None,
            checkpoint_path: dir.join("run.locosub.jsonl"),
            no_resume: false,
            keep_checkpoint: false,
            retry_guidance: RetryGuidance::default(),
            output_targets,
            model: Some(ModelId::new("local-model").expect("model")),
            target: TargetLang::new("Spanish").expect("target"),
            source: Some(SourceLang::new("English").expect("source")),
            user_context: None,
            skip_styles: SkipStyles::default(),
            chunk_config: ChunkConfig::default(),
            prev_context_count: 6,
            lookahead_count: 4,
            thinking_mode: ThinkingMode::Default,
            temperature: Temperature::default(),
            max_tokens: None,
            extra_body: None,
            transport_retry_backoff: Duration::ZERO,
        }
    }

    fn user_message(req: &CompletionRequest) -> &str {
        req.messages
            .iter()
            .find(|m| m.role == ChatRole::User)
            .map(|m| m.content.as_str())
            .expect("user message")
    }

    fn system_message(req: &CompletionRequest) -> &str {
        req.messages
            .iter()
            .find(|m| m.role == ChatRole::System)
            .map(|m| m.content.as_str())
            .expect("system message")
    }

    #[tokio::test]
    async fn full_srt_and_ass_translation_modes_and_checkpoint_retention() {
        let dir = tempfile::tempdir().expect("tempdir");
        let srt = "\
1
00:00:01,000 --> 00:00:02,000
<i>Hello</i> world

2
00:00:02,500 --> 00:00:04,000
Second line
";
        std::fs::write(dir.path().join("input.srt"), srt).expect("write srt");

        let replace_out = dir.path().join("out.es.srt");
        let bi_out = dir.path().join("out.es.bi.srt");
        let mut req = base_translate_req(
            dir.path(),
            "input.srt",
            OutputTargets::Both {
                replace: replace_out.clone(),
                bilingual: bi_out.clone(),
                config: BilingualConfig {
                    order: BilingualOrder::TranslatedFirst,
                    line_breaks: BilingualLineBreaks::Flatten,
                },
            },
        );
        req.keep_checkpoint = false;

        let handler: CompletionHandler = Box::new(|_req, on_ev| {
            on_ev(StreamEvent::ThinkingDelta("thinking".to_owned()));
            on_ev(StreamEvent::ContentDelta("content".to_owned()));
            Ok(ok_completion("[1] <t0>Hola<t1> mundo\n[2] Segunda línea"))
        });
        let client = FakeLlmClient::with_handlers(vec![handler]);
        let mut runner = Runner::new(client, RecordingObserver::default());

        let summary = runner
            .translate(&req, CancellationToken::new())
            .await
            .expect("translate");
        assert_eq!(summary.total_cues, 2);
        assert_eq!(summary.resumed_cues, 0);
        assert_eq!(summary.newly_translated_cues, 2);
        assert!(!summary.checkpoint_kept);
        assert!(!req.checkpoint_path.exists());
        assert_eq!(
            summary.output_paths,
            vec![replace_out.clone(), bi_out.clone()]
        );

        let replace_text = std::fs::read_to_string(&replace_out).expect("read replace");
        let bi_text = std::fs::read_to_string(&bi_out).expect("read bilingual");
        assert!(replace_text.contains("<i>Hola</i> mundo"));
        assert!(replace_text.contains("Segunda línea"));
        assert!(bi_text.contains("<i>Hola</i> mundo\n<i>Hello</i> world"));

        let observer = runner.observer();
        assert_eq!(observer.started, Some((2, 0)));
        assert_eq!(observer.batch_starts, vec![(2, 0, 2)]);
        assert_eq!(observer.batch_dones, vec![(2, 2, 2)]);
        assert_eq!(observer.stream_events.len(), 2);

        // ASS bilingual test with keep_checkpoint = true and preserved header/leading tags/drawing.
        let ass = "\
[Script Info]
ScriptType: v4.00+

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
Comment: 0,0:00:00.00,0:00:00.50,Default,,0,0,0,,Keep note
Dialogue: 0,0:00:01.00,0:00:02.00,Default,Alice,0,0,0,,{\\an8}One
Dialogue: 0,0:00:02.50,0:00:03.50,Default,,0,0,0,,{\\p1}m 0 0 l 10 10
";
        std::fs::write(dir.path().join("input.ass"), ass).expect("write ass");
        let ass_out = dir.path().join("out.es.bi.ass");
        let mut ass_req = base_translate_req(
            dir.path(),
            "input.ass",
            OutputTargets::Bilingual {
                path: ass_out.clone(),
                config: BilingualConfig::default(),
            },
        );
        ass_req.checkpoint_path = dir.path().join("ass.locosub.jsonl");
        ass_req.keep_checkpoint = true;

        let ass_client = FakeLlmClient::with_responses([Ok(ok_completion("[1] Uno"))]);
        let mut ass_runner = Runner::new(ass_client, NoopProgressObserver);
        let ass_summary = ass_runner
            .translate(&ass_req, CancellationToken::new())
            .await
            .expect("ass translate");
        assert!(ass_summary.checkpoint_kept);
        assert!(ass_req.checkpoint_path.exists());

        let ass_text = std::fs::read_to_string(&ass_out).expect("read ass out");
        assert!(ass_text.contains("Keep note"));
        assert!(ass_text.contains("{\\p1}m 0 0 l 10 10"));
        assert!(ass_text.contains("{\\an8}Uno\\NOne"));
    }

    #[tokio::test]
    async fn auto_model_detection_succeeds_on_one_and_fails_on_zero_or_multiple() {
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(
            dir.path().join("in.srt"),
            "1\n00:00:01,000 --> 00:00:02,000\nHi\n",
        )
        .expect("write");

        let mut req = base_translate_req(
            dir.path(),
            "in.srt",
            OutputTargets::Replace(dir.path().join("out.srt")),
        );
        req.model = None;

        // 0 models -> NoModelsLoaded
        let mut zero_runner = Runner::new(
            FakeLlmClient::with_models(Ok(Vec::new())),
            NoopProgressObserver,
        );
        assert!(matches!(
            zero_runner.translate(&req, CancellationToken::new()).await,
            Err(PipelineError::NoModelsLoaded)
        ));

        // 2 models -> AmbiguousModels
        let two_models = vec![
            ModelId::new("m1").expect("m1"),
            ModelId::new("m2").expect("m2"),
        ];
        let mut two_runner = Runner::new(
            FakeLlmClient::with_models(Ok(two_models)),
            NoopProgressObserver,
        );
        assert!(matches!(
            two_runner.translate(&req, CancellationToken::new()).await,
            Err(PipelineError::AmbiguousModels(ref ids)) if ids == &vec!["m1".to_owned(), "m2".to_owned()]
        ));

        // 1 model -> succeeds
        let single_client = FakeLlmClient::with_responses([Ok(ok_completion("[1] Hola"))]);
        let mut one_runner = Runner::new(single_client, NoopProgressObserver);
        let summary = one_runner
            .translate(&req, CancellationToken::new())
            .await
            .expect("auto single model");
        assert_eq!(summary.resolved_model.as_str(), "test-model");
    }

    #[tokio::test]
    async fn capability_fallback_disables_thinking_on_first_request_400_422() {
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(
            dir.path().join("in.srt"),
            "1\n00:00:01,000 --> 00:00:02,000\nOne\n\n2\n00:00:02,500 --> 00:00:03,000\nTwo\n",
        )
        .expect("write");

        // ThinkingMode::Off + first-request HTTP 422 drops thinking to Default -> ok.
        let mut req = base_translate_req(
            dir.path(),
            "in.srt",
            OutputTargets::Replace(dir.path().join("out.srt")),
        );
        req.no_resume = true;
        req.thinking_mode = ThinkingMode::Off;

        let client = FakeLlmClient::with_responses([
            Err(LlmError::HttpRejected {
                status: 422,
                body: "thinking unsupported".to_owned(),
            }),
            Ok(ok_completion("[1] Uno\n[2] Dos")),
        ]);
        let mut runner = Runner::new(client, RecordingObserver::default());
        runner
            .translate(&req, CancellationToken::new())
            .await
            .expect("fallback succeeds");

        let (client, observer) = runner.into_parts();
        let reqs = client.recorded_requests();
        assert_eq!(reqs.len(), 2);
        assert_eq!(reqs[0].thinking, ThinkingMode::Off);
        assert_eq!(reqs[1].thinking, ThinkingMode::Default);
        assert_eq!(system_message(&reqs[0]), system_message(&reqs[1]));
        assert!(system_message(&reqs[1]).contains("[ID] translated text"));
        assert_eq!(observer.warnings.len(), 1);
    }

    #[tokio::test]
    async fn capability_fallback_skips_default_thinking_non_400_422_and_settled_batch2() {
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(
            dir.path().join("in.srt"),
            "1\n00:00:01,000 --> 00:00:02,000\nOne\n\n2\n00:00:02,500 --> 00:00:03,000\nTwo\n",
        )
        .expect("write");

        let mut req = base_translate_req(
            dir.path(),
            "in.srt",
            OutputTargets::Replace(dir.path().join("out.srt")),
        );
        req.no_resume = true;

        // ThinkingMode::Default + HTTP 400 fails fast without retrying.
        req.thinking_mode = ThinkingMode::Default;
        let default_client = FakeLlmClient::with_responses([Err(LlmError::HttpRejected {
            status: 400,
            body: "bad request".to_owned(),
        })]);
        let mut default_runner = Runner::new(default_client, NoopProgressObserver);
        assert!(matches!(
            default_runner
                .translate(&req, CancellationToken::new())
                .await,
            Err(PipelineError::Llm(LlmError::HttpRejected {
                status: 400,
                ..
            }))
        ));
        assert_eq!(default_runner.client().recorded_requests().len(), 1);

        // Status 413 on first request does NOT trigger capability fallback.
        req.thinking_mode = ThinkingMode::Off;
        let client_413 = FakeLlmClient::with_responses([Err(LlmError::HttpRejected {
            status: 413,
            body: "payload too large".to_owned(),
        })]);
        let mut runner_413 = Runner::new(client_413, NoopProgressObserver);
        assert!(matches!(
            runner_413.translate(&req, CancellationToken::new()).await,
            Err(PipelineError::Llm(LlmError::HttpRejected {
                status: 413,
                ..
            }))
        ));
        assert_eq!(runner_413.client().recorded_requests().len(), 1);

        // Batch 2 receiving HTTP 400 after Batch 1 settled fails fast without capability fallback.
        std::fs::write(
            dir.path().join("two_batches.srt"),
            "1\n00:00:01,000 --> 00:00:02,000\nOne\n\n2\n00:00:10,000 --> 00:00:11,000\nTwo\n",
        )
        .expect("write");
        let mut batch2_req = base_translate_req(
            dir.path(),
            "two_batches.srt",
            OutputTargets::Replace(dir.path().join("batch2_out.srt")),
        );
        batch2_req.no_resume = true;
        batch2_req.thinking_mode = ThinkingMode::Off;
        let batch2_client = FakeLlmClient::with_responses([
            Ok(ok_completion("[1] Uno")),
            Err(LlmError::HttpRejected {
                status: 400,
                body: "late 400".to_owned(),
            }),
        ]);
        let mut batch2_runner = Runner::new(batch2_client, NoopProgressObserver);
        assert!(matches!(
            batch2_runner
                .translate(&batch2_req, CancellationToken::new())
                .await,
            Err(PipelineError::Llm(LlmError::HttpRejected {
                status: 400,
                ..
            }))
        ));
        assert_eq!(batch2_runner.client().recorded_requests().len(), 2);
    }

    #[tokio::test]
    async fn partial_salvage_checkpoints_valid_cues_and_retries_contiguous_subspans() {
        let dir = tempfile::tempdir().expect("tempdir");
        let srt = "\
1
00:00:01,000 --> 00:00:02,000
Cue one

2
00:00:02,100 --> 00:00:03,000
Cue two

3
00:00:03,100 --> 00:00:04,000
Cue three

4
00:00:04,100 --> 00:00:05,000
Cue four

5
00:00:05,100 --> 00:00:06,000
Cue five

6
00:00:06,100 --> 00:00:07,000
Cue six
";
        std::fs::write(dir.path().join("in.srt"), srt).expect("write");

        let out_path = dir.path().join("out.srt");
        let mut req = base_translate_req(
            dir.path(),
            "in.srt",
            OutputTargets::Replace(out_path.clone()),
        );
        req.prev_context_count = 2;
        req.lookahead_count = 2;

        // First call drops #2 and #5; cues 1, 3, 4, 6 are valid and salvaged.
        // Next call must request ONLY [2] with [1] in ### PREVIOUS and [3],[4] in ### UPCOMING.
        // Third call must request ONLY [5] with [3],[4] in ### PREVIOUS and [6] in ### UPCOMING.
        let client = FakeLlmClient::with_responses([
            Ok(ok_completion("[1] Uno\n[3] Tres\n[4] Cuatro\n[6] Seis")),
            Ok(ok_completion("[2] Dos")),
            Ok(ok_completion("[5] Cinco")),
        ]);
        let mut runner = Runner::new(client, RecordingObserver::default());
        runner
            .translate(&req, CancellationToken::new())
            .await
            .expect("salvage succeeds");

        let reqs = runner.client().recorded_requests();
        assert_eq!(reqs.len(), 3);

        let second_user = user_message(&reqs[1]);
        assert!(second_user.contains("### PREVIOUS\n[1] Cue one => Uno"));
        assert!(second_user.contains("### TRANSLATE\n[2] Cue two\n"));
        assert!(!second_user.contains("### TRANSLATE\n[1]"));
        assert!(second_user.contains("### UPCOMING\n[3] Cue three\n[4] Cue four"));

        let third_user = user_message(&reqs[2]);
        assert!(third_user.contains("### PREVIOUS\n[3] Cue three => Tres\n[4] Cue four => Cuatro"));
        assert!(third_user.contains("### TRANSLATE\n[5] Cue five\n"));
        assert!(third_user.contains("### UPCOMING\n[6] Cue six"));

        let rendered = std::fs::read_to_string(&out_path).expect("read out");
        for word in ["Uno", "Dos", "Tres", "Cuatro", "Cinco", "Seis"] {
            assert!(rendered.contains(word), "missing {word}");
        }
    }

    #[tokio::test]
    async fn immediate_bisect_on_truncation_and_size_exceeded() {
        let dir = tempfile::tempdir().expect("tempdir");
        let srt = "\
1
00:00:01,000 --> 00:00:02,000
A

2
00:00:02,100 --> 00:00:03,000
B

3
00:00:03,100 --> 00:00:04,000
C

4
00:00:04,100 --> 00:00:05,000
D
";
        std::fs::write(dir.path().join("in.srt"), srt).expect("write");
        let req = base_translate_req(
            dir.path(),
            "in.srt",
            OutputTargets::Replace(dir.path().join("out.srt")),
        );

        let client = FakeLlmClient::with_responses([
            // [0..4] -> TruncatedThinking -> immediate bisect into [0..2], [2..4]
            Err(LlmError::TruncatedThinking),
            // [0..2] -> TruncatedOutput -> immediate bisect into [0..1], [1..2]
            Ok(CompletionResponse {
                content: "[1] A".to_owned(),
                reasoning: String::new(),
                finish_reason: Some(FinishReason::Length),
                saw_done: false,
            }),
            // [0..1] -> ok
            Ok(ok_completion("[1] A_es")),
            // [1..2] -> ok
            Ok(ok_completion("[2] B_es")),
            // [2..4] -> ResponseSizeExceeded -> immediate bisect into [2..3], [3..4]
            Err(LlmError::ResponseSizeExceeded { max_bytes: 4096 }),
            // [2..3] -> ok
            Ok(ok_completion("[3] C_es")),
            // [3..4] -> LineSizeExceeded once on singleton -> retry -> ok
            Err(LlmError::LineSizeExceeded { max_bytes: 1024 }),
            Ok(ok_completion("[4] D_es")),
        ]);

        let mut runner = Runner::new(client, NoopProgressObserver);
        runner
            .translate(&req, CancellationToken::new())
            .await
            .expect("bisect finishes");

        let reqs = runner.client().recorded_requests();
        assert_eq!(reqs.len(), 8);
        assert!(user_message(&reqs[0]).contains("### TRANSLATE\n[1] A\n[2] B\n[3] C\n[4] D"));
        assert!(user_message(&reqs[1]).contains("### TRANSLATE\n[1] A\n[2] B"));
        assert!(user_message(&reqs[2]).contains("### TRANSLATE\n[1] A"));
        assert!(user_message(&reqs[3]).contains("### TRANSLATE\n[2] B"));
        assert!(user_message(&reqs[4]).contains("### TRANSLATE\n[3] C\n[4] D"));
        assert!(user_message(&reqs[5]).contains("### TRANSLATE\n[3] C"));
        assert!(user_message(&reqs[6]).contains("### TRANSLATE\n[4] D"));
        assert!(user_message(&reqs[7]).contains("### TRANSLATE\n[4] D"));
    }

    #[tokio::test]
    async fn transient_errors_retry_without_bisecting_and_fatal_fails_immediately() {
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(
            dir.path().join("in.srt"),
            "1\n00:00:01,000 --> 00:00:02,000\nOne\n\n2\n00:00:02,100 --> 00:00:03,000\nTwo\n",
        )
        .expect("write");

        let req = base_translate_req(
            dir.path(),
            "in.srt",
            OutputTargets::Replace(dir.path().join("out.srt")),
        );

        // Transient retries succeed on 3rd attempt without bisecting.
        let retry_client = FakeLlmClient::with_responses([
            Err(LlmError::IdleTimeout(Duration::from_secs(1))),
            Err(LlmError::HttpServer {
                status: 503,
                body: "busy".to_owned(),
            }),
            Ok(ok_completion("[1] Uno\n[2] Dos")),
        ]);
        let mut retry_runner = Runner::new(retry_client, NoopProgressObserver);
        retry_runner
            .translate(&req, CancellationToken::new())
            .await
            .expect("recovers after transient errors");
        assert_eq!(retry_runner.client().recorded_requests().len(), 3);

        // Exhausted transient errors fail fast without bisecting (3 total attempts).
        let exhausted_client = FakeLlmClient::with_responses([
            Err(LlmError::IdleTimeout(Duration::from_secs(1))),
            Err(LlmError::IncompleteStream),
            Err(LlmError::Network("reset".to_owned())),
        ]);
        let mut exhausted_runner = Runner::new(exhausted_client, NoopProgressObserver);
        assert!(matches!(
            exhausted_runner
                .translate(&req, CancellationToken::new())
                .await,
            Err(PipelineError::Llm(LlmError::Network(_)))
        ));
        assert_eq!(exhausted_runner.client().recorded_requests().len(), 3);

        // Fatal 401 fails on attempt 1 with zero retries.
        let fatal_client = FakeLlmClient::with_responses([Err(LlmError::HttpUnauthorized {
            status: 401,
            body: "bad key".to_owned(),
        })]);
        let mut fatal_runner = Runner::new(fatal_client, NoopProgressObserver);
        assert!(matches!(
            fatal_runner.translate(&req, CancellationToken::new()).await,
            Err(PipelineError::Llm(LlmError::HttpUnauthorized {
                status: 401,
                ..
            }))
        ));
        assert_eq!(fatal_runner.client().recorded_requests().len(), 1);
    }

    #[tokio::test]
    async fn unrecoverable_single_cue_fails_closed_preserving_checkpoint() {
        let dir = tempfile::tempdir().expect("tempdir");
        let srt = "\
1
00:00:01,000 --> 00:00:02,000
First

2
00:00:10,000 --> 00:00:11,000
<i>Broken</i>
";
        std::fs::write(dir.path().join("in.srt"), srt).expect("write");

        let out_path = dir.path().join("out.srt");
        let mut req = base_translate_req(
            dir.path(),
            "in.srt",
            OutputTargets::Replace(out_path.clone()),
        );
        req.chunk_config.gap_ms = crate::domain::DurationMs::new(2500);

        // Batch 1 (cue 1) succeeds; Batch 2 (cue 2) drops <t0>/<t1> placeholders on all 3 attempts.
        let client = FakeLlmClient::with_responses([
            Ok(ok_completion("[1] Primero")),
            Ok(ok_completion("[2] Roto")),
            Ok(ok_completion("[2] Roto")),
            Ok(ok_completion("[2] Roto")),
        ]);
        let mut runner = Runner::new(client, NoopProgressObserver);
        let err = runner
            .translate(&req, CancellationToken::new())
            .await
            .expect_err("must fail closed");

        assert!(matches!(
            err,
            PipelineError::UnrecoverableCue { prompt_id, .. } if prompt_id == PromptId::from_one_based(2).expect("id 2")
        ));
        assert!(!out_path.exists());
        assert!(req.checkpoint_path.exists());

        // Checkpoint still contains cue 1.
        let cp_text = std::fs::read_to_string(&req.checkpoint_path).expect("read cp");
        assert!(cp_text.contains("Primero"));
    }

    #[tokio::test]
    async fn cancellation_preserves_checkpoint_writes_no_output_and_resume_matches_uninterrupted() {
        let dir = tempfile::tempdir().expect("tempdir");
        let srt = "\
1
00:00:01,000 --> 00:00:02,000
One

2
00:00:02,100 --> 00:00:03,000
Two

3
00:00:10,000 --> 00:00:11,000
Three

4
00:00:11,100 --> 00:00:12,000
Four
";
        std::fs::write(dir.path().join("in.srt"), srt).expect("write");

        // 1) Uninterrupted baseline run.
        let baseline_out = dir.path().join("baseline.srt");
        let mut baseline_req = base_translate_req(
            dir.path(),
            "in.srt",
            OutputTargets::Replace(baseline_out.clone()),
        );
        baseline_req.checkpoint_path = dir.path().join("baseline.jsonl");
        let baseline_client = FakeLlmClient::with_responses([
            Ok(ok_completion("[1] Uno\n[2] Dos")),
            Ok(ok_completion("[3] Tres\n[4] Cuatro")),
        ]);
        Runner::new(baseline_client, NoopProgressObserver)
            .translate(&baseline_req, CancellationToken::new())
            .await
            .expect("baseline ok");
        let baseline_bytes = std::fs::read(&baseline_out).expect("read baseline");

        // 2) Interrupted run: batch 1 succeeds, batch 2 cancels mid-stream.
        let resumed_out = dir.path().join("resumed.srt");
        let mut resume_req = base_translate_req(
            dir.path(),
            "in.srt",
            OutputTargets::Replace(resumed_out.clone()),
        );
        resume_req.checkpoint_path = dir.path().join("resume.jsonl");
        let cancel = CancellationToken::new();
        let cancel_clone = cancel.clone();

        let h1: CompletionHandler = Box::new(|_req, _on_ev| Ok(ok_completion("[1] Uno\n[2] Dos")));
        let h2: CompletionHandler = Box::new(move |_req, _on_ev| {
            cancel_clone.cancel();
            Err(LlmError::Cancelled)
        });
        let mut interrupted_runner = Runner::new(
            FakeLlmClient::with_handlers(vec![h1, h2]),
            NoopProgressObserver,
        );
        let err = interrupted_runner
            .translate(&resume_req, cancel)
            .await
            .expect_err("interrupted");
        assert!(matches!(err, PipelineError::Interrupted));
        assert!(!resumed_out.exists());
        assert!(resume_req.checkpoint_path.exists());

        // 3) Resume run: must NOT re-request batch 1 and must yield byte-identical output.
        let resume_client =
            FakeLlmClient::with_responses([Ok(ok_completion("[3] Tres\n[4] Cuatro"))]);
        let mut resume_runner = Runner::new(resume_client, NoopProgressObserver);
        let summary = resume_runner
            .translate(&resume_req, CancellationToken::new())
            .await
            .expect("resume ok");
        assert_eq!(summary.resumed_cues, 2);
        assert_eq!(summary.newly_translated_cues, 2);

        let resumed_reqs = resume_runner.client().recorded_requests();
        assert_eq!(resumed_reqs.len(), 1);
        assert!(
            user_message(&resumed_reqs[0]).contains("### PREVIOUS\n[1] One => Uno\n[2] Two => Dos")
        );
        assert!(user_message(&resumed_reqs[0]).contains("### TRANSLATE\n[3] Three\n[4] Four"));

        let resumed_bytes = std::fs::read(&resumed_out).expect("read resumed");
        assert_eq!(resumed_bytes, baseline_bytes);
    }

    #[tokio::test]
    async fn export_from_checkpoint_renders_all_modes_and_fails_on_incomplete() {
        let dir = tempfile::tempdir().expect("tempdir");
        let srt = "\
1
00:00:01,000 --> 00:00:02,000
Hello

2
00:00:10,000 --> 00:00:11,000
World
";
        std::fs::write(dir.path().join("in.srt"), srt).expect("write");

        let mut req = base_translate_req(
            dir.path(),
            "in.srt",
            OutputTargets::Replace(dir.path().join("initial.srt")),
        );
        req.keep_checkpoint = true;
        let client = FakeLlmClient::with_responses([
            Ok(ok_completion("[1] Hola")),
            Ok(ok_completion("[2] Mundo")),
        ]);
        Runner::new(client, NoopProgressObserver)
            .translate(&req, CancellationToken::new())
            .await
            .expect("translate");

        // Export Replace, Bilingual, Both with zero LLM involvement.
        let exp_replace = dir.path().join("exp.replace.srt");
        let exp_bi = dir.path().join("exp.bi.srt");
        let exp_summary = export_from_checkpoint(
            &ExportRequest {
                input_path: req.input_path.clone(),
                checkpoint_path: req.checkpoint_path.clone(),
                output_targets: OutputTargets::Both {
                    replace: exp_replace.clone(),
                    bilingual: exp_bi.clone(),
                    config: BilingualConfig {
                        order: BilingualOrder::OriginalFirst,
                        line_breaks: BilingualLineBreaks::Preserve,
                    },
                },
            },
            &mut NoopProgressObserver,
        )
        .expect("export both");
        assert_eq!(exp_summary.total_cues, 2);
        assert_eq!(exp_summary.target.as_str(), "Spanish");
        assert_eq!(exp_summary.encoding, "utf-8");
        assert_eq!(
            exp_summary.output_paths,
            vec![exp_replace.clone(), exp_bi.clone()]
        );
        assert_eq!(
            std::fs::read(&exp_replace).expect("read exp replace"),
            std::fs::read(dir.path().join("initial.srt")).expect("read initial")
        );
        assert!(
            std::fs::read_to_string(&exp_bi)
                .expect("read exp bi")
                .contains("Hello\nHola")
        );

        // Incomplete checkpoint (only header + cue 1) fails fast with IncompleteCheckpoint.
        let cp_lines: Vec<String> = std::fs::read_to_string(&req.checkpoint_path)
            .expect("read cp")
            .lines()
            .take(2)
            .map(str::to_owned)
            .collect();
        let incomplete_cp = dir.path().join("incomplete.jsonl");
        std::fs::write(&incomplete_cp, format!("{}\n", cp_lines.join("\n"))).expect("write");

        let err = export_from_checkpoint(
            &ExportRequest {
                input_path: req.input_path,
                checkpoint_path: incomplete_cp,
                output_targets: OutputTargets::Replace(dir.path().join("never.srt")),
            },
            &mut NoopProgressObserver,
        )
        .expect_err("incomplete must fail");
        assert!(matches!(
            err,
            PipelineError::Checkpoint(CheckpointError::IncompleteCheckpoint { missing_count: 1 })
        ));
    }

    #[tokio::test]
    async fn parse_and_id_shift_errors_retry_then_bisect_batch() {
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(
            dir.path().join("in.srt"),
            "1\n00:00:01,000 --> 00:00:02,000\nOne\n\n2\n00:00:02,100 --> 00:00:03,000\nTwo\n",
        )
        .expect("write");

        let out_path = dir.path().join("out.srt");
        let req = base_translate_req(
            dir.path(),
            "in.srt",
            OutputTargets::Replace(out_path.clone()),
        );

        // 2-cue batch fails 3 times (initial + 2 retries) with parse error / ID shift / duplicate,
        // then bisects into [0..1] and [1..2] which both succeed.
        let client = FakeLlmClient::with_responses([
            Ok(ok_completion("not valid line format")),
            Ok(ok_completion("[1] Uno\n[99] Bogus")),
            Ok(ok_completion("[1] Uno\n[1] Dup")),
            Ok(ok_completion("[1] Uno")),
            Ok(ok_completion("[2] Dos")),
        ]);
        let mut runner = Runner::new(client, NoopProgressObserver);
        runner
            .translate(&req, CancellationToken::new())
            .await
            .expect("bisect after retries succeeds");

        let reqs = runner.client().recorded_requests();
        assert_eq!(reqs.len(), 5);
        assert!(user_message(&reqs[3]).contains("### TRANSLATE\n[1] One"));
        assert!(!user_message(&reqs[3]).contains("### TRANSLATE\n[1] One\n[2]"));
        assert!(user_message(&reqs[4]).contains("### TRANSLATE\n[2] Two"));

        let out = std::fs::read_to_string(&out_path).expect("read out");
        assert!(out.contains("Uno"));
        assert!(out.contains("Dos"));
    }

    struct FakeExtractor {
        calls: std::sync::atomic::AtomicUsize,
        outcome: Mutex<Option<Result<ExtractedSubtitle, crate::error::MediaError>>>,
    }

    impl FakeExtractor {
        fn with_result(res: Result<ExtractedSubtitle, crate::error::MediaError>) -> Self {
            Self {
                calls: std::sync::atomic::AtomicUsize::new(0),
                outcome: Mutex::new(Some(res)),
            }
        }

        fn call_count(&self) -> usize {
            self.calls.load(std::sync::atomic::Ordering::SeqCst)
        }
    }

    impl SubtitleExtractor for FakeExtractor {
        fn extract_first_subtitle(
            &self,
            _video_path: &Path,
            _cancel: &CancellationToken,
        ) -> impl std::future::Future<Output = Result<ExtractedSubtitle, crate::error::MediaError>> + Send
        {
            self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            let res = self
                .outcome
                .lock()
                .expect("lock")
                .take()
                .expect("fake extractor called unexpectedly more than once");
            std::future::ready(res)
        }
    }

    #[tokio::test]
    async fn prepare_translate_request_wires_subtitle_vs_video_extractor() {
        use crate::config::{FileConfig, OutputModeChoice, TranslateOverrides, resolve_translate};
        use crate::error::MediaError;

        let dir = tempfile::tempdir().expect("tempdir");

        // 1. Subtitle input skips extractor (0 calls).
        let srt_path = dir.path().join("ep01.srt");
        std::fs::write(&srt_path, "1\n00:00:01,000 --> 00:00:02,000\nHi\n").expect("write");
        let resolved_srt = resolve_translate(
            TranslateOverrides {
                input_path: srt_path.clone(),
                target: Some("Spanish".to_owned()),
                ..TranslateOverrides::default()
            },
            &FileConfig::default(),
            |_| None,
        )
        .expect("resolve srt");
        let unused_extractor = FakeExtractor::with_result(Err(MediaError::Cancelled));
        let (req_srt, ext_srt) =
            prepare_translate_request(&resolved_srt, &unused_extractor, &CancellationToken::new())
                .await
                .expect("prepare srt");
        assert_eq!(unused_extractor.call_count(), 0);
        assert!(ext_srt.is_none());
        assert_eq!(req_srt.input_path, srt_path);

        // 2. Video input calls extractor once, derives <video_stem>.<target>.<sub_ext>,
        //    sets req.input_path to temp file, keeps video checkpoint path, and cleans up on drop.
        let video_path = dir.path().join("My.Movie.mkv");
        std::fs::write(&video_path, b"video").expect("write");
        let temp_file = tempfile::Builder::new()
            .prefix(".locosub-extract-")
            .suffix(".ass")
            .tempfile_in(dir.path())
            .expect("tempfile")
            .into_temp_path();
        let temp_path_buf = temp_file.to_path_buf();
        std::fs::write(&temp_path_buf, "[Script Info]\n").expect("write temp");

        let resolved_video = resolve_translate(
            TranslateOverrides {
                input_path: video_path,
                target: Some("zh-CN".to_owned()),
                output_mode: Some(OutputModeChoice::Both),
                ..TranslateOverrides::default()
            },
            &FileConfig::default(),
            |_| None,
        )
        .expect("resolve video");
        let video_extractor =
            FakeExtractor::with_result(Ok(ExtractedSubtitle::new(SubtitleFormat::Ass, temp_file)));
        let (req_video, ext_video) =
            prepare_translate_request(&resolved_video, &video_extractor, &CancellationToken::new())
                .await
                .expect("prepare video");
        assert_eq!(video_extractor.call_count(), 1);
        assert!(ext_video.is_some());
        assert_eq!(req_video.input_path, temp_path_buf);
        assert_eq!(
            req_video.checkpoint_path,
            dir.path().join("My.Movie.mkv.zh-cn.locosub.jsonl")
        );
        assert_eq!(
            req_video.output_targets,
            OutputTargets::Both {
                replace: dir.path().join("My.Movie.zh-cn.ass"),
                bilingual: dir.path().join("My.Movie.zh-cn.bi.ass"),
                config: BilingualConfig::default(),
            }
        );
        assert!(temp_path_buf.exists());
        drop(ext_video);
        assert!(!temp_path_buf.exists());
    }

    #[tokio::test]
    async fn prepare_export_input_wires_subtitle_vs_video_extractor() {
        use crate::config::{ExportOverrides, FileConfig, resolve_export};
        use crate::error::MediaError;

        let dir = tempfile::tempdir().expect("tempdir");
        let srt_path = dir.path().join("ep01.srt");
        std::fs::write(&srt_path, "1\n00:00:01,000 --> 00:00:02,000\nHi\n").expect("write");

        let unused_extractor = FakeExtractor::with_result(Err(MediaError::Cancelled));
        let resolved_exp_sub = resolve_export(
            ExportOverrides {
                input_path: srt_path.clone(),
                target: Some("es".to_owned()),
                ..ExportOverrides::default()
            },
            &FileConfig::default(),
        )
        .expect("resolve export sub");
        let prep_sub = prepare_export_input(
            &resolved_exp_sub,
            &unused_extractor,
            &CancellationToken::new(),
        )
        .await
        .expect("prepare export sub");
        assert_eq!(unused_extractor.call_count(), 0);
        assert!(prep_sub.extracted.is_none());
        assert_eq!(prep_sub.subtitle_path, srt_path);
        assert_eq!(prep_sub.format, SubtitleFormat::Srt);

        let video_path = dir.path().join("My.Movie.mkv");
        std::fs::write(&video_path, b"video").expect("write");
        let exp_temp = tempfile::Builder::new()
            .prefix(".locosub-extract-")
            .suffix(".ssa")
            .tempfile_in(dir.path())
            .expect("tempfile")
            .into_temp_path();
        let exp_temp_buf = exp_temp.to_path_buf();
        let resolved_exp_vid = resolve_export(
            ExportOverrides {
                input_path: video_path.clone(),
                target: Some("es".to_owned()),
                ..ExportOverrides::default()
            },
            &FileConfig::default(),
        )
        .expect("resolve export vid");
        let exp_extractor =
            FakeExtractor::with_result(Ok(ExtractedSubtitle::new(SubtitleFormat::Ssa, exp_temp)));
        let prep_vid =
            prepare_export_input(&resolved_exp_vid, &exp_extractor, &CancellationToken::new())
                .await
                .expect("prepare export vid");
        assert_eq!(exp_extractor.call_count(), 1);
        assert_eq!(prep_vid.subtitle_path, exp_temp_buf);
        assert_eq!(prep_vid.format, SubtitleFormat::Ssa);
        assert!(exp_temp_buf.exists());
        drop(prep_vid);
        assert!(!exp_temp_buf.exists());

        let err_extractor =
            FakeExtractor::with_result(Err(MediaError::NoSubtitleStream(video_path)));
        let err =
            prepare_export_input(&resolved_exp_vid, &err_extractor, &CancellationToken::new())
                .await
                .expect_err("media error propagates");
        assert!(matches!(
            err,
            PipelineError::Media(MediaError::NoSubtitleStream(_))
        ));
    }
}
