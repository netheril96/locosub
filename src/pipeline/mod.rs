pub mod chunker;
pub mod prompt;
pub mod runner;

pub use runner::{
    ExportRequest, ExportSummary, OutputTargets, PreparedExportInput, Runner, TranslateRequest,
    TranslateSummary, export_from_checkpoint, prepare_export_input, prepare_translate_request,
};

use crate::llm::StreamEvent;

/// Observer trait decoupling progress reporting (such as `indicatif` bars) from the pipeline.
pub trait ProgressObserver {
    /// Called once before the first batch is dispatched, reporting total and already-resumed cues.
    fn on_start(&mut self, total_cues: usize, resumed_cues: usize);

    /// Called immediately before dispatching an LLM request for a batch.
    fn on_batch_start(&mut self, batch_cue_count: usize, completed_cues: usize, total_cues: usize);

    /// Called for each incremental streaming delta received from the LLM.
    fn on_stream_event(&mut self, event: &StreamEvent);

    /// Called after a batch completes (or partially salvages) and updates progress.
    fn on_batch_done(&mut self, newly_completed: usize, total_completed: usize, total_cues: usize);

    /// Called when the pipeline emits a non-fatal warning (capability downgrade, salvage, etc.).
    fn on_warning(&mut self, message: &str);
}

/// No-op [`ProgressObserver`] for headless library calls and unit tests.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct NoopProgressObserver;

impl ProgressObserver for NoopProgressObserver {
    fn on_start(&mut self, _total_cues: usize, _resumed_cues: usize) {}

    fn on_batch_start(
        &mut self,
        _batch_cue_count: usize,
        _completed_cues: usize,
        _total_cues: usize,
    ) {
    }

    fn on_stream_event(&mut self, _event: &StreamEvent) {}

    fn on_batch_done(
        &mut self,
        _newly_completed: usize,
        _total_completed: usize,
        _total_cues: usize,
    ) {
    }

    fn on_warning(&mut self, _message: &str) {}
}
