pub mod openai;
pub mod parse;

pub use openai::{OpenAiClient, OpenAiClientConfig};

use std::future::Future;

use serde::{Deserialize, Serialize};
use tokio_util::sync::CancellationToken;

use crate::domain::{ActiveOutputFormat, ExtraBody, MaxTokens, ModelId, Temperature, ThinkingMode};
use crate::error::LlmError;

/// Role of a chat message sent in a completion request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ChatRole {
    System,
    User,
    Assistant,
}

/// Single chat message in a completion request.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: ChatRole,
    pub content: String,
}

/// Request parameters for a single LLM chat completion call.
#[derive(Debug, Clone, PartialEq)]
pub struct CompletionRequest {
    pub model: ModelId,
    pub messages: Vec<ChatMessage>,
    pub temperature: Temperature,
    pub max_tokens: Option<MaxTokens>,
    pub output_format: ActiveOutputFormat,
    pub thinking: ThinkingMode,
    pub extra_body: Option<ExtraBody>,
}

/// Reason an LLM completion stream stopped generating tokens.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum FinishReason {
    Stop,
    Length,
    ContentFilter,
    Other(String),
}

impl FinishReason {
    /// Parses a wire `finish_reason` string into a typed [`FinishReason`].
    #[must_use]
    pub fn from_wire(raw: &str) -> Self {
        if raw.eq_ignore_ascii_case("stop") {
            Self::Stop
        } else if raw.eq_ignore_ascii_case("length") {
            Self::Length
        } else if raw.eq_ignore_ascii_case("content_filter") {
            Self::ContentFilter
        } else {
            Self::Other(raw.to_owned())
        }
    }
}

/// Incremental delta event emitted while consuming an SSE completion stream.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StreamEvent {
    ThinkingDelta(String),
    ContentDelta(String),
}

/// Aggregated result of a completed LLM SSE stream.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct CompletionResponse {
    pub content: String,
    pub reasoning: String,
    pub finish_reason: Option<FinishReason>,
    pub saw_done: bool,
}

/// Stateless abstraction over an OpenAI-compatible LLM backend.
pub trait LlmClient: Send + Sync {
    /// Queries available model IDs from the backend (`GET /v1/models`).
    fn list_models(
        &self,
        cancel: &CancellationToken,
    ) -> impl Future<Output = Result<Vec<ModelId>, LlmError>> + Send;

    /// Executes a streaming chat completion request, forwarding incremental deltas to `on_event`.
    fn stream_completion<F>(
        &self,
        req: &CompletionRequest,
        cancel: &CancellationToken,
        on_event: F,
    ) -> impl Future<Output = Result<CompletionResponse, LlmError>> + Send
    where
        F: FnMut(StreamEvent) + Send;
}

/// Returns the compact JSON Schema `serde_json::Value` for `{"items": [{"i": <integer>, "t": <string>}]}`.
#[must_use]
pub fn translation_json_schema() -> serde_json::Value {
    serde_json::json!({
        "type": "object",
        "properties": {
            "items": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "i": { "type": "integer" },
                        "t": { "type": "string" }
                    },
                    "required": ["i", "t"],
                    "additionalProperties": false
                }
            }
        },
        "required": ["items"],
        "additionalProperties": false
    })
}
