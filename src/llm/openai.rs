use std::time::Duration;

use futures_util::StreamExt;
use serde::Deserialize;
use tokio_util::sync::CancellationToken;
use url::Url;

use crate::domain::{
    ActiveOutputFormat, ApiKey, IdleTimeout, MAX_SSE_RESPONSE_BYTES, ModelId, Preset, ThinkingMode,
};
use crate::error::LlmError;
use crate::llm::parse::SseAccumulator;
use crate::llm::{
    ChatRole, CompletionRequest, CompletionResponse, LlmClient, StreamEvent,
    translation_json_schema,
};

const CONNECT_TIMEOUT: Duration = Duration::from_secs(15);
const MAX_ERROR_BODY_BYTES: usize = 64 * 1024;

/// Configuration for constructing a stateless [`OpenAiClient`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OpenAiClientConfig {
    pub preset: Preset,
    pub api_key: Option<ApiKey>,
    pub idle_timeout: IdleTimeout,
}

/// Stateless OpenAI-compatible HTTP client supporting SSE streaming and model discovery.
#[derive(Debug, Clone)]
pub struct OpenAiClient {
    http: reqwest::Client,
    models_url: Url,
    chat_url: Url,
    preset: Preset,
    api_key: Option<ApiKey>,
    idle_timeout: IdleTimeout,
}

impl OpenAiClient {
    /// Creates a new stateless [`OpenAiClient`] from `config`.
    ///
    /// Disables HTTP redirects to prevent leaking `Authorization` headers across hosts,
    /// sets a 15-second TCP/TLS connect timeout, and leaves total request timeout unbounded
    /// (enforcing per-chunk [`IdleTimeout`] instead).
    ///
    /// # Errors
    /// Returns [`LlmError::Network`] if endpoint URL derivation or HTTP client construction fails.
    pub fn new(config: OpenAiClientConfig) -> Result<Self, LlmError> {
        let base_url = config.preset.base_url();
        let models_url = base_url
            .join("models")
            .map_err(|err| LlmError::Network(format!("invalid models URL: {err}")))?;
        let chat_url = base_url
            .join("chat/completions")
            .map_err(|err| LlmError::Network(format!("invalid chat/completions URL: {err}")))?;

        let mut http_builder = reqwest::Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .connect_timeout(CONNECT_TIMEOUT);
        if is_loopback_url(&base_url) {
            http_builder = http_builder.no_proxy();
        }
        let http = http_builder
            .build()
            .map_err(|err| LlmError::Network(format!("failed to construct HTTP client: {err}")))?;

        Ok(Self {
            http,
            models_url,
            chat_url,
            preset: config.preset,
            api_key: config.api_key,
            idle_timeout: config.idle_timeout,
        })
    }

    #[must_use]
    pub const fn preset(&self) -> &Preset {
        &self.preset
    }

    #[must_use]
    pub const fn idle_timeout(&self) -> IdleTimeout {
        self.idle_timeout
    }

    /// Serializes a [`CompletionRequest`] into an OpenAI-compatible JSON payload for this preset.
    #[must_use]
    pub fn build_chat_request_body(&self, req: &CompletionRequest) -> serde_json::Value {
        let mut map = serde_json::Map::new();
        map.insert(
            "model".to_owned(),
            serde_json::Value::String(req.model.as_str().to_owned()),
        );

        let messages: Vec<serde_json::Value> = req
            .messages
            .iter()
            .map(|msg| {
                let role = match msg.role {
                    ChatRole::System => "system",
                    ChatRole::User => "user",
                    ChatRole::Assistant => "assistant",
                };
                serde_json::json!({
                    "role": role,
                    "content": msg.content,
                })
            })
            .collect();
        map.insert("messages".to_owned(), serde_json::Value::Array(messages));

        if let Ok(temp_val) = serde_json::to_value(req.temperature) {
            map.insert("temperature".to_owned(), temp_val);
        }

        map.insert("stream".to_owned(), serde_json::Value::Bool(true));

        if let Some(max_tokens) = req.max_tokens {
            map.insert(
                "max_tokens".to_owned(),
                serde_json::Value::from(max_tokens.get()),
            );
        }

        if req.output_format == ActiveOutputFormat::JsonSchema {
            map.insert(
                "response_format".to_owned(),
                serde_json::json!({
                    "type": "json_schema",
                    "json_schema": {
                        "name": "subtitle_translations",
                        "strict": true,
                        "schema": translation_json_schema(),
                    }
                }),
            );
        }

        apply_thinking_fields(&mut map, &self.preset, req.thinking);

        if let Some(extra) = &req.extra_body {
            for (key, value) in extra.as_map() {
                map.insert(key.clone(), value.clone());
            }
        }

        serde_json::Value::Object(map)
    }

    fn apply_auth(&self, builder: reqwest::RequestBuilder) -> reqwest::RequestBuilder {
        match &self.api_key {
            Some(key) => builder.bearer_auth(key.expose()),
            None => builder,
        }
    }

    async fn send_request(
        &self,
        builder: reqwest::RequestBuilder,
        cancel: &CancellationToken,
    ) -> Result<reqwest::Response, LlmError> {
        if cancel.is_cancelled() {
            return Err(LlmError::Cancelled);
        }

        let timeout_dur = self.idle_timeout.as_duration();
        let send_fut = builder.send();
        tokio::select! {
            biased;
            () = cancel.cancelled() => Err(LlmError::Cancelled),
            res = tokio::time::timeout(timeout_dur, send_fut) => {
                match res {
                    Ok(Ok(resp)) => Ok(resp),
                    Ok(Err(err)) => Err(LlmError::Network(err.to_string())),
                    Err(_elapsed) => Err(LlmError::IdleTimeout(timeout_dur)),
                }
            }
        }
    }
}

impl LlmClient for OpenAiClient {
    async fn list_models(&self, cancel: &CancellationToken) -> Result<Vec<ModelId>, LlmError> {
        let builder = self.apply_auth(self.http.get(self.models_url.clone()));
        let response = self.send_request(builder, cancel).await?;
        let idle_timeout = self.idle_timeout.as_duration();

        if !response.status().is_success() {
            return Err(map_error_response(response, idle_timeout, cancel).await);
        }

        let body_bytes = read_body_bytes(
            response,
            MAX_SSE_RESPONSE_BYTES,
            false,
            idle_timeout,
            cancel,
        )
        .await?;

        let parsed: ModelsListResponse = serde_json::from_slice(&body_bytes)
            .map_err(|err| LlmError::ParseError(format!("invalid /models JSON response: {err}")))?;

        let mut models = Vec::with_capacity(parsed.data.len());
        for entry in parsed.data {
            let model_id = ModelId::new(entry.id).map_err(|err| {
                LlmError::ParseError(format!("invalid model id in /models response: {err}"))
            })?;
            models.push(model_id);
        }
        Ok(models)
    }

    async fn stream_completion<F>(
        &self,
        req: &CompletionRequest,
        cancel: &CancellationToken,
        mut on_event: F,
    ) -> Result<CompletionResponse, LlmError>
    where
        F: FnMut(StreamEvent) + Send,
    {
        let body = self.build_chat_request_body(req);
        let builder = self
            .apply_auth(self.http.post(self.chat_url.clone()))
            .json(&body);
        let response = self.send_request(builder, cancel).await?;
        let idle_timeout = self.idle_timeout.as_duration();

        if !response.status().is_success() {
            return Err(map_error_response(response, idle_timeout, cancel).await);
        }

        let mut stream = response.bytes_stream();
        let mut acc = SseAccumulator::new();

        loop {
            if cancel.is_cancelled() {
                return Err(LlmError::Cancelled);
            }

            let chunk = tokio::select! {
                biased;
                () = cancel.cancelled() => return Err(LlmError::Cancelled),
                res = tokio::time::timeout(idle_timeout, stream.next()) => {
                    match res {
                        Ok(Some(Ok(bytes))) => bytes,
                        Ok(Some(Err(err))) => return Err(LlmError::Network(err.to_string())),
                        Ok(None) => break,
                        Err(_elapsed) => return Err(LlmError::IdleTimeout(idle_timeout)),
                    }
                }
            };

            acc.push_bytes(&chunk, &mut on_event)?;
        }

        acc.finish(&mut on_event)
    }
}

#[derive(Debug, Deserialize)]
struct ModelsListResponse {
    data: Vec<ModelEntry>,
}

#[derive(Debug, Deserialize)]
struct ModelEntry {
    id: String,
}

fn is_loopback_url(url: &Url) -> bool {
    match url.host() {
        Some(url::Host::Domain(domain)) => domain.eq_ignore_ascii_case("localhost"),
        Some(url::Host::Ipv4(ip)) => ip.is_loopback(),
        Some(url::Host::Ipv6(ip)) => ip.is_loopback(),
        None => false,
    }
}

fn apply_thinking_fields(
    map: &mut serde_json::Map<String, serde_json::Value>,
    preset: &Preset,
    thinking: ThinkingMode,
) {
    if thinking == ThinkingMode::Default {
        return;
    }

    match preset {
        Preset::Ollama => match thinking {
            ThinkingMode::Default => {}
            ThinkingMode::Off => {
                map.insert("think".to_owned(), serde_json::Value::Bool(false));
            }
            ThinkingMode::Low | ThinkingMode::Medium | ThinkingMode::High => {
                map.insert(
                    "think".to_owned(),
                    serde_json::Value::String(thinking_level_str(thinking).to_owned()),
                );
            }
        },
        Preset::LmStudio | Preset::Strata | Preset::Custom(_) => match thinking {
            ThinkingMode::Default => {}
            ThinkingMode::Off => {
                map.insert(
                    "chat_template_kwargs".to_owned(),
                    serde_json::json!({ "enable_thinking": false }),
                );
            }
            ThinkingMode::Low | ThinkingMode::Medium | ThinkingMode::High => {
                map.insert(
                    "reasoning_effort".to_owned(),
                    serde_json::Value::String(thinking_level_str(thinking).to_owned()),
                );
            }
        },
    }
}

const fn thinking_level_str(thinking: ThinkingMode) -> &'static str {
    match thinking {
        ThinkingMode::Low => "low",
        ThinkingMode::Medium => "medium",
        ThinkingMode::High => "high",
        ThinkingMode::Default | ThinkingMode::Off => "",
    }
}

async fn read_body_bytes(
    response: reqwest::Response,
    max_bytes: usize,
    truncate_on_overflow: bool,
    idle_timeout: Duration,
    cancel: &CancellationToken,
) -> Result<Vec<u8>, LlmError> {
    let mut stream = response.bytes_stream();
    let mut buf = Vec::new();

    loop {
        if cancel.is_cancelled() {
            return Err(LlmError::Cancelled);
        }

        let next_chunk = tokio::select! {
            biased;
            () = cancel.cancelled() => return Err(LlmError::Cancelled),
            res = tokio::time::timeout(idle_timeout, stream.next()) => {
                match res {
                    Ok(Some(Ok(chunk))) => chunk,
                    Ok(Some(Err(err))) => return Err(LlmError::Network(err.to_string())),
                    Ok(None) => break,
                    Err(_elapsed) => return Err(LlmError::IdleTimeout(idle_timeout)),
                }
            }
        };

        let remaining = max_bytes.saturating_sub(buf.len());
        if next_chunk.len() > remaining {
            if truncate_on_overflow {
                buf.extend_from_slice(&next_chunk[..remaining]);
                break;
            }
            return Err(LlmError::ResponseSizeExceeded { max_bytes });
        }
        buf.extend_from_slice(&next_chunk);
    }

    Ok(buf)
}

async fn map_error_response(
    response: reqwest::Response,
    idle_timeout: Duration,
    cancel: &CancellationToken,
) -> LlmError {
    let status = response.status();
    let code = status.as_u16();

    if status.is_redirection() {
        return LlmError::Network(format!(
            "unexpected HTTP {code} redirect (redirects are disabled)"
        ));
    }

    let body =
        match read_body_bytes(response, MAX_ERROR_BODY_BYTES, true, idle_timeout, cancel).await {
            Ok(bytes) => String::from_utf8_lossy(&bytes).into_owned(),
            Err(err @ (LlmError::Cancelled | LlmError::IdleTimeout(_))) => return err,
            Err(other) => format!("<failed to read error body: {other}>"),
        };

    match code {
        401 | 403 => LlmError::HttpUnauthorized { status: code, body },
        404 => LlmError::HttpNotFound { status: code, body },
        429 => LlmError::HttpRateLimited { status: code, body },
        500..=599 => LlmError::HttpServer { status: code, body },
        400..=499 => LlmError::HttpRejected { status: code, body },
        _ => LlmError::Network(format!("unexpected HTTP status {code}: {body}")),
    }
}

// ---------------------------------------------------------------------------
// Unit & contract tests (in-process tokio::net::TcpListener HTTP server)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::future::Future;
    use std::num::NonZeroU128;
    use std::time::Instant;

    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::{TcpListener, TcpStream};

    use super::*;
    use crate::domain::{
        DEFAULT_IDLE_TIMEOUT_SECS, ExtraBody, MAX_SSE_LINE_BYTES, MaxTokens, Temperature,
    };
    use crate::llm::{ChatMessage, FinishReason};

    #[derive(Debug)]
    struct CapturedRequest {
        method: String,
        target: String,
        headers: HashMap<String, String>,
        body: Vec<u8>,
    }

    async fn read_http_request(socket: &mut TcpStream) -> CapturedRequest {
        let mut raw = Vec::new();
        let mut buf = [0_u8; 4096];

        let header_end = loop {
            let n = socket.read(&mut buf).await.expect("read request");
            assert!(n > 0, "unexpected EOF reading HTTP headers");
            raw.extend_from_slice(&buf[..n]);
            if let Some(pos) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
                break pos + 4;
            }
        };

        let header_text = std::str::from_utf8(&raw[..header_end]).expect("utf8 headers");
        let mut lines = header_text.split("\r\n");
        let request_line = lines.next().expect("request line");
        let mut req_parts = request_line.split_whitespace();
        let method = req_parts.next().expect("method").to_owned();
        let target = req_parts.next().expect("target").to_owned();

        let mut headers = HashMap::new();
        for line in lines {
            if line.is_empty() {
                continue;
            }
            if let Some((name, value)) = line.split_once(':') {
                headers.insert(name.trim().to_ascii_lowercase(), value.trim().to_owned());
            }
        }

        let content_length = headers
            .get("content-length")
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(0);

        while raw.len() < header_end + content_length {
            let n = socket.read(&mut buf).await.expect("read request body");
            assert!(n > 0, "unexpected EOF reading HTTP body");
            raw.extend_from_slice(&buf[..n]);
        }

        let body = raw[header_end..header_end + content_length].to_vec();
        CapturedRequest {
            method,
            target,
            headers,
            body,
        }
    }

    async fn spawn_single_request_server<F, Fut>(
        handler: F,
    ) -> (u16, tokio::task::JoinHandle<CapturedRequest>)
    where
        F: FnOnce(TcpStream) -> Fut + Send + 'static,
        Fut: Future<Output = ()> + Send,
    {
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind loopback");
        let port = listener.local_addr().expect("local addr").port();

        let handle = tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.expect("accept");
            let req = read_http_request(&mut socket).await;
            handler(socket).await;
            req
        });

        (port, handle)
    }

    fn sample_request(
        output_format: ActiveOutputFormat,
        thinking: ThinkingMode,
        extra_body: Option<ExtraBody>,
    ) -> CompletionRequest {
        CompletionRequest {
            model: ModelId::new("test-model").expect("valid model"),
            messages: vec![
                ChatMessage {
                    role: ChatRole::System,
                    content: "Translate subtitles.".to_owned(),
                },
                ChatMessage {
                    role: ChatRole::User,
                    content: "[1] Hello".to_owned(),
                },
            ],
            temperature: Temperature::new(0.3).expect("valid temp"),
            max_tokens: Some(MaxTokens::new(512).expect("valid max_tokens")),
            output_format,
            thinking,
            extra_body,
        }
    }

    fn client_for_url(
        raw_url: &str,
        api_key: Option<&str>,
        idle_timeout: IdleTimeout,
    ) -> OpenAiClient {
        OpenAiClient::new(OpenAiClientConfig {
            preset: Preset::custom(raw_url).expect("valid preset url"),
            api_key: api_key.map(|k| ApiKey::new(k).expect("valid api key")),
            idle_timeout,
        })
        .expect("build client")
    }

    #[tokio::test]
    async fn sse_streaming_assembles_reasoning_content_and_events() {
        let (port, handle) = spawn_single_request_server(|mut socket| async move {
            let headers = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n";
            socket.write_all(headers.as_bytes()).await.expect("write headers");
            socket
                .write_all(
                    b"data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"step 1\"}}]}\n\n",
                )
                .await
                .expect("write chunk 1");
            socket.flush().await.expect("flush 1");
            socket
                .write_all(
                    b"data: {\"choices\":[{\"delta\":{\"content\":\"[1] Hola\"}}]}\n",
                )
                .await
                .expect("write chunk 2");
            socket
                .write_all(
                    b"data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\ndata: [DONE]\n",
                )
                .await
                .expect("write chunk 3");
            let _ = socket.shutdown().await;
        })
        .await;

        let client = client_for_url(
            &format!("http://127.0.0.1:{port}/v1"),
            Some("secret-token"),
            IdleTimeout::default(),
        );
        let req = sample_request(ActiveOutputFormat::Lines, ThinkingMode::Default, None);
        let cancel = CancellationToken::new();
        let mut events = Vec::new();

        let resp = client
            .stream_completion(&req, &cancel, |ev| events.push(ev))
            .await
            .expect("stream succeeds");

        assert_eq!(resp.reasoning, "step 1");
        assert_eq!(resp.content, "[1] Hola");
        assert_eq!(resp.finish_reason, Some(FinishReason::Stop));
        assert!(resp.saw_done);
        assert_eq!(
            events,
            vec![
                StreamEvent::ThinkingDelta("step 1".to_owned()),
                StreamEvent::ContentDelta("[1] Hola".to_owned()),
            ]
        );

        let captured = handle.await.expect("server join");
        assert_eq!(captured.method, "POST");
        assert_eq!(captured.target, "/v1/chat/completions");
        assert_eq!(
            captured.headers.get("authorization").map(String::as_str),
            Some("Bearer secret-token")
        );
    }

    #[tokio::test]
    async fn default_idle_timeout_is_300s_and_fast_idle_timeout_triggers_on_stall() {
        assert_eq!(
            IdleTimeout::default().as_duration(),
            Duration::from_secs(DEFAULT_IDLE_TIMEOUT_SECS)
        );
        assert_eq!(
            IdleTimeout::default().as_duration(),
            Duration::from_secs(300)
        );

        let (port, _handle) = spawn_single_request_server(|mut socket| async move {
            let headers =
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n";
            socket
                .write_all(headers.as_bytes())
                .await
                .expect("write headers");
            socket
                .write_all(b"data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n")
                .await
                .expect("write chunk");
            socket.flush().await.expect("flush");
            // Stall longer than 50ms idle timeout without closing socket.
            tokio::time::sleep(Duration::from_millis(500)).await;
        })
        .await;

        let fast_timeout =
            IdleTimeout::from_non_zero_millis(NonZeroU128::new(50).expect("50")).expect("valid");
        let client = client_for_url(&format!("http://127.0.0.1:{port}/v1/"), None, fast_timeout);
        let req = sample_request(ActiveOutputFormat::Lines, ThinkingMode::Default, None);
        let cancel = CancellationToken::new();

        let err = client
            .stream_completion(&req, &cancel, |_| {})
            .await
            .expect_err("stall triggers idle timeout");
        assert!(matches!(err, LlmError::IdleTimeout(d) if d == Duration::from_millis(50)));
    }

    #[tokio::test]
    async fn mid_stream_cancellation_aborts_immediately() {
        let (port, _handle) = spawn_single_request_server(|mut socket| async move {
            let headers =
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n";
            socket
                .write_all(headers.as_bytes())
                .await
                .expect("write headers");
            socket
                .write_all(b"data: {\"choices\":[{\"delta\":{\"content\":\"first\"}}]}\n")
                .await
                .expect("write chunk");
            socket.flush().await.expect("flush");
            tokio::time::sleep(Duration::from_secs(10)).await;
        })
        .await;

        let client = client_for_url(
            &format!("http://127.0.0.1:{port}/v1/"),
            None,
            IdleTimeout::from_secs(30).expect("30s"),
        );
        let req = sample_request(ActiveOutputFormat::Lines, ThinkingMode::Default, None);
        let cancel = CancellationToken::new();
        let cancel_clone = cancel.clone();

        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(40)).await;
            cancel_clone.cancel();
        });

        let started = Instant::now();
        let err = client
            .stream_completion(&req, &cancel, |_| {})
            .await
            .expect_err("cancel aborts stream");
        let elapsed = started.elapsed();

        assert!(matches!(err, LlmError::Cancelled));
        assert!(
            elapsed < Duration::from_millis(500),
            "cancellation took too long: {elapsed:?}"
        );
    }

    #[tokio::test]
    async fn enforces_4mib_total_and_1mib_line_caps_over_http() {
        // 4 MiB total raw stream cap against keep-alive & reasoning_content flood.
        let (port_total, _handle_total) = spawn_single_request_server(|mut socket| async move {
            let headers =
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n";
            socket.write_all(headers.as_bytes()).await.expect("headers");
            let keep_alive = b": keep-alive-0123456789abcdef0123456789abcdef\n";
            let reasoning =
                b"data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"0123456789abcdef\"}}]}\n";
            let mut sent = 0;
            while sent <= MAX_SSE_RESPONSE_BYTES + 4096 {
                let piece: &[u8] = if (sent / 128) % 2 == 0 {
                    keep_alive
                } else {
                    reasoning
                };
                if socket.write_all(piece).await.is_err() {
                    break;
                }
                sent += piece.len();
            }
            let _ = socket.shutdown().await;
        })
        .await;

        let client_total = client_for_url(
            &format!("http://127.0.0.1:{port_total}/v1/"),
            None,
            IdleTimeout::from_secs(5).expect("5s"),
        );
        let req = sample_request(ActiveOutputFormat::Lines, ThinkingMode::Default, None);
        let cancel = CancellationToken::new();

        let err_total = client_total
            .stream_completion(&req, &cancel, |_| {})
            .await
            .expect_err("4 MiB flood rejected");
        assert!(matches!(
            err_total,
            LlmError::ResponseSizeExceeded {
                max_bytes: MAX_SSE_RESPONSE_BYTES
            }
        ));

        // 1 MiB single-line cap.
        let (port_line, _handle_line) = spawn_single_request_server(|mut socket| async move {
            let headers =
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n";
            let _ = socket.write_all(headers.as_bytes()).await;
            let huge_line = vec![b'x'; MAX_SSE_LINE_BYTES + 1];
            let _ = socket.write_all(&huge_line).await;
            let _ = socket.shutdown().await;
        })
        .await;

        let client_line = client_for_url(
            &format!("http://127.0.0.1:{port_line}/v1/"),
            None,
            IdleTimeout::from_secs(5).expect("5s"),
        );
        let err_line = client_line
            .stream_completion(&req, &cancel, |_| {})
            .await
            .expect_err("1 MiB line rejected");
        assert!(matches!(
            err_line,
            LlmError::LineSizeExceeded {
                max_bytes: MAX_SSE_LINE_BYTES
            }
        ));
    }

    #[tokio::test]
    async fn list_models_handles_zero_one_multiple_and_base_url_slash_variants() {
        for (body, expected, use_trailing_slash) in [
            (r#"{"object":"list","data":[]}"#, vec![], false),
            (
                r#"{"object":"list","data":[{"id":"qwen2.5-14b"}]}"#,
                vec!["qwen2.5-14b"],
                true,
            ),
            (
                r#"{"object":"list","data":[{"id":"m1"},{"id":"m2"}]}"#,
                vec!["m1", "m2"],
                false,
            ),
        ] {
            let body_owned = body.to_owned();
            let (port, handle) = spawn_single_request_server(move |mut socket| async move {
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body_owned.len(),
                    body_owned
                );
                socket.write_all(resp.as_bytes()).await.expect("write");
                let _ = socket.shutdown().await;
            })
            .await;

            let raw_url = if use_trailing_slash {
                format!("http://127.0.0.1:{port}/v1/")
            } else {
                format!("http://127.0.0.1:{port}/v1")
            };
            let client = client_for_url(&raw_url, None, IdleTimeout::default());
            let cancel = CancellationToken::new();

            let models = client.list_models(&cancel).await.expect("list models");
            let actual: Vec<&str> = models.iter().map(ModelId::as_str).collect();
            assert_eq!(actual, expected);

            let captured = handle.await.expect("server join");
            assert_eq!(captured.method, "GET");
            assert_eq!(captured.target, "/v1/models");
        }
    }

    #[tokio::test]
    async fn thinking_wire_serialization_extra_body_and_trailing_slash_on_chat() {
        // Pure unit checks for build_chat_request_body across presets and ThinkingMode.
        let ollama = OpenAiClient::new(OpenAiClientConfig {
            preset: Preset::Ollama,
            api_key: None,
            idle_timeout: IdleTimeout::default(),
        })
        .expect("ollama client");
        let lmstudio = OpenAiClient::new(OpenAiClientConfig {
            preset: Preset::LmStudio,
            api_key: None,
            idle_timeout: IdleTimeout::default(),
        })
        .expect("lmstudio client");
        let strata = OpenAiClient::new(OpenAiClientConfig {
            preset: Preset::Strata,
            api_key: None,
            idle_timeout: IdleTimeout::default(),
        })
        .expect("strata client");

        // ThinkingMode::Default omits all thinking fields.
        let default_body = ollama.build_chat_request_body(&sample_request(
            ActiveOutputFormat::Lines,
            ThinkingMode::Default,
            None,
        ));
        assert!(default_body.get("think").is_none());
        assert!(default_body.get("chat_template_kwargs").is_none());
        assert!(default_body.get("reasoning_effort").is_none());

        // Ollama Off -> think: false; Low/Medium/High -> think: "low"/"medium"/"high".
        let ollama_off = ollama.build_chat_request_body(&sample_request(
            ActiveOutputFormat::Lines,
            ThinkingMode::Off,
            None,
        ));
        assert_eq!(ollama_off["think"], serde_json::json!(false));
        let ollama_med = ollama.build_chat_request_body(&sample_request(
            ActiveOutputFormat::Lines,
            ThinkingMode::Medium,
            None,
        ));
        assert_eq!(ollama_med["think"], serde_json::json!("medium"));

        // LmStudio/Strata/Custom Off -> chat_template_kwargs.enable_thinking=false; Low/High -> reasoning_effort.
        let lm_off = lmstudio.build_chat_request_body(&sample_request(
            ActiveOutputFormat::Lines,
            ThinkingMode::Off,
            None,
        ));
        assert_eq!(
            lm_off["chat_template_kwargs"],
            serde_json::json!({ "enable_thinking": false })
        );
        let strata_high = strata.build_chat_request_body(&sample_request(
            ActiveOutputFormat::Lines,
            ThinkingMode::High,
            None,
        ));
        assert_eq!(strata_high["reasoning_effort"], serde_json::json!("high"));

        // End-to-end verification against mock server with --base-url lacking trailing `/`,
        // Preset::Custom, ThinkingMode::Low, JsonSchema, and ExtraBody.
        let (port, handle) = spawn_single_request_server(|mut socket| async move {
            let sse = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\ndata: {\"choices\":[{\"delta\":{\"content\":\"{\\\"items\\\":[{\\\"i\\\":1,\\\"t\\\":\\\"Hola\\\"}]}\"},\"finish_reason\":\"stop\"}]}\ndata: [DONE]\n";
            socket.write_all(sse.as_bytes()).await.expect("write");
            let _ = socket.shutdown().await;
        })
        .await;

        let client = client_for_url(
            &format!("http://127.0.0.1:{port}/v1"),
            None,
            IdleTimeout::default(),
        );
        let extra = ExtraBody::from_json_str(r#"{"top_p":0.95,"seed":7}"#).expect("extra");
        let req = sample_request(
            ActiveOutputFormat::JsonSchema,
            ThinkingMode::Low,
            Some(extra),
        );
        let cancel = CancellationToken::new();

        let resp = client
            .stream_completion(&req, &cancel, |_| {})
            .await
            .expect("ok");
        assert_eq!(resp.finish_reason, Some(FinishReason::Stop));

        let captured = handle.await.expect("server join");
        assert_eq!(captured.target, "/v1/chat/completions");
        let sent_json: serde_json::Value =
            serde_json::from_slice(&captured.body).expect("valid sent json");
        assert_eq!(sent_json["model"], "test-model");
        assert_eq!(sent_json["stream"], true);
        assert_eq!(sent_json["max_tokens"], 512);
        assert_eq!(sent_json["reasoning_effort"], "low");
        assert_eq!(sent_json["top_p"], 0.95);
        assert_eq!(sent_json["seed"], 7);
        assert_eq!(sent_json["response_format"]["type"], "json_schema");
        assert_eq!(
            sent_json["response_format"]["json_schema"]["strict"],
            serde_json::json!(true)
        );
    }

    #[tokio::test]
    async fn http_status_error_mapping() {
        let cases: &[(u16, &str)] = &[
            (400, "bad request"),
            (422, "unprocessable"),
            (401, "invalid key"),
            (403, "forbidden"),
            (404, "not found"),
            (429, "slow down"),
            (500, "internal error"),
            (503, "unavailable"),
        ];

        for &(status, body_text) in cases {
            let body_owned = body_text.to_owned();
            let (port, _handle) = spawn_single_request_server(move |mut socket| async move {
                let resp = format!(
                    "HTTP/1.1 {status} Err\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body_owned.len(),
                    body_owned
                );
                socket.write_all(resp.as_bytes()).await.expect("write");
                let _ = socket.shutdown().await;
            })
            .await;

            let client = client_for_url(
                &format!("http://127.0.0.1:{port}/v1/"),
                Some("top-secret-key"),
                IdleTimeout::default(),
            );
            let req = sample_request(ActiveOutputFormat::Lines, ThinkingMode::Default, None);
            let cancel = CancellationToken::new();

            let err = client
                .stream_completion(&req, &cancel, |_| {})
                .await
                .expect_err("non-2xx must fail");

            match status {
                400 | 422 => assert!(
                    matches!(err, LlmError::HttpRejected { status: s, ref body } if s == status && body == body_text),
                    "expected HttpRejected for {status}, got {err:?}"
                ),
                401 | 403 => {
                    assert!(
                        matches!(err, LlmError::HttpUnauthorized { status: s, ref body } if s == status && body == body_text),
                        "expected HttpUnauthorized for {status}, got {err:?}"
                    );
                    assert!(!err.to_string().contains("top-secret-key"));
                }
                404 => assert!(
                    matches!(err, LlmError::HttpNotFound { status: s, ref body } if s == status && body == body_text),
                    "expected HttpNotFound for {status}, got {err:?}"
                ),
                429 => assert!(
                    matches!(err, LlmError::HttpRateLimited { status: s, ref body } if s == status && body == body_text),
                    "expected HttpRateLimited for {status}, got {err:?}"
                ),
                500..=599 => assert!(
                    matches!(err, LlmError::HttpServer { status: s, ref body } if s == status && body == body_text),
                    "expected HttpServer for {status}, got {err:?}"
                ),
                _ => unreachable!(),
            }
        }
    }

    #[tokio::test]
    async fn http_302_redirect_is_not_followed() {
        // 302 redirect MUST NOT be followed and MUST fail explicitly; Authorization is only sent on initial request.
        let redirect_target_listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let target_port = redirect_target_listener.local_addr().expect("addr").port();
        let target_task = tokio::spawn(async move {
            if let Ok(Ok(_)) = tokio::time::timeout(
                Duration::from_millis(200),
                redirect_target_listener.accept(),
            )
            .await
            {
                panic!("client followed HTTP 302 redirect!");
            }
        });

        let (port_302, handle_302) = spawn_single_request_server(move |mut socket| async move {
            let resp = format!(
                "HTTP/1.1 302 Found\r\nLocation: http://127.0.0.1:{target_port}/v1/chat/completions\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
            );
            socket.write_all(resp.as_bytes()).await.expect("write");
            let _ = socket.shutdown().await;
        })
        .await;

        let client_302 = client_for_url(
            &format!("http://127.0.0.1:{port_302}/v1/"),
            Some("auth-should-not-leak"),
            IdleTimeout::default(),
        );
        let req = sample_request(ActiveOutputFormat::Lines, ThinkingMode::Default, None);
        let cancel = CancellationToken::new();

        let err_302 = client_302
            .stream_completion(&req, &cancel, |_| {})
            .await
            .expect_err("302 must not succeed");
        assert!(
            matches!(err_302, LlmError::Network(ref msg) if msg.contains("302") && msg.contains("redirect")),
            "unexpected error for 302: {err_302:?}"
        );

        let captured_302 = handle_302.await.expect("302 server join");
        assert_eq!(
            captured_302
                .headers
                .get("authorization")
                .map(String::as_str),
            Some("Bearer auth-should-not-leak")
        );
        target_task
            .await
            .expect("target server must receive zero connections");
    }
}
