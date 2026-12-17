use std::fs;
use std::path::Path;
use std::sync::{Arc, Mutex};

use assert_cmd::cargo::cargo_bin_cmd;
use predicates::prelude::*;
use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::oneshot;

#[derive(Debug, Clone, Default)]
struct MockServerConfig {
    models: Vec<String>,
    /// If `Some(n)`, any `POST /v1/chat/completions` call with 1-based call index >= `n`
    /// writes a partial SSE chunk and immediately closes the TCP stream.
    drop_from_chat_call: Option<usize>,
    /// Optional scripted completion payloads keyed by 0-based chat call index.
    scripted_chat_payloads: Vec<Option<String>>,
}

#[derive(Debug, Default)]
struct MockServerState {
    chat_calls: Vec<Vec<usize>>,
    user_prompts: Vec<String>,
    models_calls: usize,
}

struct MockOpenAiServer {
    base_url: String,
    state: Arc<Mutex<MockServerState>>,
    shutdown_tx: Option<oneshot::Sender<()>>,
    join_handle: Option<tokio::task::JoinHandle<()>>,
}

impl MockOpenAiServer {
    async fn start(config: MockServerConfig) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind mock loopback");
        let port = listener.local_addr().expect("local addr").port();
        let base_url = format!("http://127.0.0.1:{port}/v1");

        let state = Arc::new(Mutex::new(MockServerState::default()));
        let state_clone = Arc::clone(&state);
        let (shutdown_tx, mut shutdown_rx) = oneshot::channel::<()>();

        let join_handle = tokio::spawn(async move {
            loop {
                tokio::select! {
                    biased;
                    _ = &mut shutdown_rx => break,
                    accepted = listener.accept() => {
                        let Ok((socket, _)) = accepted else { break };
                        let cfg = config.clone();
                        let st = Arc::clone(&state_clone);
                        tokio::spawn(async move {
                            handle_connection(socket, cfg, st).await;
                        });
                    }
                }
            }
        });

        Self {
            base_url,
            state,
            shutdown_tx: Some(shutdown_tx),
            join_handle: Some(join_handle),
        }
    }

    fn chat_calls(&self) -> Vec<Vec<usize>> {
        self.state.lock().expect("lock state").chat_calls.clone()
    }

    fn user_prompts(&self) -> Vec<String> {
        self.state.lock().expect("lock state").user_prompts.clone()
    }

    fn models_calls(&self) -> usize {
        self.state.lock().expect("lock state").models_calls
    }

    async fn shutdown(mut self) {
        if let Some(tx) = self.shutdown_tx.take() {
            let _ = tx.send(());
        }
        if let Some(handle) = self.join_handle.take() {
            let _ = handle.await;
        }
    }
}

impl Drop for MockOpenAiServer {
    fn drop(&mut self) {
        if let Some(tx) = self.shutdown_tx.take() {
            let _ = tx.send(());
        }
    }
}

struct HttpRequest {
    method: String,
    target: String,
    body: Vec<u8>,
}

async fn read_http_request(socket: &mut TcpStream) -> Option<HttpRequest> {
    let mut raw = Vec::new();
    let mut buf = [0_u8; 4096];

    let header_end = loop {
        let n = socket.read(&mut buf).await.ok()?;
        if n == 0 {
            return None;
        }
        raw.extend_from_slice(&buf[..n]);
        if let Some(pos) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
            break pos + 4;
        }
    };

    let header_text = std::str::from_utf8(&raw[..header_end]).ok()?;
    let mut lines = header_text.split("\r\n");
    let req_line = lines.next()?;
    let mut parts = req_line.split_whitespace();
    let method = parts.next()?.to_owned();
    let target = parts.next()?.to_owned();

    let mut content_length = 0_usize;
    for line in lines {
        if let Some((k, v)) = line.split_once(':')
            && k.trim().eq_ignore_ascii_case("content-length")
        {
            content_length = v.trim().parse::<usize>().unwrap_or(0);
        }
    }

    while raw.len() < header_end + content_length {
        let n = socket.read(&mut buf).await.ok()?;
        if n == 0 {
            return None;
        }
        raw.extend_from_slice(&buf[..n]);
    }

    Some(HttpRequest {
        method,
        target,
        body: raw[header_end..header_end + content_length].to_vec(),
    })
}

async fn handle_connection(
    mut socket: TcpStream,
    config: MockServerConfig,
    state: Arc<Mutex<MockServerState>>,
) {
    let Some(req) = read_http_request(&mut socket).await else {
        return;
    };

    if req.method == "GET" && req.target == "/v1/models" {
        {
            let mut st = state.lock().expect("lock");
            st.models_calls += 1;
        }
        let data: Vec<serde_json::Value> = config
            .models
            .iter()
            .map(|id| serde_json::json!({ "id": id }))
            .collect();
        let body = serde_json::json!({ "data": data }).to_string();
        let resp = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            body.len(),
            body
        );
        let _ = socket.write_all(resp.as_bytes()).await;
        return;
    }

    if req.method == "POST" && req.target == "/v1/chat/completions" {
        let req_json: serde_json::Value =
            serde_json::from_slice(&req.body).expect("valid chat request json");
        let user_prompt = req_json["messages"][1]["content"]
            .as_str()
            .expect("user message content");
        let cues = extract_translate_cues(user_prompt);
        let ids: Vec<usize> = cues.iter().map(|(id, _)| *id).collect();

        let call_num = {
            let mut st = state.lock().expect("lock");
            st.chat_calls.push(ids);
            st.user_prompts.push(user_prompt.to_owned());
            st.chat_calls.len()
        };

        let headers =
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n";
        if socket.write_all(headers.as_bytes()).await.is_err() {
            return;
        }

        if config
            .drop_from_chat_call
            .is_some_and(|threshold| call_num >= threshold)
        {
            // Write partial SSE chunk with neither finish_reason nor [DONE], then drop TCP.
            let _ = socket
                .write_all(b"data: {\"choices\":[{\"delta\":{\"content\":\"[1] Partial\"}}]}\n\n")
                .await;
            let _ = socket.shutdown().await;
            return;
        }

        assert!(
            req_json.get("response_format").is_none(),
            "response_format must not be sent"
        );
        let payload = config
            .scripted_chat_payloads
            .get(call_num - 1)
            .and_then(Clone::clone)
            .unwrap_or_else(|| {
                cues.iter()
                    .map(|(id, body)| format!("[{id}] TR[{id}] {body}"))
                    .collect::<Vec<_>>()
                    .join("\n")
            });

        // Stream in two chunks to exercise incremental SSE assembly across UTF-8 content.
        let split_at = payload
            .char_indices()
            .nth(payload.chars().count() / 2)
            .map_or(payload.len(), |(idx, _)| idx);
        let (part1, part2) = payload.split_at(split_at);

        for chunk in [part1, part2] {
            if chunk.is_empty() {
                continue;
            }
            let event = serde_json::json!({
                "choices": [{ "delta": { "content": chunk } }]
            });
            let line = format!("data: {event}\n\n");
            if socket.write_all(line.as_bytes()).await.is_err() {
                return;
            }
        }

        let stop_event = serde_json::json!({
            "choices": [{ "delta": {}, "finish_reason": "stop" }]
        });
        let _ = socket
            .write_all(format!("data: {stop_event}\n\ndata: [DONE]\n\n").as_bytes())
            .await;
        return;
    }

    let _ = socket
        .write_all(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
        .await;
}

fn extract_translate_cues(user_prompt: &str) -> Vec<(usize, String)> {
    let after_header = user_prompt
        .split_once("### TRANSLATE\n")
        .map_or(user_prompt, |(_, rest)| rest);
    let end_idx = [
        after_header.find("\n\n### UPCOMING"),
        after_header.find("\n\n### GUIDANCE"),
    ]
    .into_iter()
    .flatten()
    .min()
    .unwrap_or(after_header.len());
    let section = &after_header[..end_idx];

    section
        .lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| {
            let after_open = line.strip_prefix('[').expect("cue line starts with [ID]");
            let (id_str, rest) = after_open.split_once("] ").expect("] separator");
            let id = id_str.parse::<usize>().expect("numeric prompt id");
            let mut text = rest;
            if text.starts_with('(')
                && let Some(end_paren) = text.find(") ")
            {
                text = &text[end_paren + 2..];
            }
            if text.starts_with("[Style: ")
                && let Some(end_bracket) = text.find("] ")
            {
                text = &text[end_bracket + 2..];
            }
            (id, text.to_owned())
        })
        .collect()
}

fn isolated_bin_cmd(home_dir: &Path) -> assert_cmd::Command {
    let mut cmd = cargo_bin_cmd!("locosub");
    cmd.env("HOME", home_dir)
        .env("XDG_CONFIG_HOME", home_dir.join(".config"))
        .env_remove("LOCOSUB_API_KEY");
    cmd
}

async fn run_cli(home_dir: &Path, args: Vec<String>) -> std::process::Output {
    run_cli_with_path(home_dir, None, args).await
}

async fn run_cli_with_path(
    home_dir: &Path,
    path_override: Option<&Path>,
    args: Vec<String>,
) -> std::process::Output {
    let home = home_dir.to_path_buf();
    let path_env = path_override.map(Path::to_path_buf);
    tokio::task::spawn_blocking(move || {
        let mut cmd = isolated_bin_cmd(&home);
        if let Some(path_dir) = path_env {
            cmd.env("PATH", path_dir);
        }
        cmd.args(&args);
        cmd.output().expect("execute locosub binary")
    })
    .await
    .expect("join cli task")
}

fn assert_utf8_no_bom(bytes: &[u8]) -> &str {
    assert!(
        !bytes.starts_with(&[0xEF, 0xBB, 0xBF]),
        "output must not contain UTF-8 BOM"
    );
    std::str::from_utf8(bytes).expect("output must be valid UTF-8")
}

#[tokio::test]
async fn e2e_srt_translate_both_modes_in_spaced_directory() {
    let root = tempfile::TempDir::new().expect("temp dir");
    let home = root.path().join("home");
    let work = root.path().join("my anime show");
    fs::create_dir_all(&home).expect("mkdir home");
    fs::create_dir_all(&work).expect("mkdir work");

    let server = MockOpenAiServer::start(MockServerConfig {
        models: vec!["local-qwen".to_owned()],
        ..MockServerConfig::default()
    })
    .await;

    let srt_path = work.join("episode 01.srt");
    let srt_input = "\
1
00:00:01,000 --> 00:00:03,000
{\\an8}<i>First</i> line
Second line

2
00:00:04,000 --> 00:00:06,000
Hello world
";
    fs::write(&srt_path, srt_input).expect("write srt");

    let out_srt = run_cli(
        &home,
        vec![
            "translate".into(),
            srt_path.display().to_string(),
            "-t".into(),
            "Spanish".into(),
            "--base-url".into(),
            server.base_url.clone(),
            "--output-mode".into(),
            "both".into(),
        ],
    )
    .await;
    assert!(
        out_srt.status.success(),
        "srt translate failed: {}",
        String::from_utf8_lossy(&out_srt.stderr)
    );
    assert_eq!(out_srt.stdout, b"", "translate stdout should be empty");

    let srt_rep_bytes = fs::read(work.join("episode 01.spanish.srt")).expect("read srt replace");
    let srt_bi_bytes = fs::read(work.join("episode 01.spanish.bi.srt")).expect("read srt bi");
    let srt_rep = assert_utf8_no_bom(&srt_rep_bytes);
    let srt_bi = assert_utf8_no_bom(&srt_bi_bytes);

    assert!(srt_rep.contains("{\\an8}TR[1] <i>First</i> line\nSecond line"));
    assert!(srt_rep.contains("TR[2] Hello world"));
    assert!(
        srt_bi
            .contains("{\\an8}TR[1] <i>First</i> line Second line\n<i>First</i> line Second line")
    );
    assert!(srt_bi.contains("TR[2] Hello world\nHello world"));

    assert!(!work.join("episode 01.srt.spanish.locosub.jsonl").exists());
    server.shutdown().await;
}

#[tokio::test]
async fn e2e_ass_translate_both_modes_in_spaced_directory() {
    let root = tempfile::TempDir::new().expect("temp dir");
    let home = root.path().join("home");
    let work = root.path().join("my anime show");
    fs::create_dir_all(&home).expect("mkdir home");
    fs::create_dir_all(&work).expect("mkdir work");

    let server = MockOpenAiServer::start(MockServerConfig {
        models: vec!["local-qwen".to_owned()],
        ..MockServerConfig::default()
    })
    .await;

    let ass_path = work.join("episode 01.ass");
    let ass_input = "\
[Script Info]
; Script comment preserved
Title: Integration ASS
ScriptType: v4.00+

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,Arial,48,&H00FFFFFF&,&H000000FF&,&H00000000&,&H80000000&,0,0,0,0,100,100,0,0,1,2,1,2,10,10,20,1
Style: Signs,Impact,40,&H00112233&,&H000000FF&,&H00000000&,&H00000000&,-1,0,0,0,100,100,0,0,1,2,0,8,10,10,10,1

[Fonts]
fontname: DummyFont_0.ttf
!!0123456789

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
Comment: 0,0:00:00.00,0:00:01.00,Default,Editor,0,0,0,,Keep this comment
Dialogue: 0,0:00:01.00,0:00:03.00,Default,Alice,0,0,0,,{\\an8\\pos(640,50)}Hello {\\i1}there{\\i0}!
Dialogue: 1,0:00:03.50,0:00:05.00,Default,,0,0,0,,{\\p1}m 0 0 l 50 0 50 50
Dialogue: 0,0:00:05.50,0:00:07.00,Signs,,0,0,0,,OPEN SIGN
Dialogue: 0,0:00:08.00,0:00:10.00,Default,Bob,0,0,0,,Line A\\NLine B
";
    fs::write(&ass_path, ass_input).expect("write ass");

    let out_ass = run_cli(
        &home,
        vec![
            "translate".into(),
            ass_path.display().to_string(),
            "-t".into(),
            "Japanese".into(),
            "--base-url".into(),
            server.base_url.clone(),
            "--output-mode".into(),
            "both".into(),
            "--skip-styles".into(),
            "Signs".into(),
        ],
    )
    .await;
    assert!(
        out_ass.status.success(),
        "ass translate failed: {}",
        String::from_utf8_lossy(&out_ass.stderr)
    );

    let ass_rep_bytes = fs::read(work.join("episode 01.japanese.ass")).expect("read ass replace");
    let ass_bi_bytes = fs::read(work.join("episode 01.japanese.bi.ass")).expect("read ass bi");
    let ass_rep = assert_utf8_no_bom(&ass_rep_bytes);
    let ass_bi = assert_utf8_no_bom(&ass_bi_bytes);

    for content in [ass_rep, ass_bi] {
        assert!(content.contains("; Script comment preserved"));
        assert!(content.contains("[V4+ Styles]"));
        assert!(content.contains("[Fonts]\nfontname: DummyFont_0.ttf\n!!0123456789"));
        assert!(
            content.contains(
                "Comment: 0,0:00:00.00,0:00:01.00,Default,Editor,0,0,0,,Keep this comment"
            )
        );
        assert!(content.contains(
            "Dialogue: 1,0:00:03.50,0:00:05.00,Default,,0,0,0,,{\\p1}m 0 0 l 50 0 50 50"
        ));
        assert!(content.contains("Dialogue: 0,0:00:05.50,0:00:07.00,Signs,,0,0,0,,OPEN SIGN"));
    }

    assert!(ass_rep.contains(
        "Dialogue: 0,0:00:01.00,0:00:03.00,Default,Alice,0,0,0,,{\\an8\\pos(640,50)}TR[1] Hello {\\i1}there{\\i0}!"
    ));
    assert!(ass_bi.contains(
        "Dialogue: 0,0:00:01.00,0:00:03.00,Default,Alice,0,0,0,,{\\an8\\pos(640,50)}TR[1] Hello {\\i1}there{\\i0}!\\NHello {\\i1}there{\\i0}!"
    ));
    assert!(ass_bi.contains(
        "Dialogue: 0,0:00:08.00,0:00:10.00,Default,Bob,0,0,0,,TR[2] Line A Line B\\NLine A Line B"
    ));

    server.shutdown().await;
}

async fn run_batch2_translate(home: &Path, input: &Path, base_url: &str) -> std::process::Output {
    run_cli(
        home,
        vec![
            "translate".into(),
            input.display().to_string(),
            "-t".into(),
            "French".into(),
            "--base-url".into(),
            base_url.to_owned(),
            "--batch-size".into(),
            "2".into(),
            "--gap-ms".into(),
            "0".into(),
        ],
    )
    .await
}

#[tokio::test]
async fn e2e_mid_run_server_crash_and_resume_parity() {
    let root = tempfile::TempDir::new().expect("temp dir");
    let home = root.path().join("home");
    let crash_dir = root.path().join("crash run");
    let clean_dir = root.path().join("clean run");
    fs::create_dir_all(&home).expect("mkdir");
    fs::create_dir_all(&crash_dir).expect("mkdir");
    fs::create_dir_all(&clean_dir).expect("mkdir");

    let srt_content = "\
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
";
    let crash_input = crash_dir.join("ep.srt");
    let clean_input = clean_dir.join("ep.srt");
    fs::write(&crash_input, srt_content).expect("write crash input");
    fs::write(&clean_input, srt_content).expect("write clean input");

    let crashing_server = MockOpenAiServer::start(MockServerConfig {
        models: vec!["model-a".to_owned()],
        drop_from_chat_call: Some(2),
        ..MockServerConfig::default()
    })
    .await;

    let first_run = run_batch2_translate(&home, &crash_input, &crashing_server.base_url).await;
    assert!(!first_run.status.success());
    assert!(crash_dir.join("ep.srt.french.locosub.jsonl").exists());
    assert!(!crash_dir.join("ep.french.srt").exists());
    crashing_server.shutdown().await;

    let resume_server = MockOpenAiServer::start(MockServerConfig {
        models: vec!["model-a".to_owned()],
        ..MockServerConfig::default()
    })
    .await;

    let resumed_run = run_batch2_translate(&home, &crash_input, &resume_server.base_url).await;
    assert!(
        resumed_run.status.success(),
        "resumed run failed: {}",
        String::from_utf8_lossy(&resumed_run.stderr)
    );
    assert_eq!(
        resume_server.chat_calls(),
        vec![vec![3, 4]],
        "resumed run must only request remaining cues [3, 4]"
    );

    let clean_run = run_batch2_translate(&home, &clean_input, &resume_server.base_url).await;
    assert!(clean_run.status.success());

    let resumed_bytes = fs::read(crash_dir.join("ep.french.srt")).expect("read resumed");
    let clean_bytes = fs::read(clean_dir.join("ep.french.srt")).expect("read clean");
    assert_eq!(resumed_bytes, clean_bytes);

    resume_server.shutdown().await;
}

#[tokio::test]
async fn e2e_export_zero_network_and_incomplete_checkpoint_failure() {
    let root = tempfile::TempDir::new().expect("temp dir");
    let home = root.path().join("home");
    let work = root.path().join("export work");
    fs::create_dir_all(&home).expect("mkdir");
    fs::create_dir_all(&work).expect("mkdir");

    let input = work.join("show.srt");
    fs::write(
        &input,
        "1\n00:00:01,000 --> 00:00:02,000\nHello\n\n2\n00:00:03,000 --> 00:00:04,000\nWorld\n",
    )
    .expect("write srt");

    let server = MockOpenAiServer::start(MockServerConfig {
        models: vec!["m1".to_owned()],
        ..MockServerConfig::default()
    })
    .await;

    let tr_out = run_cli(
        &home,
        vec![
            "translate".into(),
            input.display().to_string(),
            "-t".into(),
            "German".into(),
            "--base-url".into(),
            server.base_url.clone(),
            "--keep-checkpoint".into(),
        ],
    )
    .await;
    assert!(tr_out.status.success());

    // Shut down mock server completely to prove zero network calls during export.
    server.shutdown().await;

    let cp_path = work.join("show.srt.german.locosub.jsonl");
    assert!(cp_path.exists());

    // Export both via --checkpoint
    let out_dir = work.join("exports");
    fs::create_dir(&out_dir).expect("mkdir exports");
    let exp_both = run_cli(
        &home,
        vec![
            "export".into(),
            input.display().to_string(),
            "--checkpoint".into(),
            cp_path.display().to_string(),
            "--output-mode".into(),
            "both".into(),
            "-o".into(),
            out_dir.join("custom.srt").display().to_string(),
        ],
    )
    .await;
    assert!(
        exp_both.status.success(),
        "export both failed: {}",
        String::from_utf8_lossy(&exp_both.stderr)
    );
    assert!(out_dir.join("custom.srt").exists());
    assert!(out_dir.join("custom.bi.srt").exists());

    // Export bilingual via -t
    let exp_bi = run_cli(
        &home,
        vec![
            "export".into(),
            input.display().to_string(),
            "-t".into(),
            "German".into(),
            "--output-mode".into(),
            "bilingual".into(),
            "-o".into(),
            out_dir.join("only_bi.srt").display().to_string(),
        ],
    )
    .await;
    assert!(exp_bi.status.success());
    let bi_text = fs::read_to_string(out_dir.join("only_bi.srt")).expect("read bi");
    assert!(bi_text.contains("TR[1] Hello\nHello"));

    // Truncate checkpoint to incomplete state (header + cue 1 only) -> export fails non-zero
    let cp_lines: Vec<String> = fs::read_to_string(&cp_path)
        .expect("read cp")
        .lines()
        .map(str::to_owned)
        .collect();
    assert_eq!(cp_lines.len(), 3);
    let incomplete_cp = work.join("incomplete.jsonl");
    fs::write(
        &incomplete_cp,
        format!("{}\n{}\n", cp_lines[0], cp_lines[1]),
    )
    .expect("write incomplete");

    let exp_incomplete = run_cli(
        &home,
        vec![
            "export".into(),
            input.display().to_string(),
            "--checkpoint".into(),
            incomplete_cp.display().to_string(),
            "-o".into(),
            out_dir.join("never.srt").display().to_string(),
        ],
    )
    .await;
    assert!(!exp_incomplete.status.success());
    assert!(!out_dir.join("never.srt").exists());
}

#[tokio::test]
async fn e2e_models_listing_and_translate_auto_detect() {
    let root = tempfile::TempDir::new().expect("temp dir");
    let home = root.path().join("home");
    fs::create_dir_all(&home).expect("mkdir");

    // 1. 0 models -> `models` exits 0 with "(no models loaded)" on stderr, clean stdout
    let empty_server = MockOpenAiServer::start(MockServerConfig {
        models: vec![],
        ..MockServerConfig::default()
    })
    .await;
    let out_zero = run_cli(
        &home,
        vec![
            "models".into(),
            "--base-url".into(),
            empty_server.base_url.clone(),
        ],
    )
    .await;
    assert!(out_zero.status.success());
    assert_eq!(out_zero.stdout, b"");
    let zero_err = String::from_utf8_lossy(&out_zero.stderr);
    assert!(zero_err.contains("(no models loaded)"));
    empty_server.shutdown().await;

    // 2. 2 models -> `models` lists both to stdout; `translate` without --model fails listing both
    let two_server = MockOpenAiServer::start(MockServerConfig {
        models: vec!["qwen-32b".to_owned(), "llama-8b".to_owned()],
        ..MockServerConfig::default()
    })
    .await;
    let out_two = run_cli(
        &home,
        vec![
            "models".into(),
            "--base-url".into(),
            two_server.base_url.clone(),
        ],
    )
    .await;
    assert!(out_two.status.success());
    assert_eq!(
        String::from_utf8_lossy(&out_two.stdout),
        "qwen-32b\nllama-8b\n"
    );

    let srt = root.path().join("auto.srt");
    fs::write(&srt, "1\n00:00:01,000 --> 00:00:02,000\nTest\n").expect("write");
    let tr_ambiguous = run_cli(
        &home,
        vec![
            "translate".into(),
            srt.display().to_string(),
            "-t".into(),
            "es".into(),
            "--base-url".into(),
            two_server.base_url.clone(),
        ],
    )
    .await;
    assert!(!tr_ambiguous.status.success());
    let amb_err = String::from_utf8_lossy(&tr_ambiguous.stderr);
    assert!(amb_err.contains("qwen-32b"));
    assert!(amb_err.contains("llama-8b"));
    two_server.shutdown().await;

    // 3. 1 model -> `translate` without --model auto-detects and succeeds
    let one_server = MockOpenAiServer::start(MockServerConfig {
        models: vec!["sole-model".to_owned()],
        ..MockServerConfig::default()
    })
    .await;
    let tr_auto = run_cli(
        &home,
        vec![
            "translate".into(),
            srt.display().to_string(),
            "-t".into(),
            "es".into(),
            "--base-url".into(),
            one_server.base_url.clone(),
        ],
    )
    .await;
    assert!(
        tr_auto.status.success(),
        "auto-detect failed: {}",
        String::from_utf8_lossy(&tr_auto.stderr)
    );
    assert!(root.path().join("auto.es.srt").exists());
    one_server.shutdown().await;
}

#[test]
fn e2e_fail_fast_exit_codes_for_invalid_inputs_and_collisions() {
    let root = tempfile::TempDir::new().expect("temp dir");
    let home = root.path().join("home");
    fs::create_dir_all(&home).expect("mkdir");

    // 1. Unsupported extension (.vtt)
    let vtt = root.path().join("bad.vtt");
    fs::write(&vtt, "WEBVTT\n\n00:00:01.000 --> 00:00:02.000\nHi\n").expect("write");
    let mut cmd_vtt = isolated_bin_cmd(&home);
    cmd_vtt
        .args(["translate", &vtt.display().to_string(), "-t", "es"])
        .assert()
        .failure()
        .stderr(predicate::str::contains("unsupported input extension"));

    // 2. Invalid UTF-8 without --encoding
    let bad_utf8 = root.path().join("sjis.srt");
    fs::write(&bad_utf8, [0x93_u8, 0xFA, 0x96, 0x7B, 0x8C, 0xEA]).expect("write");
    let mut cmd_utf8 = isolated_bin_cmd(&home);
    cmd_utf8
        .args([
            "translate",
            &bad_utf8.display().to_string(),
            "-t",
            "es",
            "-m",
            "dummy",
        ])
        .assert()
        .failure()
        .stderr(predicate::str::contains("decode input strictly"));

    // 3. Corrupt checkpoint file
    let valid_srt = root.path().join("good.srt");
    fs::write(&valid_srt, "1\n00:00:01,000 --> 00:00:02,000\nHi\n").expect("write");
    let corrupt_cp = root.path().join("corrupt.jsonl");
    fs::write(&corrupt_cp, "{not valid json\n").expect("write");
    let mut cmd_cp = isolated_bin_cmd(&home);
    cmd_cp
        .args([
            "translate",
            &valid_srt.display().to_string(),
            "-t",
            "es",
            "-m",
            "dummy",
            "--checkpoint",
            &corrupt_cp.display().to_string(),
        ])
        .assert()
        .failure()
        .stderr(predicate::str::contains("corrupt checkpoint"));

    // 4. input == output collision
    let mut cmd_coll = isolated_bin_cmd(&home);
    cmd_coll
        .args([
            "translate",
            &valid_srt.display().to_string(),
            "-t",
            "es",
            "-m",
            "dummy",
            "-o",
            &valid_srt.display().to_string(),
        ])
        .assert()
        .failure()
        .stderr(predicate::str::contains("path collision"));
}

#[cfg(unix)]
mod unix_video_e2e {
    use std::os::unix::fs::PermissionsExt;
    use std::path::PathBuf;

    use super::*;

    fn write_executable(dir: &Path, name: &str, body: &str) -> PathBuf {
        let path = dir.join(name);
        fs::write(&path, body).expect("write script");
        let mut perms = fs::metadata(&path).expect("meta").permissions();
        perms.set_mode(0o755);
        fs::set_permissions(&path, perms).expect("chmod");
        path
    }

    fn setup_fake_ass_tools(bin_dir: &Path, ass_payload: &str, temp_log: Option<&Path>) {
        write_executable(
            bin_dir,
            "ffprobe",
            "#!/bin/sh\nprintf '{\"streams\":[{\"codec_name\":\"ass\"}]}'\n",
        );

        let escaped_ass = ass_payload.replace('\'', "'\\''");
        let log_line = temp_log.map_or_else(String::new, |p| {
            format!("printf '%s\\n' \"$last\" >> \"{}\"\n", p.display())
        });
        write_executable(
            bin_dir,
            "ffmpeg",
            &format!(
                "#!/bin/sh\n\
                 if [ \"$1\" = \"-version\" ]; then exit 0; fi\n\
                 last=\"\"\n\
                 for arg in \"$@\"; do last=\"$arg\"; done\n\
                 {log_line}\
                 printf '%s' '{escaped_ass}' > \"$last\"\n"
            ),
        );
    }

    fn assert_no_temp_extractions(dir: &Path) {
        let leftover: Vec<_> = fs::read_dir(dir)
            .expect("read dir")
            .filter_map(Result::ok)
            .filter(|e| {
                e.file_name()
                    .to_string_lossy()
                    .starts_with(".locosub-extract-")
            })
            .collect();
        assert!(leftover.is_empty(), "temp file leaked: {leftover:?}");
    }

    #[tokio::test]
    async fn e2e_video_mkv_translate_extracts_and_cleans_temp_file() {
        let root = tempfile::TempDir::new().expect("temp dir");
        let home = root.path().join("home");
        let bin_dir = root.path().join("bin");
        let work = root.path().join("my video dir");
        fs::create_dir_all(&home).expect("mkdir home");
        fs::create_dir_all(&bin_dir).expect("mkdir bin");
        fs::create_dir_all(&work).expect("mkdir work");

        let ass_payload = "\
[Script Info]
Title: Video ASS
ScriptType: v4.00+

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
Dialogue: 0,0:00:01.00,0:00:03.00,Default,Alice,0,0,0,,Hello from MKV
Dialogue: 0,0:00:04.00,0:00:06.00,Default,Bob,0,0,0,,Second line
";
        let temp_log = root.path().join("extracted_paths.log");
        setup_fake_ass_tools(&bin_dir, ass_payload, Some(&temp_log));

        let video_path = work.join("Movie.2025.mkv");
        fs::write(&video_path, b"fake mkv container").expect("write video");

        let server = MockOpenAiServer::start(MockServerConfig {
            models: vec!["local-qwen".to_owned()],
            ..MockServerConfig::default()
        })
        .await;

        let out = run_cli_with_path(
            &home,
            Some(&bin_dir),
            vec![
                "translate".into(),
                video_path.display().to_string(),
                "-t".into(),
                "Spanish".into(),
                "--base-url".into(),
                server.base_url.clone(),
            ],
        )
        .await;
        assert!(
            out.status.success(),
            "video translate failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );

        let logged_temp = fs::read_to_string(&temp_log).expect("read temp log");
        let extracted_path = PathBuf::from(logged_temp.trim());
        assert_eq!(extracted_path.parent(), Some(work.as_path()));
        assert!(!extracted_path.exists());
        assert_no_temp_extractions(&work);

        let out_ass_path = work.join("Movie.2025.spanish.ass");
        assert!(out_ass_path.exists());
        let out_ass_bytes = fs::read(&out_ass_path).expect("read out ass");
        let out_ass = assert_utf8_no_bom(&out_ass_bytes);
        assert!(out_ass.contains("TR[1] Hello from MKV"));
        assert!(out_ass.contains("TR[2] Second line"));
        assert!(!work.join("Movie.2025.mkv.spanish.locosub.jsonl").exists());

        server.shutdown().await;
    }

    #[tokio::test]
    async fn e2e_video_missing_ffmpeg_fails_fast_with_zero_llm_requests() {
        let root = tempfile::TempDir::new().expect("temp dir");
        let home = root.path().join("home");
        let empty_bin = root.path().join("empty_bin");
        fs::create_dir_all(&home).expect("mkdir home");
        fs::create_dir_all(&empty_bin).expect("mkdir empty_bin");

        let video_path = root.path().join("movie.mkv");
        fs::write(&video_path, b"fake mkv").expect("write video");

        let server = MockOpenAiServer::start(MockServerConfig {
            models: vec!["local-qwen".to_owned()],
            ..MockServerConfig::default()
        })
        .await;

        let out = run_cli_with_path(
            &home,
            Some(&empty_bin),
            vec![
                "translate".into(),
                video_path.display().to_string(),
                "-t".into(),
                "Spanish".into(),
                "--base-url".into(),
                server.base_url.clone(),
            ],
        )
        .await;
        assert!(!out.status.success());
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(stderr.contains("ffmpeg"), "unexpected stderr: {stderr}");
        assert_eq!(server.models_calls(), 0);
        assert_eq!(server.chat_calls(), Vec::<Vec<usize>>::new());

        server.shutdown().await;
    }

    #[tokio::test]
    async fn e2e_video_resume_after_partial_crash() {
        let root = tempfile::TempDir::new().expect("temp dir");
        let home = root.path().join("home");
        let bin_dir = root.path().join("bin");
        let work = root.path().join("resume video");
        fs::create_dir_all(&home).expect("mkdir home");
        fs::create_dir_all(&bin_dir).expect("mkdir bin");
        fs::create_dir_all(&work).expect("mkdir work");

        let ass_payload = "\
[Script Info]
ScriptType: v4.00+

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
Dialogue: 0,0:00:01.00,0:00:02.00,Default,,0,0,0,,Cue one
Dialogue: 0,0:00:02.10,0:00:03.00,Default,,0,0,0,,Cue two
Dialogue: 0,0:00:03.10,0:00:04.00,Default,,0,0,0,,Cue three
Dialogue: 0,0:00:04.10,0:00:05.00,Default,,0,0,0,,Cue four
";
        setup_fake_ass_tools(&bin_dir, ass_payload, None);

        let video_path = work.join("ep.mkv");
        fs::write(&video_path, b"fake mkv").expect("write video");

        let crashing_server = MockOpenAiServer::start(MockServerConfig {
            models: vec!["model-a".to_owned()],
            drop_from_chat_call: Some(2),
            ..MockServerConfig::default()
        })
        .await;

        let first_run = run_cli_with_path(
            &home,
            Some(&bin_dir),
            vec![
                "translate".into(),
                video_path.display().to_string(),
                "-t".into(),
                "French".into(),
                "--base-url".into(),
                crashing_server.base_url.clone(),
                "--batch-size".into(),
                "2".into(),
                "--gap-ms".into(),
                "0".into(),
            ],
        )
        .await;
        assert!(!first_run.status.success());
        assert!(work.join("ep.mkv.french.locosub.jsonl").exists());
        assert!(!work.join("ep.french.ass").exists());
        assert_no_temp_extractions(&work);
        crashing_server.shutdown().await;

        let resume_server = MockOpenAiServer::start(MockServerConfig {
            models: vec!["model-a".to_owned()],
            ..MockServerConfig::default()
        })
        .await;

        let resumed_run = run_cli_with_path(
            &home,
            Some(&bin_dir),
            vec![
                "translate".into(),
                video_path.display().to_string(),
                "-t".into(),
                "French".into(),
                "--base-url".into(),
                resume_server.base_url.clone(),
                "--batch-size".into(),
                "2".into(),
                "--gap-ms".into(),
                "0".into(),
            ],
        )
        .await;
        assert!(
            resumed_run.status.success(),
            "resumed video run failed: {}",
            String::from_utf8_lossy(&resumed_run.stderr)
        );
        assert_eq!(
            resume_server.chat_calls(),
            vec![vec![3, 4]],
            "resumed video run must only request remaining cues [3, 4]"
        );
        assert_no_temp_extractions(&work);
        assert!(!work.join("ep.mkv.french.locosub.jsonl").exists());

        let final_ass = fs::read_to_string(work.join("ep.french.ass")).expect("read final ass");
        assert!(final_ass.contains("TR[1] Cue one"));
        assert!(final_ass.contains("TR[4] Cue four"));

        resume_server.shutdown().await;
    }

    #[tokio::test]
    async fn e2e_video_export_from_checkpoint_zero_llm() {
        let root = tempfile::TempDir::new().expect("temp dir");
        let home = root.path().join("home");
        let bin_dir = root.path().join("bin");
        let work = root.path().join("export video");
        fs::create_dir_all(&home).expect("mkdir home");
        fs::create_dir_all(&bin_dir).expect("mkdir bin");
        fs::create_dir_all(&work).expect("mkdir work");

        let ass_payload = "\
[Script Info]
ScriptType: v4.00+

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
Dialogue: 0,0:00:01.00,0:00:02.00,Default,,0,0,0,,Hello
Dialogue: 0,0:00:03.00,0:00:04.00,Default,,0,0,0,,World
";
        setup_fake_ass_tools(&bin_dir, ass_payload, None);

        let video_path = work.join("show.mkv");
        fs::write(&video_path, b"fake mkv").expect("write video");

        let server = MockOpenAiServer::start(MockServerConfig {
            models: vec!["m1".to_owned()],
            ..MockServerConfig::default()
        })
        .await;

        let tr_out = run_cli_with_path(
            &home,
            Some(&bin_dir),
            vec![
                "translate".into(),
                video_path.display().to_string(),
                "-t".into(),
                "German".into(),
                "--base-url".into(),
                server.base_url.clone(),
                "--keep-checkpoint".into(),
            ],
        )
        .await;
        assert!(
            tr_out.status.success(),
            "translate failed: {}",
            String::from_utf8_lossy(&tr_out.stderr)
        );
        server.shutdown().await;

        assert!(work.join("show.mkv.german.locosub.jsonl").exists());
        assert_no_temp_extractions(&work);

        let exp_out = run_cli_with_path(
            &home,
            Some(&bin_dir),
            vec![
                "export".into(),
                video_path.display().to_string(),
                "-t".into(),
                "German".into(),
                "--output-mode".into(),
                "bilingual".into(),
            ],
        )
        .await;
        assert!(
            exp_out.status.success(),
            "video export failed: {}",
            String::from_utf8_lossy(&exp_out.stderr)
        );
        assert_no_temp_extractions(&work);

        let bi_ass = fs::read_to_string(work.join("show.german.bi.ass")).expect("read bi ass");
        assert!(bi_ass.contains("TR[1] Hello\\NHello"));
        assert!(bi_ass.contains("TR[2] World\\NWorld"));
    }
}

#[test]
fn extract_translate_cues_stops_before_upcoming_and_guidance() {
    let basic = "### TRANSLATE\n[1] Hello\n[2] World";
    assert_eq!(
        extract_translate_cues(basic),
        vec![(1, "Hello".to_owned()), (2, "World".to_owned())]
    );

    let with_upcoming = "### TRANSLATE\n[1] Hello\n\n### UPCOMING\n[2] Later";
    assert_eq!(
        extract_translate_cues(with_upcoming),
        vec![(1, "Hello".to_owned())]
    );

    let with_guidance_only =
        "### TRANSLATE\n[2] Second\n\n### GUIDANCE\n- For cue [2], keep (<t0>)";
    assert_eq!(
        extract_translate_cues(with_guidance_only),
        vec![(2, "Second".to_owned())]
    );

    let with_both = "### TRANSLATE\n[1] (Alice) First\n\n### UPCOMING\n[2] Next\n\n### GUIDANCE\n- [99] ignored";
    assert_eq!(
        extract_translate_cues(with_both),
        vec![(1, "First".to_owned())]
    );
}

#[tokio::test]
async fn e2e_retry_guidance_omitted_on_attempt_1_and_included_on_retry() {
    let root = tempfile::TempDir::new().expect("temp dir");
    let home = root.path().join("home");
    let work = root.path().join("guidance_work");
    fs::create_dir_all(&home).expect("mkdir home");
    fs::create_dir_all(&work).expect("mkdir work");

    let srt_path = work.join("ep.srt");
    fs::write(
        &srt_path,
        "1\n00:00:01,000 --> 00:00:02,000\n<i>Hello</i>\n\n2\n00:00:03,000 --> 00:00:04,000\nWorld\n",
    )
    .expect("write srt");

    let server = MockOpenAiServer::start(MockServerConfig {
        models: vec!["local-qwen".to_owned()],
        scripted_chat_payloads: vec![Some("[1] Hola sin tags\n[2] Mundo".to_owned())],
        ..MockServerConfig::default()
    })
    .await;

    let out = run_cli(
        &home,
        vec![
            "translate".into(),
            srt_path.display().to_string(),
            "-t".into(),
            "Spanish".into(),
            "--base-url".into(),
            server.base_url.clone(),
        ],
    )
    .await;
    assert!(
        out.status.success(),
        "translate failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );

    let prompts = server.user_prompts();
    assert_eq!(prompts.len(), 2);
    assert!(!prompts[0].contains("### GUIDANCE"));
    assert!(prompts[1].contains("### GUIDANCE"));
    assert!(prompts[1].contains("For cue [1], keep each placeholder token (<t0>, <t1>)"));

    let rendered = fs::read_to_string(work.join("ep.spanish.srt")).expect("read output");
    assert!(rendered.contains("TR[1] <i>Hello</i>"));
    assert!(rendered.contains("Mundo"));

    server.shutdown().await;
}

#[tokio::test]
async fn e2e_no_guidance_flag_suppresses_guidance_after_scripted_failure() {
    let root = tempfile::TempDir::new().expect("temp dir");
    let home = root.path().join("home");
    let work = root.path().join("no_guidance_work");
    fs::create_dir_all(&home).expect("mkdir home");
    fs::create_dir_all(&work).expect("mkdir work");

    let srt_path = work.join("ep.srt");
    fs::write(
        &srt_path,
        "1\n00:00:01,000 --> 00:00:02,000\n<i>Hello</i>\n\n2\n00:00:03,000 --> 00:00:04,000\nWorld\n",
    )
    .expect("write srt");

    let server = MockOpenAiServer::start(MockServerConfig {
        models: vec!["local-qwen".to_owned()],
        scripted_chat_payloads: vec![Some("[1] Hola sin tags\n[2] Mundo".to_owned())],
        ..MockServerConfig::default()
    })
    .await;

    let out = run_cli(
        &home,
        vec![
            "translate".into(),
            srt_path.display().to_string(),
            "-t".into(),
            "Spanish".into(),
            "--base-url".into(),
            server.base_url.clone(),
            "--no-guidance".into(),
        ],
    )
    .await;
    assert!(
        out.status.success(),
        "translate --no-guidance failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );

    let prompts = server.user_prompts();
    assert_eq!(prompts.len(), 2);
    assert!(!prompts[0].contains("### GUIDANCE"));
    assert!(!prompts[1].contains("### GUIDANCE"));

    let rendered = fs::read_to_string(work.join("ep.spanish.srt")).expect("read output");
    assert!(rendered.contains("TR[1] <i>Hello</i>"));
    assert!(rendered.contains("Mundo"));

    server.shutdown().await;
}
