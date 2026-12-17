use std::future::Future;
use std::path::{Component, Path, PathBuf};
use std::process::Stdio;

use serde::Deserialize;
use tokio::io::{AsyncRead, AsyncReadExt};
use tokio::process::{Child, Command};
use tokio_util::sync::CancellationToken;

use crate::domain::SubtitleFormat;
use crate::error::MediaError;

/// Bounded maximum bytes read from `ffprobe` / `ffmpeg` stdout or stderr (`1 MiB`).
pub const MAX_MEDIA_STDIO_BYTES: u64 = 1024 * 1024;

/// Subtitle extraction codec mode passed to `ffmpeg -c:s`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SubtitleCodecMode {
    Copy,
    Srt,
}

impl SubtitleCodecMode {
    /// Returns the CLI argument passed to `ffmpeg -c:s`.
    #[must_use]
    pub const fn ffmpeg_codec_arg(self) -> &'static str {
        match self {
            Self::Copy => "copy",
            Self::Srt => "srt",
        }
    }
}

/// Extracted temporary subtitle file kept alive until dropped.
#[derive(Debug)]
pub struct ExtractedSubtitle {
    pub format: SubtitleFormat,
    temp_path: tempfile::TempPath,
}

impl ExtractedSubtitle {
    /// Creates an [`ExtractedSubtitle`] from a subtitle format and RAII [`tempfile::TempPath`].
    #[must_use]
    pub fn new(format: SubtitleFormat, temp_path: tempfile::TempPath) -> Self {
        Self { format, temp_path }
    }

    /// Returns the filesystem path to the extracted temporary subtitle file.
    #[must_use]
    pub fn path(&self) -> &Path {
        self.temp_path.as_ref()
    }
}

/// Abstraction over extracting the first subtitle stream from a video container.
pub trait SubtitleExtractor: Send + Sync {
    /// Probes `video_path` and extracts subtitle stream `s:0` into a temporary file.
    fn extract_first_subtitle(
        &self,
        video_path: &Path,
        cancel: &CancellationToken,
    ) -> impl Future<Output = Result<ExtractedSubtitle, MediaError>> + Send;
}

/// `ffmpeg` / `ffprobe`-backed [`SubtitleExtractor`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FfmpegExtractor {
    ffmpeg_bin: PathBuf,
    ffprobe_bin: PathBuf,
}

impl Default for FfmpegExtractor {
    fn default() -> Self {
        Self::new()
    }
}

impl FfmpegExtractor {
    /// Creates an extractor invoking `ffmpeg` and `ffprobe` from `PATH`.
    #[must_use]
    pub fn new() -> Self {
        Self {
            ffmpeg_bin: PathBuf::from("ffmpeg"),
            ffprobe_bin: PathBuf::from("ffprobe"),
        }
    }

    /// Creates an extractor using explicit `ffmpeg` and `ffprobe` executable paths.
    #[must_use]
    pub fn with_binaries(ffmpeg_bin: impl Into<PathBuf>, ffprobe_bin: impl Into<PathBuf>) -> Self {
        Self {
            ffmpeg_bin: ffmpeg_bin.into(),
            ffprobe_bin: ffprobe_bin.into(),
        }
    }

    async fn check_ffmpeg_available(&self, cancel: &CancellationToken) -> Result<(), MediaError> {
        let mut cmd = Command::new(&self.ffmpeg_bin);
        cmd.arg("-version")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .kill_on_drop(true);

        let mut child = cmd.spawn().map_err(|err| MediaError::ToolUnavailable {
            tool: "ffmpeg".to_owned(),
            reason: err.to_string(),
        })?;

        let status = wait_child_cancellable(&mut child, Path::new("ffmpeg"), cancel).await?;
        if !status.success() {
            return Err(MediaError::ToolUnavailable {
                tool: "ffmpeg".to_owned(),
                reason: format!("`ffmpeg -version` exited with status {:?}", status.code()),
            });
        }
        Ok(())
    }

    async fn probe_first_subtitle_codec(
        &self,
        video_path: &Path,
        safe_video: &Path,
        cancel: &CancellationToken,
    ) -> Result<String, MediaError> {
        let mut cmd = Command::new(&self.ffprobe_bin);
        cmd.args([
            "-nostdin",
            "-v",
            "error",
            "-select_streams",
            "s:0",
            "-show_entries",
            "stream=codec_name",
            "-of",
            "json",
            "-i",
        ])
        .arg(safe_video)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);

        let mut child = cmd.spawn().map_err(|err| MediaError::ToolUnavailable {
            tool: "ffprobe".to_owned(),
            reason: err.to_string(),
        })?;

        let stdout = child.stdout.take().expect("piped ffprobe stdout");
        let stderr = child.stderr.take().expect("piped ffprobe stderr");

        let (stdout_bytes, stderr_bytes) = tokio::select! {
            biased;
            () = cancel.cancelled() => {
                reap_child(&mut child).await;
                return Err(MediaError::Cancelled);
            }
            io_res = async {
                tokio::try_join!(
                    read_bounded_stdio(stdout, "ffprobe", MAX_MEDIA_STDIO_BYTES),
                    read_bounded_stdio(stderr, "ffprobe", MAX_MEDIA_STDIO_BYTES),
                )
            } => match io_res {
                Ok(pair) => pair,
                Err(err) => {
                    reap_child(&mut child).await;
                    return Err(err);
                }
            }
        };

        let status = wait_child_cancellable(&mut child, video_path, cancel).await?;
        if !status.success() {
            return Err(MediaError::FfmpegFailed {
                tool: "ffprobe".to_owned(),
                path: video_path.to_path_buf(),
                status: status.code(),
                detail: String::from_utf8_lossy(&stderr_bytes).trim().to_owned(),
            });
        }

        parse_ffprobe_codec(&stdout_bytes, video_path)
    }

    async fn run_ffmpeg_extract(
        &self,
        video_path: &Path,
        safe_video: &Path,
        safe_temp: &Path,
        codec_mode: SubtitleCodecMode,
        cancel: &CancellationToken,
    ) -> Result<(), MediaError> {
        let mut cmd = Command::new(&self.ffmpeg_bin);
        cmd.args(["-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-i"])
            .arg(safe_video)
            .args(["-map", "0:s:0", "-c:s", codec_mode.ffmpeg_codec_arg()])
            .arg(safe_temp)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .kill_on_drop(true);

        let mut child = cmd.spawn().map_err(|err| MediaError::ToolUnavailable {
            tool: "ffmpeg".to_owned(),
            reason: err.to_string(),
        })?;

        let stderr = child.stderr.take().expect("piped ffmpeg stderr");
        let stderr_bytes = tokio::select! {
            biased;
            () = cancel.cancelled() => {
                reap_child(&mut child).await;
                return Err(MediaError::Cancelled);
            }
            io_res = read_bounded_stdio(stderr, "ffmpeg", MAX_MEDIA_STDIO_BYTES) => match io_res {
                Ok(bytes) => bytes,
                Err(err) => {
                    reap_child(&mut child).await;
                    return Err(err);
                }
            }
        };

        let status = wait_child_cancellable(&mut child, video_path, cancel).await?;
        if !status.success() {
            return Err(MediaError::FfmpegFailed {
                tool: "ffmpeg".to_owned(),
                path: video_path.to_path_buf(),
                status: status.code(),
                detail: String::from_utf8_lossy(&stderr_bytes).trim().to_owned(),
            });
        }
        Ok(())
    }
}

impl SubtitleExtractor for FfmpegExtractor {
    async fn extract_first_subtitle(
        &self,
        video_path: &Path,
        cancel: &CancellationToken,
    ) -> Result<ExtractedSubtitle, MediaError> {
        if cancel.is_cancelled() {
            return Err(MediaError::Cancelled);
        }

        let meta = std::fs::metadata(video_path).map_err(|source| MediaError::Io {
            path: video_path.to_path_buf(),
            source,
        })?;
        if !meta.is_file() {
            return Err(MediaError::NotRegularFile(video_path.to_path_buf()));
        }

        self.check_ffmpeg_available(cancel).await?;

        let safe_video = safe_media_input_arg(video_path);
        let codec_name = self
            .probe_first_subtitle_codec(video_path, &safe_video, cancel)
            .await?;
        let (sub_format, codec_mode) = codec_to_extraction_spec(&codec_name, video_path)?;

        let video_dir = normalize_parent_dir(video_path);
        let suffix = format!(".{}", sub_format.extension());
        let temp_path = tempfile::Builder::new()
            .prefix(".locosub-extract-")
            .suffix(&suffix)
            .tempfile_in(video_dir)
            .map_err(|source| MediaError::Io {
                path: video_dir.to_path_buf(),
                source,
            })?
            .into_temp_path();

        let safe_temp = safe_media_input_arg(temp_path.as_ref());
        self.run_ffmpeg_extract(video_path, &safe_video, &safe_temp, codec_mode, cancel)
            .await?;

        Ok(ExtractedSubtitle::new(sub_format, temp_path))
    }
}

#[derive(Debug, Deserialize)]
struct FfprobeProbe {
    streams: Vec<FfprobeStream>,
}

#[derive(Debug, Deserialize)]
struct FfprobeStream {
    #[serde(default)]
    codec_name: Option<String>,
}

/// Parses `ffprobe -of json` output for stream `s:0` and returns its `codec_name`.
///
/// # Errors
/// Returns [`MediaError::InvalidProbeOutput`] if the JSON cannot be parsed,
/// [`MediaError::NoSubtitleStream`] if `streams` is empty, or
/// [`MediaError::UnsupportedSubtitleCodec`] if `codec_name` is missing or empty.
pub fn parse_ffprobe_codec(raw_json: &[u8], video_path: &Path) -> Result<String, MediaError> {
    let probe: FfprobeProbe =
        serde_json::from_slice(raw_json).map_err(|err| MediaError::InvalidProbeOutput {
            path: video_path.to_path_buf(),
            reason: err.to_string(),
        })?;

    let Some(first) = probe.streams.into_iter().next() else {
        return Err(MediaError::NoSubtitleStream(video_path.to_path_buf()));
    };

    let codec = first.codec_name.unwrap_or_default().trim().to_owned();
    if codec.is_empty() {
        return Err(MediaError::UnsupportedSubtitleCodec {
            path: video_path.to_path_buf(),
            codec: "<missing>".to_owned(),
        });
    }

    Ok(codec)
}

/// Maps an `ffprobe` subtitle `codec_name` to a [`SubtitleFormat`] and `ffmpeg -c:s` mode.
///
/// # Errors
/// Returns [`MediaError::UnsupportedSubtitleCodec`] for bitmap or unsupported codecs.
pub fn codec_to_extraction_spec(
    codec_name: &str,
    video_path: &Path,
) -> Result<(SubtitleFormat, SubtitleCodecMode), MediaError> {
    let trimmed = codec_name.trim();
    match trimmed.to_ascii_lowercase().as_str() {
        "ass" => Ok((SubtitleFormat::Ass, SubtitleCodecMode::Copy)),
        "ssa" => Ok((SubtitleFormat::Ssa, SubtitleCodecMode::Copy)),
        "subrip" | "srt" => Ok((SubtitleFormat::Srt, SubtitleCodecMode::Copy)),
        "mov_text" => Ok((SubtitleFormat::Srt, SubtitleCodecMode::Srt)),
        _ => Err(MediaError::UnsupportedSubtitleCodec {
            path: video_path.to_path_buf(),
            codec: trimmed.to_owned(),
        }),
    }
}

/// Normalizes a media path passed to `ffmpeg`/`ffprobe` to avoid option or protocol injection.
///
/// Attempts `std::fs::canonicalize(path)` first; otherwise prepends `.` to any relative path
/// not already starting with `.` (`CurDir`) or `..` (`ParentDir`).
#[must_use]
pub fn safe_media_input_arg(path: &Path) -> PathBuf {
    if let Ok(canon) = std::fs::canonicalize(path) {
        return canon;
    }

    match path.components().next() {
        Some(
            Component::CurDir | Component::ParentDir | Component::RootDir | Component::Prefix(_),
        ) => path.to_path_buf(),
        _ => Path::new(".").join(path),
    }
}

fn normalize_parent_dir(path: &Path) -> &Path {
    match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    }
}

async fn read_bounded_stdio<R: AsyncRead + Unpin>(
    reader: R,
    tool: &str,
    max_bytes: u64,
) -> Result<Vec<u8>, MediaError> {
    let mut buf = Vec::new();
    let limit = max_bytes.saturating_add(1);
    reader
        .take(limit)
        .read_to_end(&mut buf)
        .await
        .map_err(|source| MediaError::Io {
            path: PathBuf::from(tool),
            source,
        })?;

    if u64::try_from(buf.len()).unwrap_or(u64::MAX) > max_bytes {
        return Err(MediaError::OutputTooLarge {
            tool: tool.to_owned(),
            max_bytes,
        });
    }

    Ok(buf)
}

async fn wait_child_cancellable(
    child: &mut Child,
    context_path: &Path,
    cancel: &CancellationToken,
) -> Result<std::process::ExitStatus, MediaError> {
    tokio::select! {
        biased;
        () = cancel.cancelled() => {
            reap_child(child).await;
            Err(MediaError::Cancelled)
        }
        wait_res = child.wait() => wait_res.map_err(|source| MediaError::Io {
            path: context_path.to_path_buf(),
            source,
        }),
    }
}

async fn reap_child(child: &mut Child) {
    let _ = child.kill().await;
    let _ = child.wait().await;
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use tempfile::TempDir;

    use super::*;

    #[test]
    fn parse_ffprobe_codec_handles_valid_empty_missing_and_invalid_json() {
        let video = Path::new("movie.mkv");

        assert_eq!(
            parse_ffprobe_codec(br#"{"streams":[{"codec_name":"ass"}]}"#, video)
                .expect("valid ass"),
            "ass"
        );
        assert_eq!(
            parse_ffprobe_codec(br#"{"streams":[{"codec_name":"  mov_text  "}]}"#, video)
                .expect("trimmed mov_text"),
            "mov_text"
        );

        assert!(matches!(
            parse_ffprobe_codec(br#"{"streams":[]}"#, video),
            Err(MediaError::NoSubtitleStream(ref p)) if p == video
        ));
        assert!(matches!(
            parse_ffprobe_codec(br#"{"streams":[{}]}"#, video),
            Err(MediaError::UnsupportedSubtitleCodec { ref codec, .. }) if codec == "<missing>"
        ));
        assert!(matches!(
            parse_ffprobe_codec(br#"{"streams":[{"codec_name":"   "}]}"#, video),
            Err(MediaError::UnsupportedSubtitleCodec { ref codec, .. }) if codec == "<missing>"
        ));
        assert!(matches!(
            parse_ffprobe_codec(b"not json", video),
            Err(MediaError::InvalidProbeOutput { .. })
        ));
        assert!(matches!(
            parse_ffprobe_codec(b"{}", video),
            Err(MediaError::InvalidProbeOutput { .. })
        ));
    }

    #[test]
    fn codec_to_extraction_spec_maps_supported_and_rejects_unsupported() {
        let video = Path::new("movie.mkv");

        assert_eq!(
            codec_to_extraction_spec("ass", video).expect("ass"),
            (SubtitleFormat::Ass, SubtitleCodecMode::Copy)
        );
        assert_eq!(
            codec_to_extraction_spec("ASS", video).expect("ASS"),
            (SubtitleFormat::Ass, SubtitleCodecMode::Copy)
        );
        assert_eq!(
            codec_to_extraction_spec("ssa", video).expect("ssa"),
            (SubtitleFormat::Ssa, SubtitleCodecMode::Copy)
        );
        assert_eq!(
            codec_to_extraction_spec("subrip", video).expect("subrip"),
            (SubtitleFormat::Srt, SubtitleCodecMode::Copy)
        );
        assert_eq!(
            codec_to_extraction_spec("srt", video).expect("srt"),
            (SubtitleFormat::Srt, SubtitleCodecMode::Copy)
        );
        assert_eq!(
            codec_to_extraction_spec("mov_text", video).expect("mov_text"),
            (SubtitleFormat::Srt, SubtitleCodecMode::Srt)
        );

        for unsupported in [
            "hdmv_pgs_subtitle",
            "dvd_subtitle",
            "dvb_subtitle",
            "webvtt",
            "xsub",
            "",
        ] {
            assert!(
                matches!(
                    codec_to_extraction_spec(unsupported, video),
                    Err(MediaError::UnsupportedSubtitleCodec { .. })
                ),
                "expected UnsupportedSubtitleCodec for '{unsupported}'"
            );
        }
    }

    #[test]
    fn safe_media_input_arg_canonicalizes_existing_and_prefixes_relative_specials() {
        let dir = TempDir::new().expect("temp dir");
        let existing = dir.path().join("-existing movie.mkv");
        std::fs::write(&existing, b"stub").expect("write");
        let safe_existing = safe_media_input_arg(&existing);
        assert!(safe_existing.is_absolute());
        assert_eq!(
            safe_existing,
            std::fs::canonicalize(&existing).expect("canonicalize")
        );

        assert_eq!(
            safe_media_input_arg(Path::new("-evil.mkv")),
            PathBuf::from("./-evil.mkv")
        );
        assert_eq!(
            safe_media_input_arg(Path::new("ep:1.mkv")),
            PathBuf::from("./ep:1.mkv")
        );
        assert_eq!(
            safe_media_input_arg(Path::new("ep:1/movie.mkv")),
            PathBuf::from("./ep:1/movie.mkv")
        );
        assert_eq!(
            safe_media_input_arg(Path::new("./ok.mkv")),
            PathBuf::from("./ok.mkv")
        );
        assert_eq!(
            safe_media_input_arg(Path::new("../ok.mkv")),
            PathBuf::from("../ok.mkv")
        );
        assert_eq!(
            safe_media_input_arg(Path::new("/nonexistent/ep:1.mkv")),
            PathBuf::from("/nonexistent/ep:1.mkv")
        );
    }

    #[tokio::test]
    async fn read_bounded_stdio_enforces_exact_cap_vs_cap_plus_one() {
        let exact = vec![b'a'; 64];
        let ok = read_bounded_stdio(Cursor::new(exact.clone()), "ffprobe", 64)
            .await
            .expect("exact cap passes");
        assert_eq!(ok.len(), 64);

        let too_big = vec![b'a'; 65];
        let err = read_bounded_stdio(Cursor::new(too_big), "ffprobe", 64)
            .await
            .expect_err("cap + 1 fails");
        assert!(matches!(
            err,
            MediaError::OutputTooLarge {
                ref tool,
                max_bytes: 64
            } if tool == "ffprobe"
        ));
    }

    #[tokio::test]
    async fn extract_fails_fast_on_precancelled_missing_and_directory_inputs() {
        let dir = TempDir::new().expect("temp dir");
        let video = dir.path().join("movie.mkv");
        std::fs::write(&video, b"fake").expect("write");

        let extractor =
            FfmpegExtractor::with_binaries("/nonexistent/ffmpeg", "/nonexistent/ffprobe");

        // Pre-cancelled token short-circuits immediately.
        let cancelled = CancellationToken::new();
        cancelled.cancel();
        assert!(matches!(
            extractor.extract_first_subtitle(&video, &cancelled).await,
            Err(MediaError::Cancelled)
        ));

        // Missing file returns MediaError::Io.
        let missing = dir.path().join("missing.mkv");
        assert!(matches!(
            extractor
                .extract_first_subtitle(&missing, &CancellationToken::new())
                .await,
            Err(MediaError::Io { .. })
        ));

        // Directory returns MediaError::NotRegularFile.
        assert!(matches!(
            extractor
                .extract_first_subtitle(dir.path(), &CancellationToken::new())
                .await,
            Err(MediaError::NotRegularFile(ref p)) if p == dir.path()
        ));
    }

    #[cfg(unix)]
    mod unix_script_tests {
        use std::os::unix::fs::PermissionsExt;
        use std::time::Duration;

        use super::*;

        fn write_executable(dir: &Path, name: &str, body: &str) -> PathBuf {
            let path = dir.join(name);
            std::fs::write(&path, body).expect("write script");
            let mut perms = std::fs::metadata(&path).expect("meta").permissions();
            perms.set_mode(0o755);
            std::fs::set_permissions(&path, perms).expect("chmod");
            path
        }

        #[tokio::test]
        async fn missing_ffmpeg_and_ffprobe_fail_with_tool_unavailable() {
            let dir = TempDir::new().expect("temp dir");
            let video = dir.path().join("movie.mkv");
            std::fs::write(&video, b"stub").expect("write");

            let missing_ffmpeg = FfmpegExtractor::with_binaries(
                dir.path().join("no-ffmpeg"),
                dir.path().join("no-ffprobe"),
            );
            assert!(matches!(
                missing_ffmpeg
                    .extract_first_subtitle(&video, &CancellationToken::new())
                    .await,
                Err(MediaError::ToolUnavailable { ref tool, .. }) if tool == "ffmpeg"
            ));

            let ok_ffmpeg = write_executable(dir.path(), "ffmpeg", "#!/bin/sh\nexit 0\n");
            let missing_ffprobe =
                FfmpegExtractor::with_binaries(&ok_ffmpeg, dir.path().join("no-ffprobe"));
            assert!(matches!(
                missing_ffprobe
                    .extract_first_subtitle(&video, &CancellationToken::new())
                    .await,
                Err(MediaError::ToolUnavailable { ref tool, .. }) if tool == "ffprobe"
            ));
        }

        #[tokio::test]
        async fn extracts_into_same_dir_temp_path_and_cleans_up_on_drop_and_error() {
            let dir = TempDir::new().expect("temp dir");
            let bin_dir = dir.path().join("bin");
            let work_dir = dir.path().join("my show");
            std::fs::create_dir_all(&bin_dir).expect("mkdir bin");
            std::fs::create_dir_all(&work_dir).expect("mkdir work");

            let video = work_dir.join("-pilot:ep1.mkv");
            std::fs::write(&video, b"stub video").expect("write video");
            let args_log = dir.path().join("ffmpeg_args.txt");

            let ffprobe = write_executable(
                &bin_dir,
                "ffprobe",
                "#!/bin/sh\nprintf '{\"streams\":[{\"codec_name\":\"mov_text\"}]}'\n",
            );
            let ffmpeg = write_executable(
                &bin_dir,
                "ffmpeg",
                &format!(
                    "#!/bin/sh\n\
                     if [ \"$1\" = \"-version\" ]; then exit 0; fi\n\
                     printf '%s\\n' \"$@\" > \"{}\"\n\
                     last=\"\"\n\
                     for arg in \"$@\"; do last=\"$arg\"; done\n\
                     printf '1\\n00:00:01,000 --> 00:00:02,000\\nHello\\n' > \"$last\"\n",
                    args_log.display()
                ),
            );

            let extractor = FfmpegExtractor::with_binaries(&ffmpeg, &ffprobe);
            let extracted = extractor
                .extract_first_subtitle(&video, &CancellationToken::new())
                .await
                .expect("extract succeeds");

            assert_eq!(extracted.format, SubtitleFormat::Srt);
            let temp_file_path = extracted.path().to_path_buf();
            assert!(temp_file_path.exists());
            assert_eq!(
                temp_file_path.parent(),
                Some(work_dir.as_path()),
                "temp subtitle must be created in video directory"
            );
            assert_eq!(
                temp_file_path.extension().and_then(|e| e.to_str()),
                Some("srt")
            );
            assert_eq!(
                std::fs::read_to_string(&temp_file_path).expect("read temp"),
                "1\n00:00:01,000 --> 00:00:02,000\nHello\n"
            );

            // Verify mov_text mapped to `-c:s srt`.
            let logged_args = std::fs::read_to_string(&args_log).expect("read args log");
            assert!(logged_args.contains("-c:s\nsrt\n"));

            // Dropping ExtractedSubtitle deletes the temp file.
            drop(extracted);
            assert!(!temp_file_path.exists());

            // Failing ffmpeg cleans up its TempPath and leaves zero `.locosub-extract-*` files.
            let failing_ffmpeg = write_executable(
                &bin_dir,
                "ffmpeg-fail",
                "#!/bin/sh\n\
                 if [ \"$1\" = \"-version\" ]; then exit 0; fi\n\
                 echo 'corrupt stream' >&2\n\
                 exit 1\n",
            );
            let failing_extractor = FfmpegExtractor::with_binaries(&failing_ffmpeg, &ffprobe);
            let err = failing_extractor
                .extract_first_subtitle(&video, &CancellationToken::new())
                .await
                .expect_err("failing ffmpeg returns FfmpegFailed");
            assert!(matches!(
                err,
                MediaError::FfmpegFailed {
                    ref tool,
                    status: Some(1),
                    ref detail,
                    ..
                } if tool == "ffmpeg" && detail.contains("corrupt stream")
            ));

            let leftover: Vec<_> = std::fs::read_dir(&work_dir)
                .expect("read work_dir")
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
        async fn cancellation_reaps_child_and_cleans_up_temp_file() {
            let dir = TempDir::new().expect("temp dir");
            let bin_dir = dir.path().join("bin");
            let work_dir = dir.path().join("work");
            std::fs::create_dir_all(&bin_dir).expect("mkdir bin");
            std::fs::create_dir_all(&work_dir).expect("mkdir work");

            let video = work_dir.join("movie.mkv");
            std::fs::write(&video, b"stub").expect("write");

            let ffprobe = write_executable(
                &bin_dir,
                "ffprobe",
                "#!/bin/sh\nprintf '{\"streams\":[{\"codec_name\":\"ass\"}]}'\n",
            );
            let ffmpeg = write_executable(
                &bin_dir,
                "ffmpeg",
                "#!/bin/sh\n\
                 if [ \"$1\" = \"-version\" ]; then exit 0; fi\n\
                 sleep 10\n",
            );

            let extractor = FfmpegExtractor::with_binaries(&ffmpeg, &ffprobe);
            let cancel = CancellationToken::new();
            let cancel_clone = cancel.clone();
            tokio::spawn(async move {
                tokio::time::sleep(Duration::from_millis(40)).await;
                cancel_clone.cancel();
            });

            let err = extractor
                .extract_first_subtitle(&video, &cancel)
                .await
                .expect_err("must cancel");
            assert!(matches!(err, MediaError::Cancelled));

            let leftover: Vec<_> = std::fs::read_dir(&work_dir)
                .expect("read work_dir")
                .filter_map(Result::ok)
                .filter(|e| {
                    e.file_name()
                        .to_string_lossy()
                        .starts_with(".locosub-extract-")
                })
                .collect();
            assert!(leftover.is_empty(), "temp file leaked: {leftover:?}");
        }
    }
}
