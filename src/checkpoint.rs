use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::io::Write as _;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::domain::{CueIndex, ModelId, Sha256Hex, SkipStyles, SourceLang, TargetLang};
use crate::error::{AtomicWriteError, CheckpointError};
use crate::subtitle::TranslatableCue;

/// Current JSONL checkpoint schema version.
pub const CHECKPOINT_SCHEMA_VERSION: u32 = 1;

/// Immutable fingerprint identifying the inputs and parameters of a translation run.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RunFingerprint {
    pub input_sha256: Sha256Hex,
    pub encoding: String,
    pub target: TargetLang,
    pub source: Option<SourceLang>,
    pub model: ModelId,
    pub context_sha256: Sha256Hex,
    pub skip_styles: SkipStyles,
}

impl RunFingerprint {
    /// Checks equality against `actual`, returning a detailed [`CheckpointError::FingerprintMismatch`]
    /// naming the first differing field.
    ///
    /// # Errors
    /// Returns [`CheckpointError::FingerprintMismatch`] if any field differs.
    pub fn verify_matches(&self, actual: &Self) -> Result<(), CheckpointError> {
        if self.input_sha256 != actual.input_sha256 {
            return Err(mismatch(
                "input_sha256",
                &self.input_sha256,
                &actual.input_sha256,
            ));
        }
        if self.encoding != actual.encoding {
            return Err(mismatch("encoding", &self.encoding, &actual.encoding));
        }
        if self.target != actual.target {
            return Err(mismatch("target", &self.target, &actual.target));
        }
        if self.source != actual.source {
            let expected = self.source.as_ref().map_or("<none>", SourceLang::as_str);
            let found = actual.source.as_ref().map_or("<none>", SourceLang::as_str);
            return Err(mismatch("source", expected, found));
        }
        if self.model != actual.model {
            return Err(mismatch("model", &self.model, &actual.model));
        }
        if self.context_sha256 != actual.context_sha256 {
            return Err(mismatch(
                "context_sha256",
                &self.context_sha256,
                &actual.context_sha256,
            ));
        }
        if self.skip_styles != actual.skip_styles {
            let expected = self.skip_styles.as_slice().join(",");
            let found = actual.skip_styles.as_slice().join(",");
            return Err(mismatch("skip_styles", &expected, &found));
        }
        Ok(())
    }
}

fn mismatch(
    field: &str,
    expected: &(impl ToString + ?Sized),
    actual: &(impl ToString + ?Sized),
) -> CheckpointError {
    CheckpointError::FingerprintMismatch {
        field: field.to_owned(),
        expected: expected.to_string(),
        actual: actual.to_string(),
    }
}

// ---------------------------------------------------------------------------
// JSONL wire schema
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct HeaderRecord {
    v: u32,
    input_sha256: Sha256Hex,
    encoding: String,
    target: TargetLang,
    source: Option<SourceLang>,
    model: ModelId,
    context_sha256: Sha256Hex,
    skip_styles: SkipStyles,
}

impl HeaderRecord {
    fn from_fingerprint(fingerprint: RunFingerprint) -> Self {
        Self {
            v: CHECKPOINT_SCHEMA_VERSION,
            input_sha256: fingerprint.input_sha256,
            encoding: fingerprint.encoding,
            target: fingerprint.target,
            source: fingerprint.source,
            model: fingerprint.model,
            context_sha256: fingerprint.context_sha256,
            skip_styles: fingerprint.skip_styles,
        }
    }

    fn into_fingerprint(self) -> RunFingerprint {
        RunFingerprint {
            input_sha256: self.input_sha256,
            encoding: self.encoding,
            target: self.target,
            source: self.source,
            model: self.model,
            context_sha256: self.context_sha256,
            skip_styles: self.skip_styles,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct CueRecord {
    idx: CueIndex,
    src_sha256: Sha256Hex,
    text: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum WireRecord {
    Header(HeaderRecord),
    Cue(CueRecord),
}

// ---------------------------------------------------------------------------
// Cross-platform atomic writer
// ---------------------------------------------------------------------------

/// Writes `bytes` atomically to `dest_path` using a same-directory temp file,
/// `sync_all`, and atomic replace (`persist`).
///
/// Fails fast if `dest_path`'s parent directory does not exist (never silently `mkdir -p`),
/// and cleans up any temporary file on error via RAII.
///
/// # Errors
/// Returns [`AtomicWriteError::MissingParentDirectory`] if the parent directory does not exist,
/// or [`AtomicWriteError::Io`] on write, sync, or persist failure.
pub fn write_atomic(dest_path: &Path, bytes: &[u8]) -> Result<(), AtomicWriteError> {
    let parent = match dest_path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };

    if !parent.is_dir() {
        return Err(AtomicWriteError::MissingParentDirectory(
            parent.to_path_buf(),
        ));
    }

    let mut tmp = tempfile::Builder::new()
        .make_in(parent, |path| {
            OpenOptions::new().write(true).create_new(true).open(path)
        })
        .map_err(|source| AtomicWriteError::Io {
            path: dest_path.to_path_buf(),
            source,
        })?;

    tmp.write_all(bytes)
        .and_then(|()| tmp.as_file().sync_all())
        .map_err(|source| AtomicWriteError::Io {
            path: dest_path.to_path_buf(),
            source,
        })?;

    tmp.persist(dest_path).map_err(|err| AtomicWriteError::Io {
        path: dest_path.to_path_buf(),
        source: err.error,
    })?;

    Ok(())
}

// ---------------------------------------------------------------------------
// Pure JSONL parser & cue validator
// ---------------------------------------------------------------------------

struct ParsedCheckpoint {
    header: HeaderRecord,
    cues: Vec<CueRecord>,
    /// Truncation offset (byte index right after last `\n`) if an incomplete trailing cue line was recovered.
    truncate_to: Option<usize>,
    /// True if a valid trailing cue line existed without a terminating `\n`.
    needs_trailing_newline: bool,
    warnings: Vec<String>,
}

fn parse_header_line(raw_line: &[u8]) -> Result<HeaderRecord, CheckpointError> {
    let trimmed = raw_line.strip_suffix(b"\r").unwrap_or(raw_line);
    let line_str = std::str::from_utf8(trimmed)
        .map_err(|err| CheckpointError::CorruptHeader(format!("invalid UTF-8: {err}")))?;

    let val: serde_json::Value = serde_json::from_str(line_str)
        .map_err(|err| CheckpointError::CorruptHeader(format!("invalid JSON: {err}")))?;

    let obj = val
        .as_object()
        .ok_or_else(|| CheckpointError::CorruptHeader("header must be a JSON object".to_owned()))?;

    if obj.get("type").and_then(serde_json::Value::as_str) != Some("header") {
        return Err(CheckpointError::CorruptHeader(
            "line 1 must have type \"header\"".to_owned(),
        ));
    }

    let version_u64 = obj
        .get("v")
        .and_then(serde_json::Value::as_u64)
        .ok_or_else(|| {
            CheckpointError::CorruptHeader("header missing integer field 'v'".to_owned())
        })?;

    let version =
        u32::try_from(version_u64).map_err(|_| CheckpointError::UnsupportedVersion(u32::MAX))?;
    if version != CHECKPOINT_SCHEMA_VERSION {
        return Err(CheckpointError::UnsupportedVersion(version));
    }

    match serde_json::from_value::<WireRecord>(val) {
        Ok(WireRecord::Header(header)) => Ok(header),
        Ok(WireRecord::Cue(_)) => Err(CheckpointError::CorruptHeader(
            "line 1 must be a header record".to_owned(),
        )),
        Err(err) => Err(CheckpointError::CorruptHeader(err.to_string())),
    }
}

fn parse_cue_line(raw_line: &[u8], line_num: usize) -> Result<CueRecord, CheckpointError> {
    let trimmed = raw_line.strip_suffix(b"\r").unwrap_or(raw_line);
    let line_str = std::str::from_utf8(trimmed).map_err(|err| CheckpointError::CorruptLine {
        line: line_num,
        reason: format!("invalid UTF-8: {err}"),
    })?;

    match serde_json::from_str::<WireRecord>(line_str) {
        Ok(WireRecord::Cue(cue)) => Ok(cue),
        Ok(WireRecord::Header(_)) => Err(CheckpointError::CorruptLine {
            line: line_num,
            reason: "unexpected header record after line 1".to_owned(),
        }),
        Err(err) => Err(CheckpointError::CorruptLine {
            line: line_num,
            reason: err.to_string(),
        }),
    }
}

fn parse_checkpoint_bytes(
    bytes: &[u8],
    allow_incomplete_tail: bool,
) -> Result<ParsedCheckpoint, CheckpointError> {
    if bytes.is_empty() {
        return Err(CheckpointError::CorruptHeader(
            "checkpoint file is empty".to_owned(),
        ));
    }

    let Some(first_nl) = bytes.iter().position(|&b| b == b'\n') else {
        return Err(CheckpointError::CorruptHeader(
            "checkpoint header line is truncated (missing trailing newline)".to_owned(),
        ));
    };

    let header = parse_header_line(&bytes[..first_nl])?;
    let mut cues = Vec::new();
    let mut warnings = Vec::new();
    let mut truncate_to = None;
    let mut needs_trailing_newline = false;

    let mut pos = first_nl + 1;
    let mut line_num = 2_usize;

    while pos < bytes.len() {
        if let Some(rel_nl) = bytes[pos..].iter().position(|&b| b == b'\n') {
            let line_end = pos + rel_nl;
            let cue = parse_cue_line(&bytes[pos..line_end], line_num)?;
            cues.push(cue);
            pos = line_end + 1;
            line_num += 1;
        } else {
            // Trailing line without a terminating `\n` (possible mid-write crash artifact).
            match parse_cue_line(&bytes[pos..], line_num) {
                Ok(cue) => {
                    if !allow_incomplete_tail {
                        return Err(CheckpointError::CorruptLine {
                            line: line_num,
                            reason: "trailing checkpoint record is missing terminating newline"
                                .to_owned(),
                        });
                    }
                    cues.push(cue);
                    needs_trailing_newline = true;
                }
                Err(err) if allow_incomplete_tail => {
                    warnings.push(format!(
                        "recovered from truncated trailing checkpoint line {line_num}: {err}"
                    ));
                    truncate_to = Some(pos);
                }
                Err(err) => return Err(err),
            }
            break;
        }
    }

    Ok(ParsedCheckpoint {
        header,
        cues,
        truncate_to,
        needs_trailing_newline,
        warnings,
    })
}

fn validate_cue_records(
    records: Vec<CueRecord>,
    translatable_cues: &[TranslatableCue],
    total_doc_cues: usize,
) -> Result<HashMap<CueIndex, String>, CheckpointError> {
    let cue_map: HashMap<CueIndex, &TranslatableCue> = translatable_cues
        .iter()
        .map(|cue| (cue.cue_index, cue))
        .collect();

    let mut translations = HashMap::with_capacity(translatable_cues.len());
    for record in records {
        if record.idx.get() >= total_doc_cues {
            return Err(CheckpointError::OutOfBoundsCueIndex {
                idx: record.idx,
                len: total_doc_cues,
            });
        }
        let Some(expected_cue) = cue_map.get(&record.idx) else {
            return Err(CheckpointError::NonTranslatableCueIndex(record.idx));
        };
        if record.src_sha256 != expected_cue.raw_sha256 {
            return Err(CheckpointError::SourceHashMismatch { idx: record.idx });
        }
        // Last-write-wins for idempotent duplicate cue records.
        translations.insert(record.idx, record.text);
    }

    Ok(translations)
}

// ---------------------------------------------------------------------------
// Public Checkpoint types (Resume & Export)
// ---------------------------------------------------------------------------

/// Loaded resume checkpoint handle paired with recovered translations and recovery warnings.
#[derive(Debug)]
pub struct LoadedResumeCheckpoint {
    pub checkpoint: JsonlCheckpoint,
    pub translations: HashMap<CueIndex, String>,
    pub warnings: Vec<String>,
}

/// Verified checkpoint metadata and cue records loaded for `locosub export`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExportCheckpointData {
    pub input_sha256: Sha256Hex,
    pub encoding: String,
    pub target: TargetLang,
    pub source: Option<SourceLang>,
    pub skip_styles: SkipStyles,
    cues: Vec<CueRecord>,
}

impl ExportCheckpointData {
    /// Reads and validates a checkpoint file for `export` without mutating it.
    ///
    /// # Errors
    /// Returns [`CheckpointError::NotFound`] if the file does not exist, or
    /// [`CheckpointError`] on corrupt header/records, unsupported schema version,
    /// truncated trailing line, or `input_sha256` mismatch.
    pub fn load(path: &Path, expected_input_sha256: &Sha256Hex) -> Result<Self, CheckpointError> {
        let bytes = match std::fs::read(path) {
            Ok(bytes) => bytes,
            Err(source) if source.kind() == std::io::ErrorKind::NotFound => {
                return Err(CheckpointError::NotFound(path.to_path_buf()));
            }
            Err(source) => {
                return Err(CheckpointError::Io {
                    path: path.to_path_buf(),
                    source,
                });
            }
        };

        let parsed = parse_checkpoint_bytes(&bytes, false)?;
        if &parsed.header.input_sha256 != expected_input_sha256 {
            return Err(mismatch(
                "input_sha256",
                expected_input_sha256,
                &parsed.header.input_sha256,
            ));
        }

        Ok(Self {
            input_sha256: parsed.header.input_sha256,
            encoding: parsed.header.encoding,
            target: parsed.header.target,
            source: parsed.header.source,
            skip_styles: parsed.header.skip_styles,
            cues: parsed.cues,
        })
    }

    /// Validates all checkpointed cues against `translatable_cues` and enforces
    /// 100% completeness for export.
    ///
    /// # Errors
    /// Returns [`CheckpointError`] on out-of-bounds/non-translatable index,
    /// `src_sha256` mismatch, or missing cues (`IncompleteCheckpoint`).
    pub fn into_verified_translations(
        self,
        translatable_cues: &[TranslatableCue],
        total_doc_cues: usize,
    ) -> Result<HashMap<CueIndex, String>, CheckpointError> {
        let translations = validate_cue_records(self.cues, translatable_cues, total_doc_cues)?;

        let missing_count = translatable_cues
            .iter()
            .filter(|cue| !translations.contains_key(&cue.cue_index))
            .count();

        if missing_count > 0 {
            return Err(CheckpointError::IncompleteCheckpoint { missing_count });
        }

        Ok(translations)
    }
}

/// Append-only crash-safe JSONL checkpoint writer.
#[derive(Debug)]
pub struct JsonlCheckpoint {
    path: PathBuf,
    file: File,
}

impl JsonlCheckpoint {
    /// Atomically creates (or overwrites) a fresh checkpoint file containing only
    /// the schema v1 header line, then opens it for append.
    ///
    /// # Errors
    /// Returns [`CheckpointError`] if serialization, atomic write, or reopening fails.
    pub fn create_fresh(path: &Path, fingerprint: RunFingerprint) -> Result<Self, CheckpointError> {
        let header = WireRecord::Header(HeaderRecord::from_fingerprint(fingerprint));
        let mut line = serde_json::to_string(&header)
            .map_err(|err| CheckpointError::CorruptHeader(err.to_string()))?;
        line.push('\n');

        write_atomic(path, line.as_bytes())?;

        let file = OpenOptions::new()
            .append(true)
            .open(path)
            .map_err(|source| CheckpointError::Io {
                path: path.to_path_buf(),
                source,
            })?;

        Ok(Self {
            path: path.to_path_buf(),
            file,
        })
    }

    /// Opens an existing checkpoint for resume (or creates a fresh one when missing or `no_resume` is true).
    ///
    /// Validates header version and full [`RunFingerprint`] equality, recovers from an
    /// incomplete trailing cue line by truncating back to the last `\n`, and validates
    /// every cue record against `translatable_cues`.
    ///
    /// # Errors
    /// Returns [`CheckpointError`] on corrupt headers, fingerprint mismatch, corrupt
    /// complete lines, invalid cue indices, or `src_sha256` mismatches.
    pub fn open_or_create_resume(
        path: &Path,
        fingerprint: &RunFingerprint,
        translatable_cues: &[TranslatableCue],
        total_doc_cues: usize,
        no_resume: bool,
    ) -> Result<LoadedResumeCheckpoint, CheckpointError> {
        if no_resume {
            let checkpoint = Self::create_fresh(path, fingerprint.clone())?;
            return Ok(LoadedResumeCheckpoint {
                checkpoint,
                translations: HashMap::new(),
                warnings: Vec::new(),
            });
        }

        let bytes = match std::fs::read(path) {
            Ok(bytes) => bytes,
            Err(source) if source.kind() == std::io::ErrorKind::NotFound => {
                let checkpoint = Self::create_fresh(path, fingerprint.clone())?;
                return Ok(LoadedResumeCheckpoint {
                    checkpoint,
                    translations: HashMap::new(),
                    warnings: Vec::new(),
                });
            }
            Err(source) => {
                return Err(CheckpointError::Io {
                    path: path.to_path_buf(),
                    source,
                });
            }
        };

        let parsed = parse_checkpoint_bytes(&bytes, true)?;
        let header_fp = parsed.header.into_fingerprint();
        fingerprint.verify_matches(&header_fp)?;

        let translations = validate_cue_records(parsed.cues, translatable_cues, total_doc_cues)?;

        if let Some(len) = parsed.truncate_to {
            let file = OpenOptions::new()
                .write(true)
                .open(path)
                .map_err(|source| CheckpointError::Io {
                    path: path.to_path_buf(),
                    source,
                })?;
            file.set_len(u64::try_from(len).unwrap_or(u64::MAX))
                .and_then(|()| file.sync_data())
                .map_err(|source| CheckpointError::Io {
                    path: path.to_path_buf(),
                    source,
                })?;
            drop(file);
        }

        let mut file = OpenOptions::new()
            .append(true)
            .open(path)
            .map_err(|source| CheckpointError::Io {
                path: path.to_path_buf(),
                source,
            })?;

        if parsed.needs_trailing_newline {
            file.write_all(b"\n")
                .and_then(|()| file.flush())
                .and_then(|()| file.sync_data())
                .map_err(|source| CheckpointError::Io {
                    path: path.to_path_buf(),
                    source,
                })?;
        }

        Ok(LoadedResumeCheckpoint {
            checkpoint: Self {
                path: path.to_path_buf(),
                file,
            },
            translations,
            warnings: parsed.warnings,
        })
    }

    /// Appends a batch of validated cue translations, flushing and syncing data to disk.
    ///
    /// # Errors
    /// Returns [`CheckpointError::Io`] or [`CheckpointError::CorruptLine`] if serialization
    /// or writing/syncing fails.
    pub fn append_cues(
        &mut self,
        entries: &[(CueIndex, &Sha256Hex, &str)],
    ) -> Result<(), CheckpointError> {
        if entries.is_empty() {
            return Ok(());
        }

        let mut buf = String::new();
        for &(idx, src_sha256, text) in entries {
            let record = WireRecord::Cue(CueRecord {
                idx,
                src_sha256: *src_sha256,
                text: text.to_owned(),
            });
            let json =
                serde_json::to_string(&record).map_err(|err| CheckpointError::CorruptLine {
                    line: 0,
                    reason: err.to_string(),
                })?;
            buf.push_str(&json);
            buf.push('\n');
        }

        self.file
            .write_all(buf.as_bytes())
            .and_then(|()| self.file.flush())
            .and_then(|()| self.file.sync_data())
            .map_err(|source| CheckpointError::Io {
                path: self.path.clone(),
                source,
            })
    }

    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Removes the checkpoint file from disk (used on clean completion unless `--keep-checkpoint`).
    ///
    /// # Errors
    /// Returns [`CheckpointError::Io`] if deletion fails.
    pub fn remove(self) -> Result<(), CheckpointError> {
        drop(self.file);
        std::fs::remove_file(&self.path).map_err(|source| CheckpointError::Io {
            path: self.path,
            source,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::domain::SubtitleFormat;
    use crate::subtitle::SubtitleDocument;

    fn sample_doc_and_cues() -> (SubtitleDocument, Vec<TranslatableCue>) {
        let ass = "\
[Script Info]
ScriptType: v4.00+

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
Comment: 0,0:00:00.00,0:00:01.00,Default,,0,0,0,,Editor note
Dialogue: 0,0:00:01.00,0:00:02.00,Default,,0,0,0,,First line
Dialogue: 0,0:00:02.00,0:00:03.00,Default,,0,0,0,,Second line
Dialogue: 0,0:00:03.00,0:00:04.00,Signs,,0,0,0,,SIGN
";
        let doc = SubtitleDocument::parse(ass, SubtitleFormat::Ass).expect("parse ass");
        let cues = doc
            .extract_translatable_cues(&SkipStyles::from_csv("Signs"))
            .expect("extract cues");
        assert_eq!(doc.cue_count(), 3);
        assert_eq!(cues.len(), 2);
        (doc, cues)
    }

    fn base_fingerprint() -> RunFingerprint {
        RunFingerprint {
            input_sha256: Sha256Hex::sha256_bytes(b"input-bytes"),
            encoding: "utf-8".to_owned(),
            target: TargetLang::new("Spanish").expect("target"),
            source: Some(SourceLang::new("English").expect("source")),
            model: ModelId::new("qwen3-8b").expect("model"),
            context_sha256: Sha256Hex::sha256_bytes(b""),
            skip_styles: SkipStyles::from_csv("Signs,OP"),
        }
    }

    #[test]
    fn fingerprint_stability_and_all_field_mismatches() {
        let fp1 = base_fingerprint();
        let mut fp2 = base_fingerprint();
        fp2.skip_styles = SkipStyles::from_csv(" op , SIGNS , op ");
        assert_eq!(fp1, fp2);
        fp1.verify_matches(&fp2).expect("case/order invariant");

        let mut bad_input = fp1.clone();
        bad_input.input_sha256 = Sha256Hex::sha256_bytes(b"other");
        assert!(matches!(
            fp1.verify_matches(&bad_input),
            Err(CheckpointError::FingerprintMismatch { ref field, .. }) if field == "input_sha256"
        ));

        let mut bad_enc = fp1.clone();
        bad_enc.encoding = "shift_jis".to_owned();
        assert!(matches!(
            fp1.verify_matches(&bad_enc),
            Err(CheckpointError::FingerprintMismatch { ref field, .. }) if field == "encoding"
        ));

        let mut bad_target = fp1.clone();
        bad_target.target = TargetLang::new("French").expect("target");
        assert!(matches!(
            fp1.verify_matches(&bad_target),
            Err(CheckpointError::FingerprintMismatch { ref field, .. }) if field == "target"
        ));

        let mut bad_source = fp1.clone();
        bad_source.source = None;
        assert!(matches!(
            fp1.verify_matches(&bad_source),
            Err(CheckpointError::FingerprintMismatch { ref field, .. }) if field == "source"
        ));

        let mut bad_model = fp1.clone();
        bad_model.model = ModelId::new("llama3").expect("model");
        assert!(matches!(
            fp1.verify_matches(&bad_model),
            Err(CheckpointError::FingerprintMismatch { ref field, .. }) if field == "model"
        ));

        let mut bad_ctx = fp1.clone();
        bad_ctx.context_sha256 = Sha256Hex::sha256_bytes(b"glossary");
        assert!(matches!(
            fp1.verify_matches(&bad_ctx),
            Err(CheckpointError::FingerprintMismatch { ref field, .. }) if field == "context_sha256"
        ));

        let mut bad_styles = fp1.clone();
        bad_styles.skip_styles = SkipStyles::from_csv("Signs");
        assert!(matches!(
            fp1.verify_matches(&bad_styles),
            Err(CheckpointError::FingerprintMismatch { ref field, .. }) if field == "skip_styles"
        ));
    }

    #[test]
    fn resume_create_append_duplicate_replay_and_no_resume() {
        let dir = tempfile::tempdir().expect("tempdir");
        let ckpt_path = dir.path().join("run.jsonl");
        let (doc, cues) = sample_doc_and_cues();
        let fp = base_fingerprint();

        let mut loaded =
            JsonlCheckpoint::open_or_create_resume(&ckpt_path, &fp, &cues, doc.cue_count(), false)
                .expect("create fresh");
        assert!(loaded.translations.is_empty());

        loaded
            .checkpoint
            .append_cues(&[(cues[0].cue_index, &cues[0].raw_sha256, "Primera línea")])
            .expect("append cue 0");
        // Duplicate append with updated text (last-write-wins).
        loaded
            .checkpoint
            .append_cues(&[(cues[0].cue_index, &cues[0].raw_sha256, "Primera línea v2")])
            .expect("append duplicate cue 0");
        drop(loaded.checkpoint);
        assert!(ckpt_path.exists());

        let resumed =
            JsonlCheckpoint::open_or_create_resume(&ckpt_path, &fp, &cues, doc.cue_count(), false)
                .expect("resume");
        assert_eq!(resumed.translations.len(), 1);
        assert_eq!(
            resumed
                .translations
                .get(&cues[0].cue_index)
                .map(String::as_str),
            Some("Primera línea v2")
        );
        drop(resumed.checkpoint);

        // `--no-resume` overwrites cleanly with empty translations.
        let fresh =
            JsonlCheckpoint::open_or_create_resume(&ckpt_path, &fp, &cues, doc.cue_count(), true)
                .expect("no_resume overwrite");
        assert!(fresh.translations.is_empty());

        fresh.checkpoint.remove().expect("remove checkpoint");
        assert!(!ckpt_path.exists());
    }

    #[test]
    fn export_mode_validation_completeness_and_immutability() {
        let dir = tempfile::tempdir().expect("tempdir");
        let ckpt_path = dir.path().join("export.jsonl");
        let (doc, cues) = sample_doc_and_cues();
        let fp = base_fingerprint();

        assert!(matches!(
            ExportCheckpointData::load(&ckpt_path, &fp.input_sha256),
            Err(CheckpointError::NotFound(_))
        ));

        let mut ckpt = JsonlCheckpoint::create_fresh(&ckpt_path, fp.clone()).expect("create");
        ckpt.append_cues(&[(cues[0].cue_index, &cues[0].raw_sha256, "Uno")])
            .expect("append 1");
        drop(ckpt);

        // Incomplete checkpoint fails fast in Export mode.
        let partial = ExportCheckpointData::load(&ckpt_path, &fp.input_sha256).expect("load");
        assert_eq!(partial.encoding, "utf-8");
        assert_eq!(partial.target.as_str(), "Spanish");
        assert_eq!(partial.skip_styles, fp.skip_styles);
        assert!(matches!(
            partial.into_verified_translations(&cues, doc.cue_count()),
            Err(CheckpointError::IncompleteCheckpoint { missing_count: 1 })
        ));

        // Wrong input_sha256 fails fast.
        let other_hash = Sha256Hex::sha256_bytes(b"different-input");
        assert!(matches!(
            ExportCheckpointData::load(&ckpt_path, &other_hash),
            Err(CheckpointError::FingerprintMismatch { ref field, .. }) if field == "input_sha256"
        ));

        // Append second cue -> Export succeeds with 100% translations.
        let mut reopened =
            JsonlCheckpoint::open_or_create_resume(&ckpt_path, &fp, &cues, doc.cue_count(), false)
                .expect("reopen");
        reopened
            .checkpoint
            .append_cues(&[(cues[1].cue_index, &cues[1].raw_sha256, "Dos")])
            .expect("append 2");
        drop(reopened.checkpoint);

        let complete = ExportCheckpointData::load(&ckpt_path, &fp.input_sha256).expect("load");
        let map = complete
            .into_verified_translations(&cues, doc.cue_count())
            .expect("complete export");
        assert_eq!(map.get(&cues[0].cue_index).map(String::as_str), Some("Uno"));
        assert_eq!(map.get(&cues[1].cue_index).map(String::as_str), Some("Dos"));

        // Truncated trailing line in Export mode fails fast WITHOUT mutating the file.
        let mut raw = std::fs::read(&ckpt_path).expect("read");
        raw.extend_from_slice(br#"{"type":"cue","idx":0,"src_sha256":"#);
        std::fs::write(&ckpt_path, &raw).expect("corrupt tail");
        let size_before = std::fs::metadata(&ckpt_path).expect("meta").len();

        assert!(matches!(
            ExportCheckpointData::load(&ckpt_path, &fp.input_sha256),
            Err(CheckpointError::CorruptLine { line: 4, .. })
        ));
        let size_after = std::fs::metadata(&ckpt_path).expect("meta").len();
        assert_eq!(size_before, size_after);
    }

    #[test]
    fn resume_recovers_truncated_tail_and_preserves_subsequent_appends() {
        let dir = tempfile::tempdir().expect("tempdir");
        let ckpt_path = dir.path().join("crash.jsonl");
        let (doc, cues) = sample_doc_and_cues();
        let fp = base_fingerprint();

        let mut ckpt = JsonlCheckpoint::create_fresh(&ckpt_path, fp.clone()).expect("create");
        ckpt.append_cues(&[(cues[0].cue_index, &cues[0].raw_sha256, "Uno")])
            .expect("append 1");
        drop(ckpt);

        let mut raw = std::fs::read(&ckpt_path).expect("read");
        raw.extend_from_slice(br#"{"type":"cue","idx":1,"text":"half"#);
        std::fs::write(&ckpt_path, &raw).expect("write truncated tail");

        let mut recovered =
            JsonlCheckpoint::open_or_create_resume(&ckpt_path, &fp, &cues, doc.cue_count(), false)
                .expect("recover tail");
        assert_eq!(recovered.warnings.len(), 1);
        assert_eq!(recovered.translations.len(), 1);
        assert_eq!(
            recovered
                .translations
                .get(&cues[0].cue_index)
                .map(String::as_str),
            Some("Uno")
        );

        // Appending after recovery produces valid JSONL without corrupted line boundaries.
        recovered
            .checkpoint
            .append_cues(&[(cues[1].cue_index, &cues[1].raw_sha256, "Dos")])
            .expect("append after recovery");
        drop(recovered.checkpoint);

        let verified = ExportCheckpointData::load(&ckpt_path, &fp.input_sha256)
            .expect("valid jsonl after recovery")
            .into_verified_translations(&cues, doc.cue_count())
            .expect("complete");
        assert_eq!(
            verified.get(&cues[1].cue_index).map(String::as_str),
            Some("Dos")
        );

        // Valid trailing cue record lacking `\n`: Export fails fast without mutation,
        // while Resume accepts it and ensures `\n` before subsequent writes.
        let no_nl_ckpt = JsonlCheckpoint::create_fresh(&ckpt_path, fp.clone()).expect("fresh");
        drop(no_nl_ckpt);
        let valid_cue = serde_json::to_string(&WireRecord::Cue(CueRecord {
            idx: cues[0].cue_index,
            src_sha256: cues[0].raw_sha256,
            text: "Uno sin newline".to_owned(),
        }))
        .expect("json");
        let mut raw = std::fs::read(&ckpt_path).expect("read");
        raw.extend_from_slice(valid_cue.as_bytes());
        std::fs::write(&ckpt_path, &raw).expect("write without trailing nl");

        assert!(matches!(
            ExportCheckpointData::load(&ckpt_path, &fp.input_sha256),
            Err(CheckpointError::CorruptLine { line: 2, .. })
        ));

        let mut resumed_no_nl =
            JsonlCheckpoint::open_or_create_resume(&ckpt_path, &fp, &cues, doc.cue_count(), false)
                .expect("resume valid tail without nl");
        assert_eq!(
            resumed_no_nl
                .translations
                .get(&cues[0].cue_index)
                .map(String::as_str),
            Some("Uno sin newline")
        );
        resumed_no_nl
            .checkpoint
            .append_cues(&[(cues[1].cue_index, &cues[1].raw_sha256, "Dos")])
            .expect("append second cue");
        drop(resumed_no_nl.checkpoint);
        let all = ExportCheckpointData::load(&ckpt_path, &fp.input_sha256)
            .expect("load after nl repair")
            .into_verified_translations(&cues, doc.cue_count())
            .expect("complete");
        assert_eq!(all.len(), 2);
    }

    #[test]
    fn rejects_corrupt_headers_versions_lines_indices_and_hashes() {
        let dir = tempfile::tempdir().expect("tempdir");
        let ckpt_path = dir.path().join("bad.jsonl");
        let (doc, cues) = sample_doc_and_cues();
        let fp = base_fingerprint();

        // 0-byte empty file
        std::fs::write(&ckpt_path, b"").expect("write empty");
        assert!(matches!(
            JsonlCheckpoint::open_or_create_resume(&ckpt_path, &fp, &cues, doc.cue_count(), false),
            Err(CheckpointError::CorruptHeader(_))
        ));

        // Truncated header (no newline)
        std::fs::write(&ckpt_path, br#"{"type":"header","v":1}"#).expect("write no nl");
        assert!(matches!(
            JsonlCheckpoint::open_or_create_resume(&ckpt_path, &fp, &cues, doc.cue_count(), false),
            Err(CheckpointError::CorruptHeader(_))
        ));

        // Unsupported schema version v: 2 (even with unknown future field)
        std::fs::write(
            &ckpt_path,
            b"{\"type\":\"header\",\"v\":2,\"future_field\":true}\n",
        )
        .expect("write v2");
        assert!(matches!(
            JsonlCheckpoint::open_or_create_resume(&ckpt_path, &fp, &cues, doc.cue_count(), false),
            Err(CheckpointError::UnsupportedVersion(2))
        ));

        // Corrupt complete mid-file line
        let ckpt = JsonlCheckpoint::create_fresh(&ckpt_path, fp.clone()).expect("create");
        drop(ckpt);
        let mut content = std::fs::read_to_string(&ckpt_path).expect("read");
        content.push_str("{corrupt_json\n");
        let valid_cue = serde_json::to_string(&WireRecord::Cue(CueRecord {
            idx: cues[0].cue_index,
            src_sha256: cues[0].raw_sha256,
            text: "ok".to_owned(),
        }))
        .expect("json");
        content.push_str(&valid_cue);
        content.push('\n');
        std::fs::write(&ckpt_path, content).expect("write bad mid line");
        assert!(matches!(
            JsonlCheckpoint::open_or_create_resume(&ckpt_path, &fp, &cues, doc.cue_count(), false),
            Err(CheckpointError::CorruptLine { line: 2, .. })
        ));

        // Out-of-bounds cue index
        let ckpt = JsonlCheckpoint::create_fresh(&ckpt_path, fp.clone()).expect("create");
        drop(ckpt);
        let oob = serde_json::to_string(&WireRecord::Cue(CueRecord {
            idx: CueIndex::new(99),
            src_sha256: cues[0].raw_sha256,
            text: "oob".to_owned(),
        }))
        .expect("json");
        let mut base = std::fs::read_to_string(&ckpt_path).expect("read");
        base.push_str(&oob);
        base.push('\n');
        std::fs::write(&ckpt_path, &base).expect("write oob");
        assert!(matches!(
            JsonlCheckpoint::open_or_create_resume(&ckpt_path, &fp, &cues, doc.cue_count(), false),
            Err(CheckpointError::OutOfBoundsCueIndex { idx, len: 3 }) if idx.get() == 99
        ));

        // Non-translatable cue index (index 2 is Style=Signs, skipped)
        let ckpt = JsonlCheckpoint::create_fresh(&ckpt_path, fp.clone()).expect("create");
        drop(ckpt);
        let non_trans = serde_json::to_string(&WireRecord::Cue(CueRecord {
            idx: CueIndex::new(2),
            src_sha256: cues[0].raw_sha256,
            text: "skipped".to_owned(),
        }))
        .expect("json");
        let mut base = std::fs::read_to_string(&ckpt_path).expect("read");
        base.push_str(&non_trans);
        base.push('\n');
        std::fs::write(&ckpt_path, &base).expect("write non_trans");
        assert!(matches!(
            JsonlCheckpoint::open_or_create_resume(&ckpt_path, &fp, &cues, doc.cue_count(), false),
            Err(CheckpointError::NonTranslatableCueIndex(idx)) if idx.get() == 2
        ));

        // Unknown field on cue record rejected by deny_unknown_fields.
        let ckpt = JsonlCheckpoint::create_fresh(&ckpt_path, fp.clone()).expect("create");
        drop(ckpt);
        let mut base = std::fs::read_to_string(&ckpt_path).expect("read");
        std::fmt::Write::write_fmt(
            &mut base,
            format_args!(
                "{{\"type\":\"cue\",\"idx\":0,\"src_sha256\":\"{}\",\"text\":\"ok\",\"extra\":1}}\n",
                cues[0].raw_sha256
            ),
        )
        .expect("format");
        std::fs::write(&ckpt_path, &base).expect("write unknown cue field");
        assert!(matches!(
            JsonlCheckpoint::open_or_create_resume(&ckpt_path, &fp, &cues, doc.cue_count(), false),
            Err(CheckpointError::CorruptLine { line: 2, .. })
        ));

        // Source hash mismatch
        let mut ckpt = JsonlCheckpoint::create_fresh(&ckpt_path, fp.clone()).expect("create");
        let wrong_hash = Sha256Hex::sha256_bytes(b"tampered");
        ckpt.append_cues(&[(cues[0].cue_index, &wrong_hash, "Uno")])
            .expect("append wrong hash");
        drop(ckpt);
        assert!(matches!(
            JsonlCheckpoint::open_or_create_resume(&ckpt_path, &fp, &cues, doc.cue_count(), false),
            Err(CheckpointError::SourceHashMismatch { idx }) if idx == cues[0].cue_index
        ));
    }

    #[test]
    fn write_atomic_creates_replaces_fails_missing_parent_and_leaves_no_tmp() {
        let dir = tempfile::tempdir().expect("tempdir");
        let target = dir.path().join("out.srt");

        write_atomic(&target, b"first").expect("initial write");
        assert_eq!(std::fs::read(&target).expect("read"), b"first");

        write_atomic(&target, b"second").expect("atomic replace");
        assert_eq!(std::fs::read(&target).expect("read"), b"second");

        // Missing parent fails fast and creates nothing.
        let missing = dir.path().join("no_such_dir").join("out.srt");
        assert!(matches!(
            write_atomic(&missing, b"nope"),
            Err(AtomicWriteError::MissingParentDirectory(_))
        ));

        // Writing to a directory path fails on persist and leaves no leftover `.tmp` file.
        let sub_dir = dir.path().join("existing_dir");
        std::fs::create_dir(&sub_dir).expect("mkdir");
        assert!(matches!(
            write_atomic(&sub_dir, b"fail"),
            Err(AtomicWriteError::Io { .. })
        ));
        let leftover: Vec<_> = std::fs::read_dir(dir.path())
            .expect("readdir")
            .filter_map(Result::ok)
            .filter(|e| e.file_name().to_string_lossy().starts_with(".tmp"))
            .collect();
        assert!(leftover.is_empty());
    }

    #[cfg(unix)]
    #[test]
    fn write_atomic_respects_process_umask() {
        use std::os::unix::fs::PermissionsExt as _;

        let dir = tempfile::tempdir().expect("tempdir");
        let ref_path = dir.path().join("reference.srt");
        OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&ref_path)
            .expect("create reference file");

        let target = dir.path().join("atomic.srt");
        write_atomic(&target, b"1\n00:00:01,000 --> 00:00:02,000\nHi\n").expect("write_atomic");

        let expected_mode = std::fs::metadata(&ref_path)
            .expect("ref meta")
            .permissions()
            .mode()
            & 0o777;
        let actual_mode = std::fs::metadata(&target)
            .expect("target meta")
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(actual_mode, expected_mode);

        let leftover: Vec<_> = std::fs::read_dir(dir.path())
            .expect("readdir")
            .filter_map(Result::ok)
            .filter(|e| e.file_name().to_string_lossy().starts_with(".tmp"))
            .collect();
        assert!(leftover.is_empty());
    }
}
