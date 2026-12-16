pub mod doc;
pub mod tags;

use std::fs::File;
use std::io::Read;
use std::path::Path;

use encoding_rs::Encoding;

use crate::domain::{MAX_INPUT_FILE_BYTES, Sha256Hex, SubtitleFormat};
use crate::error::SubtitleError;

pub use doc::{RenderedDocument, RenderedOutput, SubtitleDocument, TranslatableCue};

/// Strictly decoded subtitle text paired with its canonical lowercase encoding label.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedText {
    pub text: String,
    pub encoding: String,
}

/// Loaded and parsed subtitle input ready for cue extraction and checkpointing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoadedSubtitle {
    pub format: SubtitleFormat,
    pub input_sha256: Sha256Hex,
    pub encoding: String,
    pub document: SubtitleDocument,
}

/// Reads up to `max_bytes` from `reader` without reading unbounded streams into memory.
///
/// # Errors
/// Returns [`SubtitleError::Io`] on read failure, or [`SubtitleError::FileTooLarge`]
/// if `reader` produces more than `max_bytes` bytes.
pub fn read_bounded_reader<R: Read>(
    mut reader: R,
    path: &Path,
    max_bytes: u64,
) -> Result<Vec<u8>, SubtitleError> {
    let mut buf = Vec::new();
    let limit = max_bytes.saturating_add(1);
    reader
        .by_ref()
        .take(limit)
        .read_to_end(&mut buf)
        .map_err(|source| SubtitleError::Io {
            path: path.to_path_buf(),
            source,
        })?;

    if u64::try_from(buf.len()).unwrap_or(u64::MAX) > max_bytes {
        return Err(SubtitleError::FileTooLarge {
            path: path.to_path_buf(),
            max_bytes,
        });
    }

    Ok(buf)
}

/// Reads a file from disk while enforcing `max_bytes` on both file metadata and streamed bytes.
///
/// # Errors
/// Returns [`SubtitleError::Io`] if opening/reading fails, or [`SubtitleError::FileTooLarge`]
/// if the file exceeds `max_bytes`.
pub fn read_bounded_bytes(path: &Path, max_bytes: u64) -> Result<Vec<u8>, SubtitleError> {
    let file = File::open(path).map_err(|source| SubtitleError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let meta = file.metadata().map_err(|source| SubtitleError::Io {
        path: path.to_path_buf(),
        source,
    })?;

    if meta.len() > max_bytes {
        return Err(SubtitleError::FileTooLarge {
            path: path.to_path_buf(),
            max_bytes,
        });
    }

    read_bounded_reader(file, path, max_bytes)
}

/// Strictly decodes raw subtitle bytes into UTF-8 text (with a single leading BOM stripped).
///
/// When `explicit_encoding` is `None`, supports UTF-8 (with or without BOM) and UTF-16 LE/BE
/// with BOM. When `explicit_encoding` is `Some(label)`, decodes strictly with that `encoding_rs`
/// label without silent replacement characters.
///
/// # Errors
/// Returns [`SubtitleError::UnknownEncoding`] for unrecognized labels or
/// [`SubtitleError::InvalidEncoding`] if any byte sequence cannot be strictly decoded.
pub fn decode_subtitle_bytes(
    bytes: &[u8],
    explicit_encoding: Option<&str>,
) -> Result<DecodedText, SubtitleError> {
    let (text, canonical_name) = if let Some(label) = explicit_encoding {
        let trimmed = label.trim();
        let encoding = Encoding::for_label(trimmed.as_bytes())
            .ok_or_else(|| SubtitleError::UnknownEncoding(trimmed.to_owned()))?;
        let canonical = encoding.name().to_ascii_lowercase();
        let cow = encoding
            .decode_without_bom_handling_and_without_replacement(bytes)
            .ok_or_else(|| SubtitleError::InvalidEncoding {
                label: canonical.clone(),
            })?;
        let owned = cow.into_owned();
        let stripped = if let Some(rest) = owned.strip_prefix('\u{FEFF}') {
            rest.to_owned()
        } else {
            owned
        };
        (stripped, canonical)
    } else if let Some(rest) = bytes.strip_prefix(&[0xEF, 0xBB, 0xBF]) {
        let text = std::str::from_utf8(rest).map_err(|_| SubtitleError::InvalidEncoding {
            label: "utf-8".to_owned(),
        })?;
        (text.to_owned(), "utf-8".to_owned())
    } else if let Some(rest) = bytes.strip_prefix(&[0xFF, 0xFE]) {
        let text = decode_strict_utf16(rest, encoding_rs::UTF_16LE, "utf-16le")?;
        (text, "utf-16le".to_owned())
    } else if let Some(rest) = bytes.strip_prefix(&[0xFE, 0xFF]) {
        let text = decode_strict_utf16(rest, encoding_rs::UTF_16BE, "utf-16be")?;
        (text, "utf-16be".to_owned())
    } else {
        let text = std::str::from_utf8(bytes).map_err(|_| SubtitleError::InvalidEncoding {
            label: "utf-8".to_owned(),
        })?;
        (text.to_owned(), "utf-8".to_owned())
    };

    Ok(DecodedText {
        text,
        encoding: canonical_name,
    })
}

fn decode_strict_utf16(
    bytes_without_bom: &[u8],
    encoding: &'static Encoding,
    label: &str,
) -> Result<String, SubtitleError> {
    let cow = encoding
        .decode_without_bom_handling_and_without_replacement(bytes_without_bom)
        .ok_or_else(|| SubtitleError::InvalidEncoding {
            label: label.to_owned(),
        })?;
    Ok(cow.into_owned())
}

/// Validates extension, reads bounded input bytes, hashes raw bytes, decodes strictly,
/// and parses into a [`SubtitleDocument`].
///
/// # Errors
/// Returns [`SubtitleError`] if the extension is unsupported, reading exceeds
/// [`MAX_INPUT_FILE_BYTES`], decoding fails, or subtitle parsing fails.
pub fn load_subtitle_file(
    path: &Path,
    explicit_encoding: Option<&str>,
) -> Result<LoadedSubtitle, SubtitleError> {
    let format = SubtitleFormat::from_path_extension(path)?;
    let bytes = read_bounded_bytes(path, MAX_INPUT_FILE_BYTES)?;
    let input_sha256 = Sha256Hex::sha256_bytes(&bytes);
    let decoded = decode_subtitle_bytes(&bytes, explicit_encoding)?;
    let document = SubtitleDocument::parse(&decoded.text, format)?;

    Ok(LoadedSubtitle {
        format,
        input_sha256,
        encoding: decoded.encoding,
        document,
    })
}

#[cfg(test)]
mod tests {
    use std::io::{Cursor, Write as _};

    use tempfile::NamedTempFile;

    use super::*;
    use crate::error::DomainError;

    #[test]
    fn bounded_reader_exact_boundary() {
        let path = Path::new("<memory>");
        let exact = vec![b'a'; 16];
        let ok = read_bounded_reader(Cursor::new(&exact), path, 16).expect("limit bytes ok");
        assert_eq!(ok.len(), 16);

        let too_big = vec![b'a'; 17];
        assert!(matches!(
            read_bounded_reader(Cursor::new(&too_big), path, 16),
            Err(SubtitleError::FileTooLarge { max_bytes: 16, .. })
        ));
    }

    #[test]
    fn bounded_file_read_on_disk() {
        let mut tmp = NamedTempFile::new().expect("temp file");
        tmp.write_all(&[b'x'; 10]).expect("write");

        assert_eq!(
            read_bounded_bytes(tmp.path(), 10).expect("exact fit").len(),
            10
        );
        assert!(matches!(
            read_bounded_bytes(tmp.path(), 9),
            Err(SubtitleError::FileTooLarge { max_bytes: 9, .. })
        ));
    }

    #[test]
    fn decode_utf8_bom_utf16_and_explicit_shift_jis() {
        // Plain UTF-8
        let plain = decode_subtitle_bytes(b"Hello", None).expect("utf-8");
        assert_eq!(plain.text, "Hello");
        assert_eq!(plain.encoding, "utf-8");

        // UTF-8 with BOM
        let mut utf8_bom = vec![0xEF, 0xBB, 0xBF];
        utf8_bom.extend_from_slice("こんにちは".as_bytes());
        let dec_utf8_bom = decode_subtitle_bytes(&utf8_bom, None).expect("utf-8 bom");
        assert_eq!(dec_utf8_bom.text, "こんにちは");
        assert_eq!(dec_utf8_bom.encoding, "utf-8");

        // UTF-16 LE with BOM
        let mut little_endian_bytes = vec![0xFF, 0xFE];
        for unit in "Hello 世界".encode_utf16() {
            little_endian_bytes.extend_from_slice(&unit.to_le_bytes());
        }
        let decoded_little = decode_subtitle_bytes(&little_endian_bytes, None).expect("utf-16le");
        assert_eq!(decoded_little.text, "Hello 世界");
        assert_eq!(decoded_little.encoding, "utf-16le");

        // UTF-16 BE with BOM
        let mut big_endian_bytes = vec![0xFE, 0xFF];
        for unit in "Hello 世界".encode_utf16() {
            big_endian_bytes.extend_from_slice(&unit.to_be_bytes());
        }
        let decoded_big = decode_subtitle_bytes(&big_endian_bytes, None).expect("utf-16be");
        assert_eq!(decoded_big.text, "Hello 世界");
        assert_eq!(decoded_big.encoding, "utf-16be");

        // Explicit utf-16le with BOM strips the decoded leading U+FEFF.
        let decoded_explicit_utf16 =
            decode_subtitle_bytes(&little_endian_bytes, Some("utf-16le")).expect("explicit 16le");
        assert_eq!(decoded_explicit_utf16.text, "Hello 世界");
        assert_eq!(decoded_explicit_utf16.encoding, "utf-16le");

        // Explicit shift_jis (`日本語` -> [0x93, 0xFA, 0x96, 0x7B, 0x8C, 0xEA])
        let sjis_bytes = [0x93, 0xFA, 0x96, 0x7B, 0x8C, 0xEA];
        let dec_sjis = decode_subtitle_bytes(&sjis_bytes, Some("shift_jis")).expect("shift_jis");
        assert_eq!(dec_sjis.text, "日本語");
        assert_eq!(dec_sjis.encoding, "shift_jis");

        // Explicit utf-8 with BOM still strips the single leading BOM.
        let dec_explicit_bom =
            decode_subtitle_bytes(&utf8_bom, Some("UTF-8")).expect("explicit utf-8 bom");
        assert_eq!(dec_explicit_bom.text, "こんにちは");
        assert_eq!(dec_explicit_bom.encoding, "utf-8");

        // Double UTF-8 BOM only strips a single BOM consistently across auto and explicit paths.
        let double_bom = [0xEF, 0xBB, 0xBF, 0xEF, 0xBB, 0xBF, b'H', b'i'];
        let auto_double = decode_subtitle_bytes(&double_bom, None).expect("auto double bom");
        let explicit_double =
            decode_subtitle_bytes(&double_bom, Some("utf-8")).expect("explicit double bom");
        assert_eq!(auto_double.text, "\u{FEFF}Hi");
        assert_eq!(explicit_double.text, "\u{FEFF}Hi");
    }

    #[test]
    fn decode_rejects_invalid_bytes_and_unknown_labels() {
        // Raw Shift_JIS bytes without --encoding fail strictly as utf-8.
        let sjis_bytes = [0x93, 0xFA, 0x96, 0x7B, 0x8C, 0xEA];
        assert!(matches!(
            decode_subtitle_bytes(&sjis_bytes, None),
            Err(SubtitleError::InvalidEncoding { ref label }) if label == "utf-8"
        ));

        // Odd trailing byte in UTF-16 LE BOM fails strictly.
        let odd_utf16 = [0xFF, 0xFE, b'A', 0x00, b'B'];
        assert!(matches!(
            decode_subtitle_bytes(&odd_utf16, None),
            Err(SubtitleError::InvalidEncoding { ref label }) if label == "utf-16le"
        ));

        // Unpaired high surrogate in UTF-16 BE fails strictly.
        let bad_surrogate = [0xFE, 0xFF, 0xD8, 0x00];
        assert!(matches!(
            decode_subtitle_bytes(&bad_surrogate, None),
            Err(SubtitleError::InvalidEncoding { ref label }) if label == "utf-16be"
        ));

        // Invalid byte sequence with explicit encoding (no silent U+FFFD replacement).
        let bad_sjis = [0x81, 0x00];
        assert!(matches!(
            decode_subtitle_bytes(&bad_sjis, Some("shift_jis")),
            Err(SubtitleError::InvalidEncoding { ref label }) if label == "shift_jis"
        ));

        // Unknown encoding label.
        assert!(matches!(
            decode_subtitle_bytes(b"hello", Some("no-such-charset-99")),
            Err(SubtitleError::UnknownEncoding(ref label)) if label == "no-such-charset-99"
        ));
    }

    #[test]
    fn load_subtitle_file_validates_extension_and_loads_end_to_end() {
        assert!(matches!(
            load_subtitle_file(Path::new("sub.vtt"), None),
            Err(SubtitleError::Domain(
                DomainError::UnsupportedExtension { .. }
            ))
        ));
        assert!(matches!(
            load_subtitle_file(Path::new("sub.txt"), None),
            Err(SubtitleError::Domain(
                DomainError::UnsupportedExtension { .. }
            ))
        ));
        assert!(matches!(
            load_subtitle_file(Path::new("sub"), None),
            Err(SubtitleError::Domain(DomainError::UnsupportedExtension {
                ext: None
            }))
        ));

        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("episode 01.SRT");
        let mut bytes = vec![0xEF, 0xBB, 0xBF];
        bytes.extend_from_slice(b"1\n00:00:01,000 --> 00:00:02,000\nHello world\n");
        std::fs::write(&path, &bytes).expect("write srt");

        let loaded = load_subtitle_file(&path, None).expect("load srt");
        assert_eq!(loaded.format, SubtitleFormat::Srt);
        assert_eq!(loaded.encoding, "utf-8");
        assert_eq!(loaded.input_sha256, Sha256Hex::sha256_bytes(&bytes));
        assert_eq!(loaded.document.cue_count(), 1);
    }
}
