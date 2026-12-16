use std::fmt::Write as _;

use thiserror::Error;

use crate::domain::{BilingualConfig, BilingualLineBreaks, BilingualOrder, SubtitleFormat};

/// Errors produced when validating or restoring masked subtitle cues.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum TagError {
    #[error("cue contains disallowed control character (U+{code:04X})")]
    ControlCharacter { code: u32 },

    #[error("translated cue is missing placeholder '{token}'")]
    MissingPlaceholder { token: String },

    #[error("translated cue duplicated placeholder '{token}' ({count} occurrences, expected 1)")]
    DuplicatePlaceholder { token: String, count: usize },

    #[error("translated cue contains unexpected placeholder '{token}'")]
    UnexpectedPlaceholder { token: String },

    #[error(
        "translated ASS/SSA cue introduced unexpected '{{' or '}}' braces \
         (open: {actual_open} vs {expected_open}, close: {actual_close} vs {expected_close})"
    )]
    InjectedBraces {
        expected_open: usize,
        actual_open: usize,
        expected_close: usize,
        actual_close: usize,
    },
}

/// Output produced by rendering a cue in `replace`, `bilingual`, or `both` mode.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RenderedCue {
    Replace(String),
    Bilingual(String),
    Both { replace: String, bilingual: String },
}

/// Result of masking a subtitle cue prior to LLM translation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MaskedCue {
    /// Leading `{...}` override blocks stripped before translation and preserved at cue start.
    pub leading_tags: String,
    /// Line-break-normalized original body without `leading_tags` (for bilingual rendering).
    pub original_body: String,
    /// Body with inline tags replaced by collision-free `<tN>` / `<_tN>` placeholders.
    pub masked_text: String,
    /// Collision-free placeholder prefix chosen for this cue (e.g., `"<t"` or `"<_t"`).
    pub placeholder_prefix: String,
    /// Ordered list of original inline tag strings corresponding to indices `0..placeholders.len()`.
    pub placeholders: Vec<String>,
}

impl MaskedCue {
    /// Returns the placeholder token string for index `idx` (e.g., `"<t0>"`).
    #[must_use]
    pub fn placeholder_token(&self, idx: usize) -> String {
        format!("{}{idx}>", self.placeholder_prefix)
    }
}

/// Normalizes `\r\n`, `\r`, and `\n` to literal `\N`, and converts `\t` to a single space.
#[must_use]
pub fn normalize_to_prompt_breaks(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut chars = input.chars().peekable();

    while let Some(ch) = chars.next() {
        match ch {
            '\r' => {
                if chars.peek() == Some(&'\n') {
                    chars.next();
                }
                out.push_str("\\N");
            }
            '\n' => out.push_str("\\N"),
            '\t' => out.push(' '),
            other => out.push(other),
        }
    }

    out
}

/// Normalizes line breaks and tabs, and rejects NUL or any other C0 control character (`< 0x20`).
///
/// # Errors
/// Returns [`TagError::ControlCharacter`] if any C0 control character other than
/// `\r`, `\n`, or `\t` is present.
pub fn normalize_and_validate_controls(input: &str) -> Result<String, TagError> {
    let normalized = normalize_to_prompt_breaks(input);
    for ch in normalized.chars() {
        let code = ch as u32;
        if code < 0x20 {
            return Err(TagError::ControlCharacter { code });
        }
    }
    Ok(normalized)
}

/// Converts internal `\N` line breaks back to `\n` for SRT serialization; leaves SSA/ASS unchanged.
#[must_use]
pub fn finalize_format_breaks(text: &str, format: SubtitleFormat) -> String {
    match format {
        SubtitleFormat::Srt => text.replace("\\N", "\n"),
        SubtitleFormat::Ssa | SubtitleFormat::Ass => text.to_owned(),
    }
}

/// Returns `true` if the SSA/ASS cue contains any vector drawing command (`\pN` with `N > 0`).
///
/// Inspects well-formed `{...}` override blocks only. Matches `\p1`, `\p2`, `\p10`, etc.,
/// while excluding `\p0` and alphabetic-suffixed tags such as `\pos`, `\pbo`, and `\phi`.
#[must_use]
pub fn is_ass_drawing(raw_text: &str) -> bool {
    for (start, end) in well_formed_brace_spans(raw_text) {
        let inner = &raw_text[start + 1..end - 1];
        for seg in inner.split('\\').skip(1) {
            if is_drawing_tag_segment(seg) {
                return true;
            }
        }
    }
    false
}

fn is_drawing_tag_segment(seg: &str) -> bool {
    let Some(rest) = seg.strip_prefix('p') else {
        return false;
    };
    let digit_len = rest.bytes().take_while(u8::is_ascii_digit).count();
    if digit_len == 0 {
        return false;
    }
    let digits = &rest[..digit_len];
    let after_digits = &rest[digit_len..];

    let non_zero = digits.bytes().any(|b| b != b'0');
    let followed_by_letter = after_digits
        .chars()
        .next()
        .is_some_and(|ch| ch.is_ascii_alphabetic());

    non_zero && !followed_by_letter
}

/// Returns `true` if `raw_text` contains at least one non-whitespace visible character
/// after removing format-appropriate tags and line-break escapes.
#[must_use]
pub fn has_visible_text(raw_text: &str, format: SubtitleFormat) -> bool {
    let normalized = normalize_to_prompt_breaks(raw_text);
    let visible = strip_inline_tags(&normalized, format);

    let cleaned = match format {
        SubtitleFormat::Ssa | SubtitleFormat::Ass => visible
            .replace("\\N", " ")
            .replace("\\n", " ")
            .replace("\\h", " "),
        SubtitleFormat::Srt => visible.replace("\\N", " "),
    };

    cleaned.chars().any(|ch| !ch.is_whitespace())
}

/// Extracts leading override blocks, normalizes breaks, and masks inline tags with
/// a collision-free placeholder prefix.
#[must_use]
pub fn mask_cue(raw_text: &str, format: SubtitleFormat) -> MaskedCue {
    let normalized = normalize_to_prompt_breaks(raw_text);
    let leading_end = find_leading_tags_end(&normalized, format);
    let leading_tags = normalized[..leading_end].to_owned();
    let original_body = normalized[leading_end..].to_owned();
    let (masked_text, placeholder_prefix, placeholders) = mask_body_spans(&original_body, format);

    MaskedCue {
        leading_tags,
        original_body,
        masked_text,
        placeholder_prefix,
        placeholders,
    }
}

/// Normalizes line breaks and masks inline tags inside an already-extracted cue body
/// without stripping leading override blocks.
#[must_use]
pub fn mask_body_inline_tags(body: &str, format: SubtitleFormat) -> String {
    let normalized = normalize_to_prompt_breaks(body);
    let (masked_text, _, _) = mask_body_spans(&normalized, format);
    masked_text
}

fn mask_body_spans(original_body: &str, format: SubtitleFormat) -> (String, String, Vec<String>) {
    let inline_spans = match format {
        SubtitleFormat::Ssa | SubtitleFormat::Ass => well_formed_brace_spans(original_body),
        SubtitleFormat::Srt => find_srt_inline_spans(original_body),
    };

    let placeholder_prefix = choose_collision_free_prefix(original_body);

    let mut masked_text = String::with_capacity(original_body.len());
    let mut placeholders = Vec::with_capacity(inline_spans.len());
    let mut cursor = 0;

    for (start, end) in inline_spans {
        if start > cursor {
            masked_text.push_str(&original_body[cursor..start]);
        }
        let idx = placeholders.len();
        placeholders.push(original_body[start..end].to_owned());
        let _ = write!(masked_text, "{placeholder_prefix}{idx}>");
        cursor = end;
    }
    if cursor < original_body.len() {
        masked_text.push_str(&original_body[cursor..]);
    }

    (masked_text, placeholder_prefix, placeholders)
}

/// Validates LLM-translated masked text and restores its inline tag placeholders.
///
/// Returns the clean translated body (with `\N` line breaks normalized and without
/// `leading_tags`).
///
/// # Errors
/// Returns [`TagError`] if the translated text contains disallowed control characters,
/// missing/duplicated/unexpected placeholders, or (for SSA/ASS) extra `{`/`}` braces.
pub fn validate_and_restore(
    masked: &MaskedCue,
    translated_masked: &str,
    format: SubtitleFormat,
) -> Result<String, TagError> {
    let normalized = normalize_and_validate_controls(translated_masked)?;

    if matches!(format, SubtitleFormat::Ssa | SubtitleFormat::Ass) {
        let expected_open = masked.masked_text.bytes().filter(|&b| b == b'{').count();
        let expected_close = masked.masked_text.bytes().filter(|&b| b == b'}').count();
        let actual_open = normalized.bytes().filter(|&b| b == b'{').count();
        let actual_close = normalized.bytes().filter(|&b| b == b'}').count();

        if actual_open > expected_open
            || actual_close > expected_close
            || !well_formed_brace_spans(&normalized).is_empty()
        {
            return Err(TagError::InjectedBraces {
                expected_open,
                actual_open,
                expected_close,
                actual_close,
            });
        }
    }

    let mut counts = vec![0_usize; masked.placeholders.len()];
    let mut restored = String::with_capacity(normalized.len());
    let mut cursor = 0;

    while let Some(rel_pos) = normalized[cursor..].find(&masked.placeholder_prefix) {
        let match_start = cursor + rel_pos;
        restored.push_str(&normalized[cursor..match_start]);

        let after_prefix = &normalized[match_start + masked.placeholder_prefix.len()..];
        let digit_len = after_prefix.bytes().take_while(u8::is_ascii_digit).count();

        if digit_len > 0 && after_prefix.as_bytes().get(digit_len) == Some(&b'>') {
            let digits = &after_prefix[..digit_len];
            let token_end = match_start + masked.placeholder_prefix.len() + digit_len + 1;
            let token = &normalized[match_start..token_end];

            if digits.len() > 1 && digits.starts_with('0') {
                return Err(TagError::UnexpectedPlaceholder {
                    token: token.to_owned(),
                });
            }

            let parsed_idx = digits.parse::<usize>().ok();
            match parsed_idx.and_then(|idx| masked.placeholders.get(idx).map(|tag| (idx, tag))) {
                Some((idx, original_tag)) => {
                    counts[idx] += 1;
                    restored.push_str(original_tag);
                    cursor = token_end;
                }
                None => {
                    return Err(TagError::UnexpectedPlaceholder {
                        token: token.to_owned(),
                    });
                }
            }
        } else {
            // Not a complete `<prefix><digits>>` token; copy prefix literally and advance.
            restored.push_str(&masked.placeholder_prefix);
            cursor = match_start + masked.placeholder_prefix.len();
        }
    }
    restored.push_str(&normalized[cursor..]);

    for (idx, &count) in counts.iter().enumerate() {
        if count == 0 {
            return Err(TagError::MissingPlaceholder {
                token: masked.placeholder_token(idx),
            });
        }
        if count > 1 {
            return Err(TagError::DuplicatePlaceholder {
                token: masked.placeholder_token(idx),
                count,
            });
        }
    }

    Ok(restored)
}

/// Renders a single cue in `Replace` mode, prefixed with `leading_tags` and finalized for `format`.
#[must_use]
pub fn render_replace(leading_tags: &str, translated_body: &str, format: SubtitleFormat) -> String {
    let mut combined = String::with_capacity(leading_tags.len() + translated_body.len());
    combined.push_str(leading_tags);
    combined.push_str(translated_body);
    let normalized = normalize_to_prompt_breaks(&combined);
    finalize_format_breaks(&normalized, format)
}

/// Renders a single cue in `Bilingual` mode, flattening line breaks if configured,
/// balancing net-open inline styles on the top half, and prefixing `leading_tags` once.
#[must_use]
pub fn render_bilingual(
    leading_tags: &str,
    original_body: &str,
    translated_body: &str,
    format: SubtitleFormat,
    config: BilingualConfig,
) -> String {
    let (raw_top, raw_bottom) = match config.order {
        BilingualOrder::TranslatedFirst => (translated_body, original_body),
        BilingualOrder::OriginalFirst => (original_body, translated_body),
    };

    let leading_normalized = normalize_to_prompt_breaks(leading_tags);
    let top_prepared = match config.line_breaks {
        BilingualLineBreaks::Flatten => flatten_line_breaks(raw_top, format),
        BilingualLineBreaks::Preserve => normalize_to_prompt_breaks(raw_top),
    };
    let bottom_prepared = match config.line_breaks {
        BilingualLineBreaks::Flatten => flatten_line_breaks(raw_bottom, format),
        BilingualLineBreaks::Preserve => normalize_to_prompt_breaks(raw_bottom),
    };

    let top_balanced = balance_inline_tags(&top_prepared, format);
    let top_final = finalize_format_breaks(&top_balanced, format);
    let bottom_final = finalize_format_breaks(&bottom_prepared, format);

    let separator = match format {
        SubtitleFormat::Srt => "\n",
        SubtitleFormat::Ssa | SubtitleFormat::Ass => "\\N",
    };

    let mut out = String::with_capacity(
        leading_normalized.len() + top_final.len() + separator.len() + bottom_final.len(),
    );
    out.push_str(&leading_normalized);
    out.push_str(&top_final);
    out.push_str(separator);
    out.push_str(&bottom_final);
    out
}

/// Renders a cue according to `output_mode`.
#[must_use]
pub fn render_cue(
    leading_tags: &str,
    original_body: &str,
    translated_body: &str,
    format: SubtitleFormat,
    output_mode: crate::domain::OutputMode,
) -> RenderedCue {
    match output_mode {
        crate::domain::OutputMode::Replace => {
            RenderedCue::Replace(render_replace(leading_tags, translated_body, format))
        }
        crate::domain::OutputMode::Bilingual(config) => RenderedCue::Bilingual(render_bilingual(
            leading_tags,
            original_body,
            translated_body,
            format,
            config,
        )),
        crate::domain::OutputMode::Both(config) => RenderedCue::Both {
            replace: render_replace(leading_tags, translated_body, format),
            bilingual: render_bilingual(
                leading_tags,
                original_body,
                translated_body,
                format,
                config,
            ),
        },
    }
}

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

/// Scans `text` for well-formed `{...}` override blocks.
///
/// Unbalanced `{` or `}` are treated as literal text: if an unmatched `{` is followed
/// by another `{` before a `}`, the earlier `{` remains literal and the inner `{` pairs
/// with the `}`.
fn well_formed_brace_spans(text: &str) -> Vec<(usize, usize)> {
    let mut spans = Vec::new();
    let mut open_idx: Option<usize> = None;

    for (idx, byte) in text.bytes().enumerate() {
        match byte {
            b'{' => open_idx = Some(idx),
            b'}' => {
                if let Some(start) = open_idx.take() {
                    spans.push((start, idx + 1));
                }
            }
            _ => {}
        }
    }

    spans
}

/// Finds non-overlapping inline SRT tags (`<i>`, `</i>`, `<b>`, `</b>`, `<u>`, `</u>`,
/// `<font ...>`, `</font>`, and `{\an1}`..`{\an9}`).
fn find_srt_inline_spans(text: &str) -> Vec<(usize, usize)> {
    let mut spans = Vec::new();
    let bytes = text.as_bytes();
    let mut i = 0;

    while i < bytes.len() {
        if bytes[i] == b'{' {
            if let Some(end) = match_srt_an_tag(text, i) {
                spans.push((i, end));
                i = end;
                continue;
            }
        } else if bytes[i] == b'<'
            && let Some((end, _)) = match_srt_html_tag(text, i)
        {
            spans.push((i, end));
            i = end;
            continue;
        }
        i += 1;
    }

    spans
}

fn match_srt_an_tag(text: &str, start: usize) -> Option<usize> {
    let rest = text.get(start..)?;
    let bytes = rest.as_bytes();
    if bytes.len() >= 6
        && bytes[0] == b'{'
        && bytes[1] == b'\\'
        && bytes[2] == b'a'
        && bytes[3] == b'n'
        && matches!(bytes[4], b'1'..=b'9')
        && bytes[5] == b'}'
    {
        Some(start + 6)
    } else {
        None
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SrtHtmlTag {
    OpenItalic,
    CloseItalic,
    OpenBold,
    CloseBold,
    OpenUnderline,
    CloseUnderline,
    OpenFont,
    CloseFont,
}

fn match_srt_html_tag(text: &str, start: usize) -> Option<(usize, SrtHtmlTag)> {
    const FIXED: [(&[u8], SrtHtmlTag); 7] = [
        (b"<i>", SrtHtmlTag::OpenItalic),
        (b"</i>", SrtHtmlTag::CloseItalic),
        (b"<b>", SrtHtmlTag::OpenBold),
        (b"</b>", SrtHtmlTag::CloseBold),
        (b"<u>", SrtHtmlTag::OpenUnderline),
        (b"</u>", SrtHtmlTag::CloseUnderline),
        (b"</font>", SrtHtmlTag::CloseFont),
    ];

    let rest = text.get(start..)?;
    let bytes = rest.as_bytes();

    for (pat, kind) in FIXED {
        if bytes.len() >= pat.len() && bytes[..pat.len()].eq_ignore_ascii_case(pat) {
            return Some((start + pat.len(), kind));
        }
    }

    if bytes.len() >= 6 && bytes[..5].eq_ignore_ascii_case(b"<font") {
        let next = bytes[5];
        if next == b'>' {
            return Some((start + 6, SrtHtmlTag::OpenFont));
        }
        if next.is_ascii_whitespace() {
            // Find closing '>' without crossing an unclosed '<'.
            for (offset, &b) in bytes.iter().enumerate().skip(6) {
                if b == b'>' {
                    return Some((start + offset + 1, SrtHtmlTag::OpenFont));
                }
                if b == b'<' {
                    return None;
                }
            }
        }
    }

    None
}

fn find_leading_tags_end(text: &str, format: SubtitleFormat) -> usize {
    match format {
        SubtitleFormat::Ssa | SubtitleFormat::Ass => {
            let mut end = 0;
            for (span_start, span_end) in well_formed_brace_spans(text) {
                if span_start == end {
                    end = span_end;
                } else {
                    break;
                }
            }
            end
        }
        SubtitleFormat::Srt => {
            let mut end = 0;
            while let Some(next_end) = match_srt_an_tag(text, end) {
                end = next_end;
            }
            end
        }
    }
}

fn choose_collision_free_prefix(body: &str) -> String {
    let mut k = 0;
    loop {
        let candidate = format!("<{}t", "_".repeat(k));
        if !body.contains(&candidate) {
            return candidate;
        }
        k += 1;
    }
}

fn flatten_line_breaks(text: &str, format: SubtitleFormat) -> String {
    let normalized = normalize_to_prompt_breaks(text);
    let segments: Vec<&str> = normalized
        .split("\\N")
        .map(str::trim)
        .filter(|seg| !seg.is_empty())
        .collect();

    if segments.is_empty() {
        return String::new();
    }

    let mut out = String::with_capacity(normalized.len());
    out.push_str(segments[0]);

    for pair in segments.windows(2) {
        let left = pair[0];
        let right = pair[1];
        let no_space = match (
            last_visible_char(left, format),
            first_visible_char(right, format),
        ) {
            (Some(l), Some(r)) => is_no_space_cjk(l) && is_no_space_cjk(r),
            _ => false,
        };
        if !no_space {
            out.push(' ');
        }
        out.push_str(right);
    }

    out
}

fn strip_inline_tags(text: &str, format: SubtitleFormat) -> String {
    let spans = match format {
        SubtitleFormat::Ssa | SubtitleFormat::Ass => well_formed_brace_spans(text),
        SubtitleFormat::Srt => find_srt_inline_spans(text),
    };
    let mut visible = String::with_capacity(text.len());
    let mut cursor = 0;
    for (start, end) in spans {
        if start > cursor {
            visible.push_str(&text[cursor..start]);
        }
        cursor = end;
    }
    if cursor < text.len() {
        visible.push_str(&text[cursor..]);
    }
    visible
}

fn last_visible_char(segment: &str, format: SubtitleFormat) -> Option<char> {
    strip_inline_tags(segment, format).trim_end().chars().last()
}

fn first_visible_char(segment: &str, format: SubtitleFormat) -> Option<char> {
    strip_inline_tags(segment, format)
        .trim_start()
        .chars()
        .next()
}

/// Returns `true` for Han ideographs, Hiragana, Katakana, Bopomofo, and CJK/fullwidth
/// punctuation; explicitly returns `false` for Korean Hangul (which uses word spaces).
const fn is_no_space_cjk(ch: char) -> bool {
    let cp = ch as u32;
    matches!(
        cp,
        // CJK Radicals Supplement & Kangxi Radicals
        0x2E80..=0x2FDF
        // CJK Symbols and Punctuation (excluding U+3000 ideographic space, trimmed already)
        | 0x3001..=0x303F
        // Hiragana & Katakana
        | 0x3040..=0x30FF
        // Bopomofo
        | 0x3100..=0x312F
        | 0x31A0..=0x31BF
        // Katakana Phonetic Extensions
        | 0x31F0..=0x31FF
        // CJK Unified Ideographs Extension A & CJK Unified Ideographs
        | 0x3400..=0x4DBF
        | 0x4E00..=0x9FFF
        // CJK Compatibility Ideographs & Vertical Forms
        | 0xF900..=0xFAFF
        | 0xFE30..=0xFE4F
        // Fullwidth ASCII / Punctuation & Halfwidth Katakana
        | 0xFF01..=0xFF60
        | 0xFF65..=0xFF9F
        // Kana Supplement / Extended-A/B / Small Kana Extension
        | 0x1B000..=0x1B16F
        // CJK Unified Ideographs Extensions B..I & Compatibility Supplement
        | 0x20000..=0x323AF
    )
}

fn balance_inline_tags(top: &str, format: SubtitleFormat) -> String {
    match format {
        SubtitleFormat::Ssa | SubtitleFormat::Ass => balance_ass_inline_tags(top),
        SubtitleFormat::Srt => balance_srt_inline_tags(top),
    }
}

fn balance_ass_inline_tags(top: &str) -> String {
    let mut italic = false;
    let mut bold = false;
    let mut underline = false;
    let mut strikeout = false;

    for (start, end) in well_formed_brace_spans(top) {
        let inner = &top[start + 1..end - 1];
        for raw_seg in inner.split('\\').skip(1) {
            let seg = raw_seg.trim();
            match seg {
                "i1" => italic = true,
                "i0" => italic = false,
                "u1" => underline = true,
                "u0" => underline = false,
                "s1" => strikeout = true,
                "s0" => strikeout = false,
                _ if seg.starts_with('r') => {
                    italic = false;
                    bold = false;
                    underline = false;
                    strikeout = false;
                }
                _ if is_ass_bold_tag(seg).is_some() => {
                    bold = is_ass_bold_tag(seg).unwrap_or(false);
                }
                _ => {}
            }
        }
    }

    if !(italic || bold || underline || strikeout) {
        return top.to_owned();
    }

    let mut out = String::with_capacity(top.len() + 16);
    out.push_str(top);
    out.push('{');
    if italic {
        out.push_str("\\i0");
    }
    if bold {
        out.push_str("\\b0");
    }
    if underline {
        out.push_str("\\u0");
    }
    if strikeout {
        out.push_str("\\s0");
    }
    out.push('}');
    out
}

fn is_ass_bold_tag(seg: &str) -> Option<bool> {
    let digits = seg.strip_prefix('b')?;
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    Some(digits.bytes().any(|b| b != b'0'))
}

fn balance_srt_inline_tags(top: &str) -> String {
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum Kind {
        Italic,
        Bold,
        Underline,
        Font,
    }

    let mut stack: Vec<Kind> = Vec::new();
    let bytes = top.as_bytes();
    let mut i = 0;

    while i < bytes.len() {
        if bytes[i] == b'<'
            && let Some((end, tag)) = match_srt_html_tag(top, i)
        {
            match tag {
                SrtHtmlTag::OpenItalic => stack.push(Kind::Italic),
                SrtHtmlTag::OpenBold => stack.push(Kind::Bold),
                SrtHtmlTag::OpenUnderline => stack.push(Kind::Underline),
                SrtHtmlTag::OpenFont => stack.push(Kind::Font),
                SrtHtmlTag::CloseItalic => remove_last_kind(&mut stack, &Kind::Italic),
                SrtHtmlTag::CloseBold => remove_last_kind(&mut stack, &Kind::Bold),
                SrtHtmlTag::CloseUnderline => remove_last_kind(&mut stack, &Kind::Underline),
                SrtHtmlTag::CloseFont => remove_last_kind(&mut stack, &Kind::Font),
            }
            i = end;
            continue;
        }
        i += 1;
    }

    if stack.is_empty() {
        return top.to_owned();
    }

    let mut out = String::with_capacity(top.len() + stack.len() * 7);
    out.push_str(top);
    while let Some(kind) = stack.pop() {
        match kind {
            Kind::Italic => out.push_str("</i>"),
            Kind::Bold => out.push_str("</b>"),
            Kind::Underline => out.push_str("</u>"),
            Kind::Font => out.push_str("</font>"),
        }
    }
    out
}

fn remove_last_kind<T: PartialEq>(stack: &mut Vec<T>, target: &T) {
    if let Some(pos) = stack.iter().rposition(|item| item == target) {
        stack.remove(pos);
    }
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::domain::OutputMode;

    #[test]
    fn empty_and_tag_only_visible_text() {
        assert!(!has_visible_text("", SubtitleFormat::Ass));
        assert!(!has_visible_text("   \t\r\n  ", SubtitleFormat::Srt));
        assert!(!has_visible_text(
            r"{\pos(100,200)}{\fad(100,100)}",
            SubtitleFormat::Ass
        ));
        assert!(!has_visible_text(
            r"{\i1}  \N \h {\i0}",
            SubtitleFormat::Ass
        ));
        assert!(!has_visible_text(
            "{\\an8}<i><FONT color=\"#fff\">  \n </font></i>",
            SubtitleFormat::Srt
        ));

        assert!(has_visible_text(r"{\i1}Hi{\i0}", SubtitleFormat::Ass));
        assert!(has_visible_text("{unbalanced", SubtitleFormat::Ass));
        assert!(has_visible_text("{literal}", SubtitleFormat::Srt));
    }

    #[test]
    fn leading_tags_single_and_chained_ass_and_srt() {
        let single_ass = mask_cue(r"{\an8}Hello world", SubtitleFormat::Ass);
        assert_eq!(single_ass.leading_tags, r"{\an8}");
        assert_eq!(single_ass.original_body, "Hello world");
        assert_eq!(single_ass.masked_text, "Hello world");
        assert_eq!(single_ass.placeholders, Vec::<String>::new());

        let chained_ass = mask_cue(
            r"{\pos(640,50)}{\fad(200,200)}Hello {\i1}there{\i0}",
            SubtitleFormat::Ass,
        );
        assert_eq!(chained_ass.leading_tags, r"{\pos(640,50)}{\fad(200,200)}");
        assert_eq!(chained_ass.original_body, r"Hello {\i1}there{\i0}");
        assert_eq!(chained_ass.masked_text, "Hello <t0>there<t1>");
        assert_eq!(chained_ass.placeholders, vec![r"{\i1}", r"{\i0}"]);

        let srt = mask_cue(
            r##"{\an8}<I><FONT color="#fff">Hello</font></i>"##,
            SubtitleFormat::Srt,
        );
        assert_eq!(srt.leading_tags, r"{\an8}");
        assert_eq!(
            srt.original_body,
            r##"<I><FONT color="#fff">Hello</font></i>"##
        );
        assert_eq!(srt.masked_text, "<t0><t1>Hello<t2><t3>");
        assert_eq!(
            srt.placeholders,
            vec!["<I>", r##"<FONT color="#fff">"##, "</font>", "</i>"]
        );
    }

    #[test]
    fn mid_sentence_ass_mask_and_restore() {
        let masked = mask_cue(r"Look at {\c&H00FF00&}that{\r} sign!", SubtitleFormat::Ass);
        assert_eq!(masked.leading_tags, "");
        assert_eq!(masked.masked_text, "Look at <t0>that<t1> sign!");

        let restored =
            validate_and_restore(&masked, "Mira <t0>ese<t1> cartel!", SubtitleFormat::Ass)
                .expect("valid restoration");
        assert_eq!(restored, r"Mira {\c&H00FF00&}ese{\r} cartel!");
    }

    #[test]
    fn collision_free_placeholder_prefix_selection() {
        let cue1 = mask_cue(r"Use <t0> for {\i1}emphasis{\i0}", SubtitleFormat::Ass);
        assert_eq!(cue1.placeholder_prefix, "<_t");
        assert_eq!(cue1.masked_text, "Use <t0> for <_t0>emphasis<_t1>");

        let restored1 = validate_and_restore(
            &cue1,
            "Usa <t0> para <_t0>énfasis<_t1>",
            SubtitleFormat::Ass,
        )
        .expect("valid");
        assert_eq!(restored1, r"Usa <t0> para {\i1}énfasis{\i0}");

        let cue2 = mask_cue(
            r"Both <t0> and <_t0> with {\b1}bold{\b0}",
            SubtitleFormat::Ass,
        );
        assert_eq!(cue2.placeholder_prefix, "<__t");
        assert_eq!(
            cue2.masked_text,
            "Both <t0> and <_t0> with <__t0>bold<__t1>"
        );
    }

    #[test]
    fn placeholder_validation_rejects_missing_duplicate_or_unexpected() {
        let masked = mask_cue(r"{\an8}Hi {\i1}world{\i0}", SubtitleFormat::Ass);

        assert!(matches!(
            validate_and_restore(&masked, "Hola <t0>mundo", SubtitleFormat::Ass),
            Err(TagError::MissingPlaceholder { ref token }) if token == "<t1>"
        ));
        assert!(matches!(
            validate_and_restore(&masked, "Hola <t0><t0>mundo<t1>", SubtitleFormat::Ass),
            Err(TagError::DuplicatePlaceholder { ref token, count: 2 }) if token == "<t0>"
        ));
        assert!(matches!(
            validate_and_restore(&masked, "Hola <t0>mundo<t1><t2>", SubtitleFormat::Ass),
            Err(TagError::UnexpectedPlaceholder { ref token }) if token == "<t2>"
        ));

        // Leading-zero placeholder bypass (`<t00>`) must be rejected.
        let one_tag = mask_cue(r"Hello {\i1}world", SubtitleFormat::Ass);
        assert!(matches!(
            validate_and_restore(&one_tag, "Hello <t0> and <t00>", SubtitleFormat::Ass),
            Err(TagError::UnexpectedPlaceholder { ref token }) if token == "<t00>"
        ));

        // Hallucinated `<t0>` when source had zero inline tags must be rejected.
        let no_tags = mask_cue("Hello", SubtitleFormat::Ass);
        assert!(matches!(
            validate_and_restore(&no_tags, "Hola <t0>", SubtitleFormat::Ass),
            Err(TagError::UnexpectedPlaceholder { ref token }) if token == "<t0>"
        ));

        // Legitimately reordered placeholders (e.g., due to target grammar) are accepted.
        let two_spans = mask_cue(
            r"See {\i1}first{\i0} and {\b1}second{\b0}",
            SubtitleFormat::Ass,
        );
        let reordered = validate_and_restore(
            &two_spans,
            "Mira <t2>segundo<t3> y <t0>primero<t1>",
            SubtitleFormat::Ass,
        )
        .expect("reordered placeholders allowed");
        assert_eq!(reordered, r"Mira {\b1}segundo{\b0} y {\i1}primero{\i0}");
    }

    #[test]
    fn unbalanced_braces_in_source_vs_injected_braces_in_ass_output() {
        let unbalanced_src = mask_cue(r"Math {a + b and {\i1}italic{\i0}", SubtitleFormat::Ass);
        assert_eq!(unbalanced_src.masked_text, "Math {a + b and <t0>italic<t1>");

        // Preserving literal unbalanced brace from source is allowed.
        let ok = validate_and_restore(
            &unbalanced_src,
            "Mates {a + b y <t0>cursiva<t1>",
            SubtitleFormat::Ass,
        )
        .expect("preserving source unbalanced brace is allowed");
        assert_eq!(ok, r"Mates {a + b y {\i1}cursiva{\i0}");

        // Injecting extra `{` or `}` (like `{\p1}`) is rejected in ASS/SSA.
        let clean_src = mask_cue("Hello world", SubtitleFormat::Ass);
        assert!(matches!(
            validate_and_restore(&clean_src, r"{\p1}Hello", SubtitleFormat::Ass),
            Err(TagError::InjectedBraces { .. })
        ));
        assert!(matches!(
            validate_and_restore(
                &unbalanced_src,
                "Mates {a + {b <t0>c<t1>",
                SubtitleFormat::Ass
            ),
            Err(TagError::InjectedBraces { .. })
        ));

        // Reverse-ordered unbalanced source braces `} text {` must still reject `{\p1} text`.
        let reverse_unbalanced = mask_cue("} text {", SubtitleFormat::Ass);
        assert!(matches!(
            validate_and_restore(&reverse_unbalanced, r"{\p1} text", SubtitleFormat::Ass),
            Err(TagError::InjectedBraces { .. })
        ));
        assert_eq!(
            validate_and_restore(&reverse_unbalanced, "} texto {", SubtitleFormat::Ass)
                .expect("preserving reverse literal braces is allowed"),
            "} texto {"
        );
    }

    #[test]
    fn control_chars_and_line_break_normalization() {
        let masked = mask_cue("Line 1\r\nLine 2\rLine 3\nLine\t4", SubtitleFormat::Srt);
        assert_eq!(masked.masked_text, r"Line 1\NLine 2\NLine 3\NLine 4");

        let restored =
            validate_and_restore(&masked, "Línea 1\r\nLínea 2\nLínea\t3", SubtitleFormat::Srt)
                .expect("valid breaks/tabs");
        assert_eq!(restored, r"Línea 1\NLínea 2\NLínea 3");

        assert_eq!(
            finalize_format_breaks(&restored, SubtitleFormat::Srt),
            "Línea 1\nLínea 2\nLínea 3"
        );
        assert_eq!(
            finalize_format_breaks(&restored, SubtitleFormat::Ass),
            r"Línea 1\NLínea 2\NLínea 3"
        );

        let clean = mask_cue("Hello", SubtitleFormat::Ass);
        assert_eq!(
            validate_and_restore(&clean, "Bad\0char", SubtitleFormat::Ass),
            Err(TagError::ControlCharacter { code: 0 })
        );
        assert_eq!(
            validate_and_restore(&clean, "Bad\x07bell", SubtitleFormat::Ass),
            Err(TagError::ControlCharacter { code: 0x07 })
        );
    }

    #[test]
    fn ass_drawing_detection() {
        assert!(is_ass_drawing(r"{\p1}m 0 0 l 100 0 100 100 0 100"));
        assert!(is_ass_drawing(r"{\p2}m 0 0 l 10 10"));
        assert!(is_ass_drawing(r"{\p10}m 0 0 l 10 10"));
        // Mixed drawing + text is fail-safe skipped.
        assert!(is_ass_drawing(r"Hello {\p1}m 0 0 l 10 10{\p0} world"));

        // Non-drawing tags starting with `\p` or `\p0`.
        assert!(!is_ass_drawing(r"{\pos(320,240)}Hello"));
        assert!(!is_ass_drawing(r"{\pbo-10}Hello"));
        assert!(!is_ass_drawing(r"{\phi}Hello"));
        assert!(!is_ass_drawing(r"{\p0}Hello"));
        assert!(!is_ass_drawing(r"Plain \p1 text outside braces"));
    }

    #[test]
    fn bilingual_order_and_single_leading_tags() {
        let masked = mask_cue(r"{\an8}{\pos(10,20)}Line A\NLine B", SubtitleFormat::Ass);
        let translated = r"Línea A\NLínea B";

        let bi_trans_first = render_bilingual(
            &masked.leading_tags,
            &masked.original_body,
            translated,
            SubtitleFormat::Ass,
            BilingualConfig {
                order: BilingualOrder::TranslatedFirst,
                line_breaks: BilingualLineBreaks::Preserve,
            },
        );
        assert_eq!(
            bi_trans_first,
            r"{\an8}{\pos(10,20)}Línea A\NLínea B\NLine A\NLine B"
        );

        let bi_orig_first = render_bilingual(
            &masked.leading_tags,
            &masked.original_body,
            translated,
            SubtitleFormat::Ass,
            BilingualConfig {
                order: BilingualOrder::OriginalFirst,
                line_breaks: BilingualLineBreaks::Preserve,
            },
        );
        assert_eq!(
            bi_orig_first,
            r"{\an8}{\pos(10,20)}Line A\NLine B\NLínea A\NLínea B"
        );

        let both = render_cue(
            &masked.leading_tags,
            &masked.original_body,
            translated,
            SubtitleFormat::Ass,
            OutputMode::Both(BilingualConfig {
                order: BilingualOrder::TranslatedFirst,
                line_breaks: BilingualLineBreaks::Flatten,
            }),
        );
        assert_eq!(
            both,
            RenderedCue::Both {
                replace: r"{\an8}{\pos(10,20)}Línea A\NLínea B".to_owned(),
                bilingual: r"{\an8}{\pos(10,20)}Línea A Línea B\NLine A Line B".to_owned(),
            }
        );
    }

    #[test]
    fn bilingual_flatten_cjk_vs_hangul_and_latin() {
        let cfg = BilingualConfig {
            order: BilingualOrder::TranslatedFirst,
            line_breaks: BilingualLineBreaks::Flatten,
        };

        // Han ideographs, Hiragana, Katakana join without spaces, trimming around `\N`.
        let ja = render_bilingual(
            "",
            "Hello \n world",
            "今日 は \n テスト",
            SubtitleFormat::Ass,
            cfg,
        );
        assert_eq!(ja, r"今日 はテスト\NHello world");

        let zh = render_bilingual("", "A\nB", "你好  \\N  世界", SubtitleFormat::Ass, cfg);
        assert_eq!(zh, r"你好世界\NA B");

        // Korean Hangul uses word spaces, so flatten MUST join with a space.
        let ko = render_bilingual("", "One\nTwo", "안녕 \n 하세요", SubtitleFormat::Srt, cfg);
        assert_eq!(ko, "안녕 하세요\nOne Two");

        // CJK + Latin boundary joins with a space.
        let mixed = render_bilingual("", "A\nB", "東京\nStation", SubtitleFormat::Ass, cfg);
        assert_eq!(mixed, r"東京 Station\NA B");

        // Tagged CJK segments inspect visible boundary chars across inline tags.
        let tagged_ja = render_bilingual(
            "",
            "A",
            r"{\i1}今日{\i0}\N{\i1}世界{\i0}",
            SubtitleFormat::Ass,
            cfg,
        );
        assert_eq!(tagged_ja, r"{\i1}今日{\i0}{\i1}世界{\i0}\NA");
    }

    #[test]
    fn bilingual_balances_unclosed_ass_and_srt_inline_tags() {
        let cfg = BilingualConfig {
            order: BilingualOrder::TranslatedFirst,
            line_breaks: BilingualLineBreaks::Preserve,
        };

        // ASS: `\i1` + `\b700` left open on top -> closed with `{\i0\b0}` before `\N`.
        let ass_open = render_bilingual(
            r"{\an8}",
            "Original",
            r"{\i1}{\b700}Translated",
            SubtitleFormat::Ass,
            cfg,
        );
        assert_eq!(ass_open, r"{\an8}{\i1}{\b700}Translated{\i0\b0}\NOriginal");

        // ASS: `\r` resets open toggles so no redundant closing block is emitted.
        let ass_reset = render_bilingual(
            "",
            "Original",
            r"{\i1\b700}Emph{\r} normal",
            SubtitleFormat::Ass,
            cfg,
        );
        assert_eq!(ass_reset, r"{\i1\b700}Emph{\r} normal\NOriginal");

        // SRT: unclosed `<i><font ...>` closed in LIFO order before `\n`.
        let srt_open = render_bilingual(
            r"{\an8}",
            "Original",
            r##"<I><FONT color="#0f0">Translated"##,
            SubtitleFormat::Srt,
            cfg,
        );
        assert_eq!(
            srt_open,
            "{\\an8}<I><FONT color=\"#0f0\">Translated</font></i>\nOriginal"
        );

        // OriginalFirst balances unclosed tags on the original half when it is on top.
        let orig_first_srt = render_bilingual(
            "",
            "<i>Original",
            "Translated",
            SubtitleFormat::Srt,
            BilingualConfig {
                order: BilingualOrder::OriginalFirst,
                line_breaks: BilingualLineBreaks::Preserve,
            },
        );
        assert_eq!(orig_first_srt, "<i>Original</i>\nTranslated");
    }

    #[test]
    fn render_normalizes_raw_newlines_in_ass_replace_and_preserve_bilingual() {
        assert_eq!(
            render_replace(r"{\an8}", "Line 1\r\nLine 2\nLine 3", SubtitleFormat::Ass),
            r"{\an8}Line 1\NLine 2\NLine 3"
        );
        assert_eq!(
            render_bilingual(
                r"{\an8}",
                "Orig 1\r\nOrig 2",
                "Trans 1\nTrans 2",
                SubtitleFormat::Ass,
                BilingualConfig {
                    order: BilingualOrder::TranslatedFirst,
                    line_breaks: BilingualLineBreaks::Preserve,
                },
            ),
            r"{\an8}Trans 1\NTrans 2\NOrig 1\NOrig 2"
        );
    }
}
