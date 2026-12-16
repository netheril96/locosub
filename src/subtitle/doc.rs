use std::collections::HashMap;

use crate::domain::{
    CueIndex, OutputMode, PromptId, Sha256Hex, SkipStyles, SubtitleFormat, TimestampMs,
};
use crate::error::SubtitleError;
use crate::subtitle::tags::{self, MaskedCue};

/// Projected translatable subtitle cue with dense 1-based [`PromptId`] and masked text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TranslatableCue {
    pub prompt_id: PromptId,
    pub cue_index: CueIndex,
    pub start_ms: TimestampMs,
    pub end_ms: TimestampMs,
    pub speaker: Option<String>,
    pub style: Option<String>,
    pub raw_text: String,
    pub raw_sha256: Sha256Hex,
    pub masked: MaskedCue,
}

/// Serialized subtitle outputs (UTF-8 without BOM) matching [`OutputMode`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RenderedDocument {
    Replace(String),
    Bilingual(String),
    Both { replace: String, bilingual: String },
}

/// Output from [`SubtitleDocument::render_document`] paired with any composer warnings.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RenderedOutput {
    pub document: RenderedDocument,
    pub warnings: Vec<String>,
}

/// Concrete subtitle document wrapping [`subcue::Subtitles`] and its source [`SubtitleFormat`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SubtitleDocument {
    subtitles: subcue::Subtitles,
    format: SubtitleFormat,
}

impl SubtitleDocument {
    /// Parses decoded UTF-8 subtitle text in the specified [`SubtitleFormat`].
    ///
    /// # Errors
    /// Returns [`SubtitleError::EmptyFile`] if `text` is empty/whitespace-only, or
    /// [`SubtitleError::Parse`] if parsing fails, yields negative timestamps, or
    /// produces zero cues on non-empty SRT input.
    pub fn parse(text: &str, format: SubtitleFormat) -> Result<Self, SubtitleError> {
        if text.trim().is_empty() {
            return Err(SubtitleError::EmptyFile);
        }

        let subtitles = match format {
            SubtitleFormat::Srt => subcue::parse_srt(text.as_bytes()),
            SubtitleFormat::Ssa | SubtitleFormat::Ass => subcue::parse_ass(text.as_bytes()),
        }
        .map_err(|err| SubtitleError::Parse {
            format,
            reason: err.to_string(),
        })?;

        if format == SubtitleFormat::Srt && subtitles.cues.is_empty() {
            return Err(SubtitleError::Parse {
                format,
                reason: "no valid SRT cues found".to_owned(),
            });
        }

        for (idx, cue) in subtitles.cues.iter().enumerate() {
            if u64::try_from(cue.start.0).is_err() || u64::try_from(cue.end.0).is_err() {
                return Err(SubtitleError::Parse {
                    format,
                    reason: format!("negative timestamp in cue {idx}"),
                });
            }
        }

        Ok(Self { subtitles, format })
    }

    #[must_use]
    pub const fn format(&self) -> SubtitleFormat {
        self.format
    }

    /// Number of timed dialogue cues (`subtitles.cues.len()`) indexed by [`CueIndex`].
    #[must_use]
    pub fn cue_count(&self) -> usize {
        self.subtitles.cues.len()
    }

    /// Projects translatable cues in order, skipping ASS drawings, excluded styles,
    /// and cues with no visible text.
    ///
    /// # Errors
    /// Returns [`SubtitleError::ControlCharacterInCue`] if a cue contains disallowed
    /// C0 control characters, or [`SubtitleError::NoTranslatableCues`] if zero cues
    /// remain after filtering.
    pub fn extract_translatable_cues(
        &self,
        skip_styles: &SkipStyles,
    ) -> Result<Vec<TranslatableCue>, SubtitleError> {
        let mut translatable = Vec::with_capacity(self.subtitles.cues.len());

        for (idx, cue) in self.subtitles.cues.iter().enumerate() {
            let cue_index = CueIndex::new(idx);

            if matches!(self.format, SubtitleFormat::Ssa | SubtitleFormat::Ass) {
                if tags::is_ass_drawing(&cue.text) {
                    continue;
                }
                if let Some(ass) = &cue.ass
                    && skip_styles.contains(&ass.style)
                {
                    continue;
                }
            }

            if !tags::has_visible_text(&cue.text, self.format) {
                continue;
            }

            tags::normalize_and_validate_controls(&cue.text)
                .map_err(|_| SubtitleError::ControlCharacterInCue { cue_index })?;

            let start_ms =
                TimestampMs::new(
                    u64::try_from(cue.start.0).map_err(|_| SubtitleError::Parse {
                        format: self.format,
                        reason: format!("negative start timestamp in cue {idx}"),
                    })?,
                );
            let end_ms =
                TimestampMs::new(u64::try_from(cue.end.0).map_err(|_| SubtitleError::Parse {
                    format: self.format,
                    reason: format!("negative end timestamp in cue {idx}"),
                })?);

            let speaker = cue
                .ass
                .as_ref()
                .map(|ass| ass.name.trim())
                .filter(|name| !name.is_empty())
                .map(str::to_owned);
            let style = cue
                .ass
                .as_ref()
                .map(|ass| ass.style.trim())
                .filter(|style_name| !style_name.is_empty())
                .map(str::to_owned);

            let raw_sha256 = Sha256Hex::sha256_bytes(cue.text.as_bytes());
            let masked = tags::mask_cue(&cue.text, self.format);
            let prompt_id = PromptId::from_one_based(translatable.len() + 1)?;

            translatable.push(TranslatableCue {
                prompt_id,
                cue_index,
                start_ms,
                end_ms,
                speaker,
                style,
                raw_text: cue.text.clone(),
                raw_sha256,
                masked,
            });
        }

        if translatable.is_empty() {
            return Err(SubtitleError::NoTranslatableCues);
        }

        Ok(translatable)
    }

    /// Renders `replace`, `bilingual`, or `both` subtitle outputs from pure translated bodies.
    ///
    /// # Errors
    /// Returns [`SubtitleError::InvalidCueIndex`] if a cue index is out of bounds,
    /// [`SubtitleError::MissingTranslation`] if any translatable cue lacks a translation,
    /// or [`SubtitleError::Serialize`] if composed bytes are invalid UTF-8.
    pub fn render_document(
        &self,
        cues: &[TranslatableCue],
        translations: &HashMap<CueIndex, String>,
        output_mode: OutputMode,
    ) -> Result<RenderedOutput, SubtitleError> {
        for cue in cues {
            if cue.cue_index.get() >= self.subtitles.cues.len() {
                return Err(SubtitleError::InvalidCueIndex {
                    cue_index: cue.cue_index,
                });
            }
            if !translations.contains_key(&cue.cue_index) {
                return Err(SubtitleError::MissingTranslation {
                    cue_index: cue.cue_index,
                });
            }
        }

        match output_mode {
            OutputMode::Replace => {
                let (replace, warnings) =
                    self.compose_with_mapper(cues, translations, |cue, translated| {
                        tags::render_replace(&cue.masked.leading_tags, translated, self.format)
                    })?;
                Ok(RenderedOutput {
                    document: RenderedDocument::Replace(replace),
                    warnings,
                })
            }
            OutputMode::Bilingual(config) => {
                let (bilingual, warnings) =
                    self.compose_with_mapper(cues, translations, |cue, translated| {
                        tags::render_bilingual(
                            &cue.masked.leading_tags,
                            &cue.masked.original_body,
                            translated,
                            self.format,
                            config,
                        )
                    })?;
                Ok(RenderedOutput {
                    document: RenderedDocument::Bilingual(bilingual),
                    warnings,
                })
            }
            OutputMode::Both(config) => {
                let (replace, mut warnings) =
                    self.compose_with_mapper(cues, translations, |cue, translated| {
                        tags::render_replace(&cue.masked.leading_tags, translated, self.format)
                    })?;
                let (bilingual, bi_warnings) =
                    self.compose_with_mapper(cues, translations, |cue, translated| {
                        tags::render_bilingual(
                            &cue.masked.leading_tags,
                            &cue.masked.original_body,
                            translated,
                            self.format,
                            config,
                        )
                    })?;
                for warning in bi_warnings {
                    if !warnings.contains(&warning) {
                        warnings.push(warning);
                    }
                }
                Ok(RenderedOutput {
                    document: RenderedDocument::Both { replace, bilingual },
                    warnings,
                })
            }
        }
    }

    fn compose_with_mapper<F>(
        &self,
        cues: &[TranslatableCue],
        translations: &HashMap<CueIndex, String>,
        mut render_fn: F,
    ) -> Result<(String, Vec<String>), SubtitleError>
    where
        F: FnMut(&TranslatableCue, &str) -> String,
    {
        let mut cloned = self.subtitles.clone();
        for cue in cues {
            let translated =
                translations
                    .get(&cue.cue_index)
                    .ok_or(SubtitleError::MissingTranslation {
                        cue_index: cue.cue_index,
                    })?;
            let slot =
                cloned
                    .cues
                    .get_mut(cue.cue_index.get())
                    .ok_or(SubtitleError::InvalidCueIndex {
                        cue_index: cue.cue_index,
                    })?;
            slot.text = render_fn(cue, translated);
        }

        let (bytes, raw_warnings) = cloned.compose();
        let text = String::from_utf8(bytes).map_err(|err| SubtitleError::Serialize {
            format: self.format,
            reason: err.to_string(),
        })?;
        let warnings = raw_warnings.into_iter().map(|w| format!("{w:?}")).collect();
        Ok((text, warnings))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::domain::{BilingualConfig, BilingualLineBreaks, BilingualOrder};

    #[test]
    fn srt_round_trip_fidelity_replace_bilingual_and_both() {
        let srt_input = "\
1
00:00:01,000 --> 00:00:03,500 X1:10 X2:200 Y1:10 Y2:50
{\\an8}<i>First</i> line
Second line

3
00:00:05,000 --> 00:00:07,250
Plain line
";

        let doc = SubtitleDocument::parse(srt_input, SubtitleFormat::Srt).expect("parse srt");
        let cues = doc
            .extract_translatable_cues(&SkipStyles::default())
            .expect("extract");
        assert_eq!(cues.len(), 2);
        assert_eq!(cues[0].prompt_id.get(), 1);
        assert_eq!(cues[0].cue_index.get(), 0);
        assert_eq!(cues[0].start_ms, TimestampMs::new(1_000));
        assert_eq!(cues[0].end_ms, TimestampMs::new(3_500));
        assert_eq!(cues[0].masked.leading_tags, r"{\an8}");
        assert_eq!(
            cues[0].masked.masked_text,
            r"<t0>First<t1> line\NSecond line"
        );
        assert_eq!(cues[1].prompt_id.get(), 2);

        let mut translations = HashMap::new();
        translations.insert(
            cues[0].cue_index,
            r"<i>Primera</i> línea\NSegunda línea".to_owned(),
        );
        translations.insert(cues[1].cue_index, "Línea simple".to_owned());

        let both = doc
            .render_document(
                &cues,
                &translations,
                OutputMode::Both(BilingualConfig {
                    order: BilingualOrder::TranslatedFirst,
                    line_breaks: BilingualLineBreaks::Flatten,
                }),
            )
            .expect("render both");
        assert_eq!(both.warnings, Vec::<String>::new());

        let RenderedDocument::Both { replace, bilingual } = both.document else {
            panic!("expected RenderedDocument::Both");
        };
        assert!(!replace.starts_with('\u{FEFF}'));
        assert!(replace.contains("1\n00:00:01,000 --> 00:00:03,500 X1:10 X2:200 Y1:10 Y2:50\n"));
        assert!(replace.contains("{\\an8}<i>Primera</i> línea\nSegunda línea\n"));
        assert!(replace.contains("3\n00:00:05,000 --> 00:00:07,250\nLínea simple\n"));

        assert!(!bilingual.starts_with('\u{FEFF}'));
        assert!(bilingual.contains(
            "{\\an8}<i>Primera</i> línea Segunda línea\n<i>First</i> line Second line\n"
        ));
    }

    #[test]
    fn ass_round_trip_fidelity_preserves_sections_comments_drawings_and_colors() {
        let ass_input = "\
[Script Info]
; Script generated by Aegisub
Title: Fidelity Test
ScriptType: v4.00+
PlayResX: 1920
PlayResY: 1080

[Aegisub Project Garbage]
Last Style Storage: Default
Audio File: episode01.mkv

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,Arial,48,&H00FFFFFF&,&H000000FF&,&H00000000&,&H80000000&,0,0,0,0,100,100,0,0,1,2,1,2,10,10,20,1
Style: Signs,Impact,40,&H00112233&,&H000000FF&,&H00000000&,&H00000000&,-1,0,0,0,100,100,0,0,1,2,0,8,10,10,10,1

[Fonts]
fontname: TestFont_0.ttf
!!0123456789

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
Comment: 0,0:00:00.00,0:00:01.00,Default,Editor,0,0,0,,Translator note: keep intact
Dialogue: 0,0:00:01.00,0:00:03.50,Default,Alice,0,0,0,,{\\an8\\pos(640,50)}Hello, {\\i1}world{\\i0}, really!
Dialogue: 1,0:00:04.00,0:00:06.00,Default,,0,0,0,,{\\p1}m 0 0 l 100 0 100 100 0 100
Dialogue: 0,0:00:06.50,0:00:08.00,Signs,SignActor,0,0,0,,ROAD CLOSED
Dialogue: 0,0:00:08.10,0:00:08.40,Default,Bob,0,0,0,,こんにちは\\N世界
Picture: 0,0:00:08.50,0:00:09.00,Default,,0,0,0,,image.png
";

        let doc = SubtitleDocument::parse(ass_input, SubtitleFormat::Ass).expect("parse ass");
        let skip = SkipStyles::from_csv("SIGNS");
        let cues = doc.extract_translatable_cues(&skip).expect("extract");

        // The two non-drawing Default Dialogue lines are translatable.
        assert_eq!(cues.len(), 2);
        assert_eq!(cues[0].prompt_id.get(), 1);
        assert_eq!(cues[0].speaker.as_deref(), Some("Alice"));
        assert_eq!(cues[0].style.as_deref(), Some("Default"));
        assert_eq!(cues[0].masked.leading_tags, r"{\an8\pos(640,50)}");
        assert_eq!(cues[0].masked.masked_text, "Hello, <t0>world<t1>, really!");
        assert_eq!(cues[1].prompt_id.get(), 2);
        assert_eq!(cues[1].speaker.as_deref(), Some("Bob"));

        let mut translations = HashMap::new();
        translations.insert(
            cues[0].cue_index,
            r"Hola, {\i1}mundo{\i0}, de verdad!".to_owned(),
        );
        translations.insert(cues[1].cue_index, r"Hola\Nmundo".to_owned());

        let rendered = doc
            .render_document(
                &cues,
                &translations,
                OutputMode::Both(BilingualConfig {
                    order: BilingualOrder::TranslatedFirst,
                    line_breaks: BilingualLineBreaks::Flatten,
                }),
            )
            .expect("render");
        assert_eq!(rendered.warnings, Vec::<String>::new());

        let RenderedDocument::Both { replace, bilingual } = rendered.document else {
            panic!("expected RenderedDocument::Both");
        };

        let comment_line =
            "Comment: 0,0:00:00.00,0:00:01.00,Default,Editor,0,0,0,,Translator note: keep intact";
        let drawing_line =
            "Dialogue: 1,0:00:04.00,0:00:06.00,Default,,0,0,0,,{\\p1}m 0 0 l 100 0 100 100 0 100";
        let signs_line = "Dialogue: 0,0:00:06.50,0:00:08.00,Signs,SignActor,0,0,0,,ROAD CLOSED";
        let picture_line = "Picture: 0,0:00:08.50,0:00:09.00,Default,,0,0,0,,image.png";

        for out in [&replace, &bilingual] {
            assert!(!out.starts_with('\u{FEFF}'));
            assert!(out.contains("; Script generated by Aegisub"));
            assert!(out.contains("[Aegisub Project Garbage]\nLast Style Storage: Default"));
            assert!(out.contains("Style: Default,Arial,48,&H00FFFFFF"));
            assert!(out.contains("[Fonts]\nfontname: TestFont_0.ttf\n!!0123456789"));
            assert!(out.contains(comment_line));
            assert!(out.contains(drawing_line));
            assert!(out.contains(signs_line));
            assert!(out.contains(picture_line));
        }

        let replace_alice = "Dialogue: 0,0:00:01.00,0:00:03.50,Default,Alice,0,0,0,,{\\an8\\pos(640,50)}Hola, {\\i1}mundo{\\i0}, de verdad!";
        let replace_bob = "Dialogue: 0,0:00:08.10,0:00:08.40,Default,Bob,0,0,0,,Hola\\Nmundo";
        let pos_comment = replace.find(comment_line).expect("comment");
        let pos_alice = replace.find(replace_alice).expect("alice");
        let pos_drawing = replace.find(drawing_line).expect("drawing");
        let pos_signs = replace.find(signs_line).expect("signs");
        let pos_bob = replace.find(replace_bob).expect("bob");
        let pos_picture = replace.find(picture_line).expect("picture");
        assert!(pos_comment < pos_alice);
        assert!(pos_alice < pos_drawing);
        assert!(pos_drawing < pos_signs);
        assert!(pos_signs < pos_bob);
        assert!(pos_bob < pos_picture);

        assert!(bilingual.contains(
            "Dialogue: 0,0:00:01.00,0:00:03.50,Default,Alice,0,0,0,,{\\an8\\pos(640,50)}Hola, {\\i1}mundo{\\i0}, de verdad!\\NHello, {\\i1}world{\\i0}, really!"
        ));
        assert!(bilingual.contains(
            "Dialogue: 0,0:00:08.10,0:00:08.40,Default,Bob,0,0,0,,Hola mundo\\Nこんにちは世界"
        ));
    }

    #[test]
    fn ssa_v4_styles_and_marked_events_round_trip() {
        let ssa_input = "\
[Script Info]
Title: Legacy SSA
ScriptType: v4.00

[V4 Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, TertiaryColour, BackColour, Bold, Italic, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, AlphaLevel, Encoding
Style: Default,Arial,20,&H00FFFFFF,&H0000FFFF,&H00000000,&H00000000,0,0,1,2,0,2,10,10,10,0,1

[Events]
Format: Marked, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
Dialogue: Marked=0,0:00:01.00,0:00:03.00,Default,Bob,0,0,0,,Legacy SSA line
";

        let doc = SubtitleDocument::parse(ssa_input, SubtitleFormat::Ssa).expect("parse ssa");
        let cues = doc
            .extract_translatable_cues(&SkipStyles::default())
            .expect("extract");
        assert_eq!(cues.len(), 1);
        assert_eq!(cues[0].speaker.as_deref(), Some("Bob"));

        let mut translations = HashMap::new();
        translations.insert(cues[0].cue_index, "Línea SSA".to_owned());

        let rendered = doc
            .render_document(&cues, &translations, OutputMode::Replace)
            .expect("render");
        assert_eq!(rendered.warnings, Vec::<String>::new());

        let RenderedDocument::Replace(out) = rendered.document else {
            panic!("expected RenderedDocument::Replace");
        };
        assert!(out.contains("ScriptType: v4.00+"));
        assert!(out.contains("[V4+ Styles]\nFormat: Name, Fontname,"));
        assert!(out.contains("Style: Default,Arial,20,&H00FFFFFF"));
        assert!(out.contains("[Events]\nFormat: Layer, Start, End,"));
        assert!(out.contains("Dialogue: 0,0:00:01.00,0:00:03.00,Default,Bob,0,0,0,,Línea SSA"));
    }

    #[test]
    fn fail_fast_on_empty_malformed_zero_cues_and_missing_translation() {
        assert!(matches!(
            SubtitleDocument::parse("   \n\t ", SubtitleFormat::Srt),
            Err(SubtitleError::EmptyFile)
        ));
        assert!(matches!(
            SubtitleDocument::parse("not an srt file\njust garbage", SubtitleFormat::Srt),
            Err(SubtitleError::Parse {
                format: SubtitleFormat::Srt,
                ..
            })
        ));
        assert!(matches!(
            SubtitleDocument::parse("not an ass file", SubtitleFormat::Ass),
            Err(SubtitleError::Parse {
                format: SubtitleFormat::Ass,
                ..
            })
        ));

        // Comments-only ASS parses cleanly, then fails on extract_translatable_cues.
        let comments_only = "\
[Script Info]
ScriptType: v4.00+

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
Comment: 0,0:00:01.00,0:00:02.00,Default,,0,0,0,,Only a comment
";
        let doc = SubtitleDocument::parse(comments_only, SubtitleFormat::Ass).expect("parse");
        assert!(matches!(
            doc.extract_translatable_cues(&SkipStyles::default()),
            Err(SubtitleError::NoTranslatableCues)
        ));

        // All cues skipped by --skip-styles -> NoTranslatableCues.
        let signs_only = "\
[Script Info]
ScriptType: v4.00+

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
Dialogue: 0,0:00:01.00,0:00:02.00,Signs,,0,0,0,,STOP
";
        let doc_signs = SubtitleDocument::parse(signs_only, SubtitleFormat::Ass).expect("parse");
        assert!(matches!(
            doc_signs.extract_translatable_cues(&SkipStyles::from_csv("signs")),
            Err(SubtitleError::NoTranslatableCues)
        ));

        // Missing translation in render_document fails fast.
        let cues = doc_signs
            .extract_translatable_cues(&SkipStyles::default())
            .expect("has 1 cue");
        let empty_map = HashMap::new();
        assert!(matches!(
            doc_signs.render_document(&cues, &empty_map, OutputMode::Replace),
            Err(SubtitleError::MissingTranslation { .. })
        ));
    }

    #[test]
    fn control_character_in_source_cue_fails_fast() {
        let srt_with_nul = "1\n00:00:01,000 --> 00:00:02,000\nBad\x07bell\n";
        let doc = SubtitleDocument::parse(srt_with_nul, SubtitleFormat::Srt).expect("parse");
        assert!(matches!(
            doc.extract_translatable_cues(&SkipStyles::default()),
            Err(SubtitleError::ControlCharacterInCue { .. })
        ));
    }
}
