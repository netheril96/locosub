use std::fmt;
use std::num::{NonZeroU32, NonZeroU64, NonZeroU128, NonZeroUsize};
use std::path::Path;
use std::str::FromStr;
use std::time::Duration;

use serde::{Deserialize, Deserializer, Serialize, Serializer};
use sha2::{Digest, Sha256};
use url::Url;

use crate::error::DomainError;

// ---------------------------------------------------------------------------
// Centralized defaults & bounded resource caps (single source of truth)
// ---------------------------------------------------------------------------

pub const DEFAULT_PRESET: Preset = Preset::Strata;
pub const DEFAULT_LMSTUDIO_URL: &str = "http://127.0.0.1:1234/v1/";
pub const DEFAULT_OLLAMA_URL: &str = "http://127.0.0.1:11434/v1/";
pub const DEFAULT_STRATA_URL: &str = "http://127.0.0.1:47831/v1/";

pub const DEFAULT_IDLE_TIMEOUT_SECS: u64 = 300;
pub const DEFAULT_BATCH_SIZE: usize = 20;
pub const DEFAULT_PREV_CONTEXT: usize = 6;
pub const DEFAULT_LOOKAHEAD: usize = 4;
pub const DEFAULT_GAP_MS: u64 = 2500;
pub const DEFAULT_TEMPERATURE: f32 = 0.3;

pub const DEFAULT_THINKING: ThinkingMode = ThinkingMode::Default;
pub const DEFAULT_OUTPUT_MODE: OutputMode = OutputMode::Replace;
pub const DEFAULT_BILINGUAL_ORDER: BilingualOrder = BilingualOrder::TranslatedFirst;
pub const DEFAULT_BILINGUAL_LINE_BREAKS: BilingualLineBreaks = BilingualLineBreaks::Flatten;
pub const DEFAULT_RETRY_GUIDANCE: RetryGuidance = RetryGuidance::Enabled;

pub const MAX_INPUT_FILE_BYTES: u64 = 50 * 1024 * 1024;
pub const MAX_CONTEXT_FILE_BYTES: u64 = 1024 * 1024;
pub const MAX_CONFIG_FILE_BYTES: u64 = 1024 * 1024;
pub const MAX_SSE_LINE_BYTES: usize = 1024 * 1024;
pub const MAX_SSE_RESPONSE_BYTES: usize = 4 * 1024 * 1024;

pub const VIDEO_CONTAINER_EXTENSIONS: &[&str] = &[
    "mkv", "mp4", "m4v", "mov", "webm", "avi", "ts", "m2ts", "mts", "flv", "wmv", "ogv", "mpg",
    "mpeg",
];

// ---------------------------------------------------------------------------
// Cue & prompt identifiers
// ---------------------------------------------------------------------------

/// Zero-based index into the underlying subtitle document's cue/event list.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct CueIndex(usize);

impl CueIndex {
    #[must_use]
    pub const fn new(index: usize) -> Self {
        Self(index)
    }

    #[must_use]
    pub const fn get(self) -> usize {
        self.0
    }
}

impl fmt::Display for CueIndex {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// Dense 1-based ordinal assigned to translatable cues in a document (`1..=N`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct PromptId(NonZeroUsize);

impl PromptId {
    #[must_use]
    pub const fn new(id: NonZeroUsize) -> Self {
        Self(id)
    }

    /// Creates a `PromptId` from a 1-based integer.
    ///
    /// # Errors
    /// Returns [`DomainError::InvalidPromptId`] if `id == 0`.
    pub fn from_one_based(id: usize) -> Result<Self, DomainError> {
        NonZeroUsize::new(id)
            .map(Self)
            .ok_or(DomainError::InvalidPromptId(id))
    }

    #[must_use]
    pub const fn get(self) -> usize {
        self.0.get()
    }

    #[must_use]
    pub const fn as_non_zero(self) -> NonZeroUsize {
        self.0
    }
}

impl fmt::Display for PromptId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

// ---------------------------------------------------------------------------
// Time units
// ---------------------------------------------------------------------------

/// Instant along a subtitle timeline in milliseconds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct TimestampMs(u64);

impl TimestampMs {
    #[must_use]
    pub const fn new(ms: u64) -> Self {
        Self(ms)
    }

    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }

    /// Computes the non-negative silence gap between `prev_end` and `self`.
    ///
    /// Overlapping or regressed timestamps saturate to `DurationMs(0)`.
    #[must_use]
    pub const fn gap_after(self, prev_end: Self) -> DurationMs {
        DurationMs(self.0.saturating_sub(prev_end.0))
    }
}

/// Elapsed duration in milliseconds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct DurationMs(u64);

impl DurationMs {
    #[must_use]
    pub const fn new(ms: u64) -> Self {
        Self(ms)
    }

    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }

    #[must_use]
    pub const fn as_duration(self) -> Duration {
        Duration::from_millis(self.0)
    }
}

// ---------------------------------------------------------------------------
// Validated tuning & runtime bounds
// ---------------------------------------------------------------------------

/// Maximum number of cues per LLM request (`>= 1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct BatchSize(NonZeroUsize);

impl BatchSize {
    /// Creates a validated batch size.
    ///
    /// # Errors
    /// Returns [`DomainError::InvalidBatchSize`] if `size == 0`.
    pub fn new(size: usize) -> Result<Self, DomainError> {
        NonZeroUsize::new(size)
            .map(Self)
            .ok_or(DomainError::InvalidBatchSize)
    }

    #[must_use]
    pub const fn from_non_zero(size: NonZeroUsize) -> Self {
        Self(size)
    }

    #[must_use]
    pub const fn get(self) -> usize {
        self.0.get()
    }
}

impl Default for BatchSize {
    fn default() -> Self {
        Self(const { NonZeroUsize::new(DEFAULT_BATCH_SIZE).unwrap() })
    }
}

/// Optional upper bound on generated tokens per completion (`>= 1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct MaxTokens(NonZeroU32);

impl MaxTokens {
    /// Creates a validated token limit.
    ///
    /// # Errors
    /// Returns [`DomainError::InvalidMaxTokens`] if `tokens == 0`.
    pub fn new(tokens: u32) -> Result<Self, DomainError> {
        NonZeroU32::new(tokens)
            .map(Self)
            .ok_or(DomainError::InvalidMaxTokens)
    }

    #[must_use]
    pub const fn from_non_zero(tokens: NonZeroU32) -> Self {
        Self(tokens)
    }

    #[must_use]
    pub const fn get(self) -> u32 {
        self.0.get()
    }
}

/// Per-chunk SSE idle timeout; guaranteed strictly positive.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct IdleTimeout(Duration);

impl IdleTimeout {
    #[must_use]
    pub const fn from_non_zero_secs(secs: NonZeroU64) -> Self {
        Self(Duration::from_secs(secs.get()))
    }

    /// Creates an [`IdleTimeout`] from whole seconds.
    ///
    /// # Errors
    /// Returns [`DomainError::InvalidIdleTimeout`] if `secs == 0`.
    pub fn from_secs(secs: u64) -> Result<Self, DomainError> {
        NonZeroU64::new(secs)
            .map(Self::from_non_zero_secs)
            .ok_or(DomainError::InvalidIdleTimeout)
    }

    /// Creates an [`IdleTimeout`] from non-zero milliseconds.
    ///
    /// # Errors
    /// Returns [`DomainError::InvalidIdleTimeout`] if `ms` overflows [`Duration`].
    pub fn from_non_zero_millis(ms: NonZeroU128) -> Result<Self, DomainError> {
        let millis = ms.get();
        let secs = u64::try_from(millis / 1_000).map_err(|_| DomainError::InvalidIdleTimeout)?;
        let subsec_nanos = u32::try_from((millis % 1_000) * 1_000_000)
            .map_err(|_| DomainError::InvalidIdleTimeout)?;
        Ok(Self(Duration::new(secs, subsec_nanos)))
    }

    /// Creates an [`IdleTimeout`] from milliseconds.
    ///
    /// # Errors
    /// Returns [`DomainError::InvalidIdleTimeout`] if `ms == 0` or overflows [`Duration`].
    pub fn from_millis(ms: u128) -> Result<Self, DomainError> {
        let nz = NonZeroU128::new(ms).ok_or(DomainError::InvalidIdleTimeout)?;
        Self::from_non_zero_millis(nz)
    }

    #[must_use]
    pub const fn as_duration(&self) -> Duration {
        self.0
    }
}

impl Default for IdleTimeout {
    fn default() -> Self {
        Self::from_non_zero_secs(const { NonZeroU64::new(DEFAULT_IDLE_TIMEOUT_SECS).unwrap() })
    }
}

/// Sampling temperature validated to be finite and within `[0.0, 2.0]`.
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd, Serialize)]
#[serde(transparent)]
pub struct Temperature(f32);

impl Temperature {
    /// Creates a validated [`Temperature`].
    ///
    /// # Errors
    /// Returns [`DomainError::InvalidTemperature`] if `value` is NaN, infinite,
    /// or outside `0.0..=2.0`.
    pub fn new(value: f32) -> Result<Self, DomainError> {
        if value.is_finite() && (0.0..=2.0).contains(&value) {
            let normalized = if value == 0.0 { 0.0 } else { value };
            Ok(Self(normalized))
        } else {
            Err(DomainError::InvalidTemperature(value))
        }
    }

    #[must_use]
    pub const fn get(self) -> f32 {
        self.0
    }
}

impl Default for Temperature {
    fn default() -> Self {
        Self(DEFAULT_TEMPERATURE)
    }
}

impl<'de> Deserialize<'de> for Temperature {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let raw = f32::deserialize(deserializer)?;
        Self::new(raw).map_err(serde::de::Error::custom)
    }
}

// ---------------------------------------------------------------------------
// Validated strings & secrets
// ---------------------------------------------------------------------------

/// Trimmed, non-empty string.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
#[serde(transparent)]
pub struct NonEmptyString(String);

impl NonEmptyString {
    /// Trims `raw` and wraps it if non-empty.
    ///
    /// # Errors
    /// Returns [`DomainError::EmptyString`] if `raw.trim().is_empty()`.
    pub fn new(raw: impl AsRef<str>) -> Result<Self, DomainError> {
        let trimmed = raw.as_ref().trim();
        if trimmed.is_empty() {
            Err(DomainError::EmptyString)
        } else {
            Ok(Self(trimmed.to_owned()))
        }
    }

    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }

    #[must_use]
    pub fn into_inner(self) -> String {
        self.0
    }
}

impl AsRef<str> for NonEmptyString {
    fn as_ref(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for NonEmptyString {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl FromStr for NonEmptyString {
    type Err = DomainError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::new(s)
    }
}

impl TryFrom<String> for NonEmptyString {
    type Error = DomainError;

    fn try_from(value: String) -> Result<Self, Self::Error> {
        Self::new(value)
    }
}

impl TryFrom<&str> for NonEmptyString {
    type Error = DomainError;

    fn try_from(value: &str) -> Result<Self, Self::Error> {
        Self::new(value)
    }
}

impl<'de> Deserialize<'de> for NonEmptyString {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let raw = String::deserialize(deserializer)?;
        Self::new(raw).map_err(serde::de::Error::custom)
    }
}

macro_rules! non_empty_wrapper {
    ($name:ident, $doc:literal) => {
        #[doc = $doc]
        #[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
        #[serde(transparent)]
        pub struct $name(NonEmptyString);

        impl $name {
            /// Constructs a validated wrapper after trimming whitespace.
            ///
            /// # Errors
            /// Returns [`DomainError::EmptyString`] if empty after trimming.
            pub fn new(raw: impl AsRef<str>) -> Result<Self, DomainError> {
                NonEmptyString::new(raw).map(Self)
            }

            #[must_use]
            pub fn as_str(&self) -> &str {
                self.0.as_str()
            }
        }

        impl AsRef<str> for $name {
            fn as_ref(&self) -> &str {
                self.as_str()
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                fmt::Display::fmt(&self.0, f)
            }
        }

        impl FromStr for $name {
            type Err = DomainError;

            fn from_str(s: &str) -> Result<Self, Self::Err> {
                Self::new(s)
            }
        }
    };
}

non_empty_wrapper!(TargetLang, "Target language for translation.");
non_empty_wrapper!(SourceLang, "Source language hint for translation.");
non_empty_wrapper!(ModelId, "Resolved model identifier on the LLM endpoint.");

impl TargetLang {
    /// Derives a filesystem-safe lowercase slug for default output/checkpoint paths.
    ///
    /// Preserves Unicode alphanumerics, collapses runs of non-alphanumeric characters
    /// to a single `-`, trims edge `-`, and falls back to `"translated"` if empty.
    #[must_use]
    pub fn target_slug(&self) -> String {
        let mut out = String::with_capacity(self.as_str().len());
        let mut prev_dash = false;

        for ch in self.as_str().chars() {
            if ch.is_alphanumeric() {
                for lower in ch.to_lowercase() {
                    out.push(lower);
                }
                prev_dash = false;
            } else if !out.is_empty() && !prev_dash {
                out.push('-');
                prev_dash = true;
            }
        }

        if out.ends_with('-') {
            out.pop();
        }

        if out.is_empty() {
            "translated".to_owned()
        } else {
            out
        }
    }
}

/// Bearer API key with redacted `Debug` and no `Display` or `Serialize`.
#[derive(Clone, PartialEq, Eq)]
pub struct ApiKey(String);

impl ApiKey {
    /// Constructs a validated non-empty [`ApiKey`].
    ///
    /// # Errors
    /// Returns [`DomainError::EmptyApiKey`] if `raw` is empty or whitespace-only.
    pub fn new(raw: impl AsRef<str>) -> Result<Self, DomainError> {
        let trimmed = raw.as_ref().trim();
        if trimmed.is_empty() {
            Err(DomainError::EmptyApiKey)
        } else {
            Ok(Self(trimmed.to_owned()))
        }
    }

    /// Returns the raw secret value for constructing HTTP authorization headers.
    #[must_use]
    pub fn expose(&self) -> &str {
        &self.0
    }
}

impl fmt::Debug for ApiKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("[REDACTED]")
    }
}

impl FromStr for ApiKey {
    type Err = DomainError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::new(s)
    }
}

impl<'de> Deserialize<'de> for ApiKey {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let raw = String::deserialize(deserializer)?;
        Self::new(raw).map_err(serde::de::Error::custom)
    }
}

// ---------------------------------------------------------------------------
// SHA-256 digest
// ---------------------------------------------------------------------------

/// Fixed-length 256-bit SHA-256 digest serialized as 64 lowercase hex characters.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Sha256Hex([u8; 32]);

impl Sha256Hex {
    /// Computes the SHA-256 digest of `bytes`.
    #[must_use]
    pub fn sha256_bytes(bytes: &[u8]) -> Self {
        let digest = Sha256::digest(bytes);
        Self(digest.into())
    }

    #[must_use]
    pub const fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }
}

impl fmt::Display for Sha256Hex {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&hex::encode(self.0))
    }
}

impl FromStr for Sha256Hex {
    type Err = DomainError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let mut bytes = [0_u8; 32];
        hex::decode_to_slice(s, &mut bytes)
            .map_err(|_| DomainError::InvalidSha256Hex(s.to_owned()))?;
        Ok(Self(bytes))
    }
}

impl Serialize for Sha256Hex {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        serializer.serialize_str(&self.to_string())
    }
}

impl<'de> Deserialize<'de> for Sha256Hex {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let raw = String::deserialize(deserializer)?;
        Self::from_str(&raw).map_err(serde::de::Error::custom)
    }
}

// ---------------------------------------------------------------------------
// Subtitle format & output modes
// ---------------------------------------------------------------------------

/// Supported subtitle container formats.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SubtitleFormat {
    Srt,
    Ssa,
    Ass,
}

impl SubtitleFormat {
    /// Infers the subtitle format from a file path's extension (case-insensitive).
    ///
    /// # Errors
    /// Returns [`DomainError::UnsupportedExtension`] if the extension is missing or
    /// is not `.srt`, `.ssa`, or `.ass`.
    pub fn from_path_extension(path: &Path) -> Result<Self, DomainError> {
        let ext_os = path.extension();
        let ext_str = ext_os.and_then(|e| e.to_str());
        match ext_str.map(str::to_ascii_lowercase).as_deref() {
            Some("srt") => Ok(Self::Srt),
            Some("ssa") => Ok(Self::Ssa),
            Some("ass") => Ok(Self::Ass),
            _ => Err(DomainError::UnsupportedExtension {
                ext: ext_os.map(|e| e.to_string_lossy().into_owned()),
            }),
        }
    }

    #[must_use]
    pub const fn extension(self) -> &'static str {
        match self {
            Self::Srt => "srt",
            Self::Ssa => "ssa",
            Self::Ass => "ass",
        }
    }
}

impl fmt::Display for SubtitleFormat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.extension())
    }
}

/// Classified input media kind inferred from a file path's extension.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum InputKind {
    Subtitle(SubtitleFormat),
    VideoContainer,
}

impl InputKind {
    /// Infers the input kind from `path`'s final extension (case-insensitive).
    ///
    /// # Errors
    /// Returns [`DomainError::UnsupportedInputExtension`] if the extension is missing or
    /// is neither a supported subtitle format (`.srt`, `.ssa`, `.ass`) nor a supported
    /// video container extension.
    pub fn from_path_extension(path: &Path) -> Result<Self, DomainError> {
        let ext_os = path.extension();
        let ext_str = ext_os.and_then(|e| e.to_str());
        match ext_str.map(str::to_ascii_lowercase).as_deref() {
            Some("srt") => Ok(Self::Subtitle(SubtitleFormat::Srt)),
            Some("ssa") => Ok(Self::Subtitle(SubtitleFormat::Ssa)),
            Some("ass") => Ok(Self::Subtitle(SubtitleFormat::Ass)),
            Some(ext) if VIDEO_CONTAINER_EXTENSIONS.contains(&ext) => Ok(Self::VideoContainer),
            _ => Err(DomainError::UnsupportedInputExtension {
                ext: ext_os.map(|e| e.to_string_lossy().into_owned()),
            }),
        }
    }
}

/// Order of translated and original lines within a bilingual cue.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum BilingualOrder {
    TranslatedFirst,
    OriginalFirst,
}

impl Default for BilingualOrder {
    fn default() -> Self {
        DEFAULT_BILINGUAL_ORDER
    }
}

/// Handling of internal line breaks (`\N` / `\n`) inside each half of a bilingual cue.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum BilingualLineBreaks {
    Flatten,
    Preserve,
}

impl Default for BilingualLineBreaks {
    fn default() -> Self {
        DEFAULT_BILINGUAL_LINE_BREAKS
    }
}

/// Configuration for rendering bilingual subtitle cues.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub struct BilingualConfig {
    pub order: BilingualOrder,
    pub line_breaks: BilingualLineBreaks,
}

/// Output artifact selection for `translate` and `export`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum OutputMode {
    Replace,
    Bilingual(BilingualConfig),
    Both(BilingualConfig),
}

impl Default for OutputMode {
    fn default() -> Self {
        DEFAULT_OUTPUT_MODE
    }
}

// ---------------------------------------------------------------------------
// LLM backend configuration & wire options
// ---------------------------------------------------------------------------

/// OpenAI-compatible server preset or validated custom base URL.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Preset {
    LmStudio,
    Ollama,
    Strata,
    Custom(Url),
}

impl Preset {
    /// Validates and constructs a [`Preset::Custom`] from a URL string.
    ///
    /// Requires an `http` or `https` scheme and a host, and ensures the path ends
    /// with `/` so relative `Url::join("chat/completions")` and `Url::join("models")`
    /// preserve any base path prefix (such as `/v1`).
    ///
    /// # Errors
    /// Returns [`DomainError::InvalidBaseUrl`] if parsing fails, the scheme is not
    /// `http`/`https`, or no host is present.
    pub fn custom(raw_url: &str) -> Result<Self, DomainError> {
        let parsed = Url::parse(raw_url.trim())
            .map_err(|_| DomainError::InvalidBaseUrl(raw_url.to_owned()))?;
        Self::from_url(parsed)
    }

    /// Validates an already-parsed [`Url`] and constructs [`Preset::Custom`].
    ///
    /// # Errors
    /// Returns [`DomainError::InvalidBaseUrl`] if the scheme is not `http`/`https`,
    /// no host is present, or a query/fragment is included.
    pub fn from_url(mut url: Url) -> Result<Self, DomainError> {
        if !matches!(url.scheme(), "http" | "https")
            || url.cannot_be_a_base()
            || url.host_str().is_none_or(str::is_empty)
            || url.query().is_some()
            || url.fragment().is_some()
        {
            return Err(DomainError::InvalidBaseUrl(url.to_string()));
        }

        if !url.path().ends_with('/') {
            let mut normalized_path = String::with_capacity(url.path().len() + 1);
            normalized_path.push_str(url.path());
            normalized_path.push('/');
            url.set_path(&normalized_path);
        }

        Ok(Self::Custom(url))
    }

    /// Returns the normalized base URL, guaranteed to end with `/`.
    #[must_use]
    #[allow(clippy::missing_panics_doc)]
    pub fn base_url(&self) -> Url {
        // Compile-time constant URLs are guaranteed valid.
        match self {
            Self::LmStudio => {
                Url::parse(DEFAULT_LMSTUDIO_URL).expect("valid default LM Studio URL")
            }
            Self::Ollama => Url::parse(DEFAULT_OLLAMA_URL).expect("valid default Ollama URL"),
            Self::Strata => Url::parse(DEFAULT_STRATA_URL).expect("valid default Strata URL"),
            Self::Custom(url) => url.clone(),
        }
    }
}

impl Default for Preset {
    fn default() -> Self {
        DEFAULT_PRESET
    }
}

/// Reasoning / thinking intensity passed to local LLM backends.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ThinkingMode {
    Default,
    Off,
    Low,
    Medium,
    High,
}

impl Default for ThinkingMode {
    fn default() -> Self {
        DEFAULT_THINKING
    }
}

/// Controls whether corrective `### GUIDANCE` hints are appended on retry, salvage, or bisection prompts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RetryGuidance {
    Enabled,
    Disabled,
}

impl Default for RetryGuidance {
    fn default() -> Self {
        DEFAULT_RETRY_GUIDANCE
    }
}

/// Validated JSON object merged into completion requests; forbids protocol-owned keys.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize)]
#[serde(transparent)]
pub struct ExtraBody(serde_json::Map<String, serde_json::Value>);

impl ExtraBody {
    const RESERVED_KEYS: [&str; 4] = ["messages", "stream", "model", "response_format"];

    /// Parses a JSON string and validates it as an [`ExtraBody`].
    ///
    /// # Errors
    /// Returns [`DomainError::ExtraBodyInvalidJson`] if the input is malformed JSON,
    /// [`DomainError::ExtraBodyNotObject`] if it is valid JSON but not an object,
    /// or [`DomainError::ExtraBodyReservedKey`] if it sets a reserved key.
    pub fn from_json_str(raw: &str) -> Result<Self, DomainError> {
        let value: serde_json::Value = serde_json::from_str(raw)
            .map_err(|err| DomainError::ExtraBodyInvalidJson(err.to_string()))?;
        Self::from_value(value)
    }

    /// Validates a [`serde_json::Value`] as an [`ExtraBody`].
    ///
    /// # Errors
    /// Returns [`DomainError::ExtraBodyNotObject`] if `value` is not an object, or
    /// [`DomainError::ExtraBodyReservedKey`] if it contains a reserved key.
    pub fn from_value(value: serde_json::Value) -> Result<Self, DomainError> {
        match value {
            serde_json::Value::Object(map) => Self::from_map(map),
            _ => Err(DomainError::ExtraBodyNotObject),
        }
    }

    /// Validates a JSON map, rejecting reserved protocol keys.
    ///
    /// # Errors
    /// Returns [`DomainError::ExtraBodyReservedKey`] if a reserved key is present.
    pub fn from_map(map: serde_json::Map<String, serde_json::Value>) -> Result<Self, DomainError> {
        for key in Self::RESERVED_KEYS {
            if map.contains_key(key) {
                return Err(DomainError::ExtraBodyReservedKey(key.to_owned()));
            }
        }
        Ok(Self(map))
    }

    #[must_use]
    pub const fn as_map(&self) -> &serde_json::Map<String, serde_json::Value> {
        &self.0
    }

    #[must_use]
    pub fn into_map(self) -> serde_json::Map<String, serde_json::Value> {
        self.0
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

impl TryFrom<serde_json::Value> for ExtraBody {
    type Error = DomainError;

    fn try_from(value: serde_json::Value) -> Result<Self, Self::Error> {
        Self::from_value(value)
    }
}

impl<'de> Deserialize<'de> for ExtraBody {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let value = serde_json::Value::deserialize(deserializer)?;
        Self::from_value(value).map_err(serde::de::Error::custom)
    }
}

// ---------------------------------------------------------------------------
// Style exclusion filter
// ---------------------------------------------------------------------------

/// Canonicalized set of SSA/ASS style names to skip (trimmed, lowercased, deduped, sorted).
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize)]
#[serde(transparent)]
pub struct SkipStyles(Vec<String>);

impl SkipStyles {
    /// Parses a comma-separated list of styles into canonical form.
    #[must_use]
    pub fn from_csv(csv: &str) -> Self {
        Self::from_names(csv.split(','))
    }

    /// Canonicalizes an iterator of style names (trim, lowercase, drop empty, sort, dedup).
    #[must_use]
    pub fn from_names<I, S>(iter: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        let mut items: Vec<String> = iter
            .into_iter()
            .filter_map(|raw| {
                let trimmed = raw.as_ref().trim();
                if trimmed.is_empty() {
                    None
                } else {
                    Some(trimmed.to_lowercase())
                }
            })
            .collect();
        items.sort_unstable();
        items.dedup();
        Self(items)
    }

    /// Returns `true` if `style` matches an excluded style (case- and whitespace-insensitive).
    #[must_use]
    pub fn contains(&self, style: &str) -> bool {
        let normalized = style.trim().to_lowercase();
        self.0.binary_search(&normalized).is_ok()
    }

    #[must_use]
    pub fn as_slice(&self) -> &[String] {
        &self.0
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

impl<'de> Deserialize<'de> for SkipStyles {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let items = Vec::<String>::deserialize(deserializer)?;
        Ok(Self::from_names(items))
    }
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn batch_size_boundaries() {
        assert_eq!(BatchSize::new(0), Err(DomainError::InvalidBatchSize));
        let one = BatchSize::new(1).expect("1 is valid");
        assert_eq!(one.get(), 1);
        assert_eq!(BatchSize::default().get(), DEFAULT_BATCH_SIZE);
    }

    #[test]
    fn max_tokens_boundaries() {
        assert_eq!(MaxTokens::new(0), Err(DomainError::InvalidMaxTokens));
        assert_eq!(MaxTokens::new(1).expect("1 is valid").get(), 1);
    }

    #[test]
    fn prompt_id_boundaries() {
        assert_eq!(
            PromptId::from_one_based(0),
            Err(DomainError::InvalidPromptId(0))
        );
        assert_eq!(PromptId::from_one_based(1).expect("1 is valid").get(), 1);
    }

    #[test]
    fn idle_timeout_validation_and_default() {
        assert_eq!(
            IdleTimeout::from_secs(0),
            Err(DomainError::InvalidIdleTimeout)
        );
        assert_eq!(
            IdleTimeout::from_millis(0),
            Err(DomainError::InvalidIdleTimeout)
        );
        assert_eq!(
            IdleTimeout::default().as_duration(),
            Duration::from_secs(300)
        );

        let nz_sec = IdleTimeout::from_non_zero_secs(NonZeroU64::new(42).expect("non-zero"));
        assert_eq!(nz_sec.as_duration(), Duration::from_secs(42));

        let nz_ms = IdleTimeout::from_non_zero_millis(NonZeroU128::new(50).expect("non-zero"))
            .expect("50ms fits");
        assert_eq!(nz_ms.as_duration(), Duration::from_millis(50));

        assert_eq!(
            IdleTimeout::from_non_zero_millis(NonZeroU128::MAX),
            Err(DomainError::InvalidIdleTimeout)
        );
    }

    #[test]
    fn temperature_validation_and_bounds() {
        assert!(matches!(
            Temperature::new(-0.01),
            Err(DomainError::InvalidTemperature(_))
        ));
        assert!(matches!(
            Temperature::new(2.01),
            Err(DomainError::InvalidTemperature(_))
        ));
        assert!(matches!(
            Temperature::new(f32::NAN),
            Err(DomainError::InvalidTemperature(_))
        ));
        assert!(matches!(
            Temperature::new(f32::INFINITY),
            Err(DomainError::InvalidTemperature(_))
        ));
        assert!(matches!(
            Temperature::new(f32::NEG_INFINITY),
            Err(DomainError::InvalidTemperature(_))
        ));

        assert_eq!(Temperature::new(0.0).expect("0.0 valid").get(), 0.0);
        let neg_zero = Temperature::new(-0.0).expect("-0.0 valid");
        assert_eq!(neg_zero.get(), 0.0);
        assert!(neg_zero.get().is_sign_positive());
        assert_eq!(Temperature::new(2.0).expect("2.0 valid").get(), 2.0);
        assert_eq!(Temperature::default().get(), DEFAULT_TEMPERATURE);

        let bad_json = serde_json::from_str::<Temperature>("2.5");
        assert!(bad_json.is_err());
    }

    #[test]
    fn non_empty_string_and_target_slug() {
        assert_eq!(NonEmptyString::new(""), Err(DomainError::EmptyString));
        assert_eq!(
            NonEmptyString::new("   \t\n "),
            Err(DomainError::EmptyString)
        );

        let nes = NonEmptyString::new("  en-US  ").expect("valid");
        assert_eq!(nes.as_str(), "en-US");

        assert_eq!(
            TargetLang::new("Spanish").expect("valid").target_slug(),
            "spanish"
        );
        assert_eq!(
            TargetLang::new("Simplified Chinese")
                .expect("valid")
                .target_slug(),
            "simplified-chinese"
        );
        assert_eq!(
            TargetLang::new("  pt__BR--!!  ")
                .expect("valid")
                .target_slug(),
            "pt-br"
        );
        assert_eq!(
            TargetLang::new("日本語").expect("valid").target_slug(),
            "日本語"
        );
        assert_eq!(
            TargetLang::new("Français (Canada)")
                .expect("valid")
                .target_slug(),
            "français-canada"
        );
        assert_eq!(
            TargetLang::new("---").expect("valid").target_slug(),
            "translated"
        );
        assert_eq!(
            TargetLang::new("🚀✨").expect("valid").target_slug(),
            "translated"
        );
    }

    #[test]
    fn preset_custom_validation_and_trailing_slash() {
        assert!(matches!(
            Preset::custom("ftp://127.0.0.1:1234/v1"),
            Err(DomainError::InvalidBaseUrl(_))
        ));
        assert!(matches!(
            Preset::custom("file:///tmp/v1"),
            Err(DomainError::InvalidBaseUrl(_))
        ));
        assert!(matches!(
            Preset::custom("http://"),
            Err(DomainError::InvalidBaseUrl(_))
        ));
        assert!(matches!(
            Preset::custom("http://:8080/v1"),
            Err(DomainError::InvalidBaseUrl(_))
        ));
        assert!(matches!(
            Preset::custom("mailto:user@example.com"),
            Err(DomainError::InvalidBaseUrl(_))
        ));
        assert!(matches!(
            Preset::custom("not-a-url"),
            Err(DomainError::InvalidBaseUrl(_))
        ));
        assert!(matches!(
            Preset::custom("https://api.example.com/v1?key=1"),
            Err(DomainError::InvalidBaseUrl(_))
        ));
        assert!(matches!(
            Preset::custom("https://api.example.com/v1#frag"),
            Err(DomainError::InvalidBaseUrl(_))
        ));

        let no_slash = Preset::custom("http://127.0.0.1:9000/v1").expect("valid http");
        let base = no_slash.base_url();
        assert!(base.as_str().ends_with('/'));
        assert_eq!(
            base.join("chat/completions").expect("join").as_str(),
            "http://127.0.0.1:9000/v1/chat/completions"
        );
        assert_eq!(
            base.join("models").expect("join").as_str(),
            "http://127.0.0.1:9000/v1/models"
        );

        let with_slash = Preset::custom("https://api.example.com/v1/").expect("valid https");
        assert_eq!(
            with_slash
                .base_url()
                .join("chat/completions")
                .expect("join")
                .as_str(),
            "https://api.example.com/v1/chat/completions"
        );

        assert_eq!(Preset::default(), Preset::Strata);
        assert_eq!(Preset::LmStudio.base_url().as_str(), DEFAULT_LMSTUDIO_URL);
        assert_eq!(Preset::Ollama.base_url().as_str(), DEFAULT_OLLAMA_URL);
        assert_eq!(Preset::Strata.base_url().as_str(), DEFAULT_STRATA_URL);
        assert_eq!(
            Preset::Strata.base_url().as_str(),
            "http://127.0.0.1:47831/v1/"
        );
    }

    #[test]
    fn extra_body_validation() {
        assert_eq!(
            ExtraBody::from_json_str("[]"),
            Err(DomainError::ExtraBodyNotObject)
        );
        assert_eq!(
            ExtraBody::from_json_str("\"hello\""),
            Err(DomainError::ExtraBodyNotObject)
        );
        assert_eq!(
            ExtraBody::from_json_str("42"),
            Err(DomainError::ExtraBodyNotObject)
        );
        assert_eq!(
            ExtraBody::from_json_str("null"),
            Err(DomainError::ExtraBodyNotObject)
        );
        assert!(matches!(
            ExtraBody::from_json_str("{bad json"),
            Err(DomainError::ExtraBodyInvalidJson(_))
        ));

        for reserved in ["messages", "stream", "model", "response_format"] {
            let payload = format!(r#"{{"{reserved}": 1}}"#);
            assert_eq!(
                ExtraBody::from_json_str(&payload),
                Err(DomainError::ExtraBodyReservedKey(reserved.to_owned()))
            );
        }

        let valid = ExtraBody::from_json_str(r#"{"top_p": 0.9, "seed": 42}"#).expect("valid");
        assert_eq!(valid.as_map().get("seed"), Some(&serde_json::json!(42)));
    }

    #[test]
    fn api_key_redaction_and_validation() {
        assert_eq!(ApiKey::new(""), Err(DomainError::EmptyApiKey));
        assert_eq!(ApiKey::new("   \n "), Err(DomainError::EmptyApiKey));

        let key = ApiKey::new("  sk-super-secret-123  ").expect("valid key");
        assert_eq!(key.expose(), "sk-super-secret-123");
        assert_eq!(format!("{key:?}"), "[REDACTED]");
        assert!(!format!("{key:?}").contains("sk-super-secret-123"));
    }

    #[test]
    fn timestamp_gap_after_saturates_on_regression() {
        let prev_end = TimestampMs::new(2_000);
        let next_start = TimestampMs::new(5_000);
        assert_eq!(next_start.gap_after(prev_end), DurationMs::new(3_000));

        let equal_start = TimestampMs::new(2_000);
        assert_eq!(equal_start.gap_after(prev_end), DurationMs::new(0));

        let regressed_start = TimestampMs::new(1_250);
        assert_eq!(regressed_start.gap_after(prev_end), DurationMs::new(0));
    }

    #[test]
    fn skip_styles_canonicalization() {
        let a = SkipStyles::from_csv(" Signs , OP , signs,  , ED ");
        let b = SkipStyles::from_names(["ed", "OP", "signs"]);
        assert_eq!(a, b);
        assert_eq!(a.as_slice(), &["ed", "op", "signs"]);
        assert!(a.contains("SIGNS"));
        assert!(a.contains("  op  "));
        assert!(!a.contains("Default"));
    }

    #[test]
    fn subtitle_format_from_path_extension() {
        assert_eq!(
            SubtitleFormat::from_path_extension(Path::new("ep01.srt")),
            Ok(SubtitleFormat::Srt)
        );
        assert_eq!(
            SubtitleFormat::from_path_extension(Path::new("ep01.SRT")),
            Ok(SubtitleFormat::Srt)
        );
        assert_eq!(
            SubtitleFormat::from_path_extension(Path::new("ep01.Ssa")),
            Ok(SubtitleFormat::Ssa)
        );
        assert_eq!(
            SubtitleFormat::from_path_extension(Path::new("ep01.ASS")),
            Ok(SubtitleFormat::Ass)
        );
        assert!(matches!(
            SubtitleFormat::from_path_extension(Path::new("ep01.vtt")),
            Err(DomainError::UnsupportedExtension { ext: Some(ref e) }) if e == "vtt"
        ));
        assert!(matches!(
            SubtitleFormat::from_path_extension(Path::new("ep01")),
            Err(DomainError::UnsupportedExtension { ext: None })
        ));
    }

    #[test]
    fn input_kind_from_path_extension() {
        assert_eq!(
            InputKind::from_path_extension(Path::new("ep01.srt")),
            Ok(InputKind::Subtitle(SubtitleFormat::Srt))
        );
        assert_eq!(
            InputKind::from_path_extension(Path::new("show.S01E01.1080p.SSA")),
            Ok(InputKind::Subtitle(SubtitleFormat::Ssa))
        );
        assert_eq!(
            InputKind::from_path_extension(Path::new("movie.Ass")),
            Ok(InputKind::Subtitle(SubtitleFormat::Ass))
        );

        for ext in VIDEO_CONTAINER_EXTENSIONS {
            let lower = format!("My.Movie.2025.{ext}");
            assert_eq!(
                InputKind::from_path_extension(Path::new(&lower)),
                Ok(InputKind::VideoContainer),
                "expected VideoContainer for {lower}"
            );
            let upper = format!("My.Movie.2025.{}", ext.to_ascii_uppercase());
            assert_eq!(
                InputKind::from_path_extension(Path::new(&upper)),
                Ok(InputKind::VideoContainer),
                "expected VideoContainer for {upper}"
            );
        }

        assert!(matches!(
            InputKind::from_path_extension(Path::new("ep01.vtt")),
            Err(DomainError::UnsupportedInputExtension { ext: Some(ref e) }) if e == "vtt"
        ));
        assert!(matches!(
            InputKind::from_path_extension(Path::new("movie.")),
            Err(DomainError::UnsupportedInputExtension { ext: Some(ref e) }) if e.is_empty()
        ));
        assert!(matches!(
            InputKind::from_path_extension(Path::new("movie")),
            Err(DomainError::UnsupportedInputExtension { ext: None })
        ));
        assert!(matches!(
            InputKind::from_path_extension(Path::new(".mkv")),
            Err(DomainError::UnsupportedInputExtension { ext: None })
        ));
    }

    #[test]
    fn sha256_hex_round_trip() {
        let digest = Sha256Hex::sha256_bytes(b"locosub");
        let hex_str = digest.to_string();
        assert_eq!(hex_str.len(), 64);
        assert_eq!(Sha256Hex::from_str(&hex_str), Ok(digest));

        let upper = hex_str.to_ascii_uppercase();
        assert_eq!(Sha256Hex::from_str(&upper), Ok(digest));

        let serialized = serde_json::to_string(&digest).expect("serialize");
        let deserialized: Sha256Hex = serde_json::from_str(&serialized).expect("deserialize");
        assert_eq!(deserialized, digest);

        assert!(matches!(
            Sha256Hex::from_str("abcd"),
            Err(DomainError::InvalidSha256Hex(_))
        ));
    }

    #[test]
    fn retry_guidance_defaults_to_enabled() {
        assert_eq!(DEFAULT_RETRY_GUIDANCE, RetryGuidance::Enabled);
        assert_eq!(RetryGuidance::default(), RetryGuidance::Enabled);
    }
}
