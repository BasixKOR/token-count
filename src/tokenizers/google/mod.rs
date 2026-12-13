//! Tokenizer implementation for Google Gemini models

pub mod gemma4;
mod models;
mod tokenizer;

pub use models::{google_models, GEMMA3_ENCODING, GEMMA4_ENCODING};

use crate::error::TokenError;
use crate::tokenizers::registry::ModelConfig;
use crate::tokenizers::{ModelInfo, TokenDetail, Tokenizer};
use gemma4::Gemma4Tokenizer;
use tokenizer::GeminiTokenizer;

/// Maximum number of tokens shown in debug output
const MAX_DETAIL_TOKENS: usize = 10;

/// The tokenizer behind a Gemini model
enum Backend {
    /// Gemma 3 SentencePiece model from the gemini-tokenizer crate
    Gemma3(GeminiTokenizer),
    /// Gemma 4 BPE model ported from Google's tokenizer definition
    Gemma4(&'static Gemma4Tokenizer),
}

/// Tokenizer for Google Gemini models
pub struct GoogleTokenizer {
    /// Tokenizer selected by the model's encoding
    backend: Backend,

    /// Model configuration (name, context window, etc.)
    config: ModelConfig,
}

impl GoogleTokenizer {
    /// Create a new Google tokenizer
    ///
    /// # Arguments
    /// * `config` - Model configuration
    ///
    /// # Returns
    /// * `Ok(Self)` - Successfully created tokenizer
    /// * `Err(TokenError::Tokenization)` - Failed to initialize
    pub fn new(config: ModelConfig) -> Result<Self, TokenError> {
        let backend = match config.encoding.as_str() {
            GEMMA3_ENCODING => Backend::Gemma3(GeminiTokenizer::new()?),
            GEMMA4_ENCODING => Backend::Gemma4(Gemma4Tokenizer::global()?),
            other => {
                return Err(TokenError::Tokenization(format!(
                    "Unsupported Gemini encoding: {}",
                    other
                )))
            }
        };
        Ok(Self { backend, config })
    }
}

impl Tokenizer for GoogleTokenizer {
    fn count_tokens(&self, text: &str) -> anyhow::Result<usize> {
        match &self.backend {
            Backend::Gemma3(gemini) => gemini.count_tokens(text),
            Backend::Gemma4(gemma4) => Ok(gemma4.count_tokens(text)?),
        }
    }

    fn get_model_info(&self) -> ModelInfo {
        ModelInfo {
            name: self.config.name.clone(),
            encoding: self.config.encoding.clone(),
            context_window: self.config.context_window,
            description: self.config.description.clone(),
        }
    }

    fn encode_with_details(&self, text: &str) -> anyhow::Result<Option<Vec<TokenDetail>>> {
        let details: Vec<TokenDetail> = match &self.backend {
            Backend::Gemma3(gemini) => gemini
                .compute_token_details(text)?
                .into_iter()
                .map(|(id, text)| TokenDetail { id, text })
                .collect(),
            Backend::Gemma4(gemma4) => gemma4
                .encode(text)?
                .into_iter()
                .take(MAX_DETAIL_TOKENS)
                .map(|id| TokenDetail {
                    id,
                    text: String::from_utf8_lossy(&gemma4.token_bytes(id).unwrap_or_default())
                        .into_owned(),
                })
                .collect(),
        };

        Ok(Some(details))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tokenizers::Tokenizer;

    #[test]
    fn test_google_tokenizer_creation() {
        let config = google_models().into_iter().next().unwrap();
        let tokenizer = GoogleTokenizer::new(config);
        assert!(tokenizer.is_ok());
    }

    #[test]
    fn test_tokenizer_trait_implementation() {
        let config = google_models().into_iter().find(|m| m.encoding == GEMMA3_ENCODING).unwrap();
        let tokenizer = GoogleTokenizer::new(config).unwrap();

        // Test count_tokens
        let count = tokenizer.count_tokens("Hello").unwrap();
        assert!(count > 0);

        // Test get_model_info
        let info = tokenizer.get_model_info();
        assert_eq!(info.encoding, GEMMA3_ENCODING);
    }

    #[test]
    fn test_gemma4_backend() {
        let config = google_models().into_iter().find(|m| m.encoding == GEMMA4_ENCODING).unwrap();
        let tokenizer = GoogleTokenizer::new(config).unwrap();

        assert_eq!(tokenizer.count_tokens("my_var = x").unwrap(), 5);

        let details = tokenizer.encode_with_details("Hello world").unwrap().unwrap();
        let text: String = details.iter().map(|d| d.text.as_str()).collect();
        assert_eq!(text, "Hello world");
    }

    #[test]
    fn test_unknown_encoding_is_rejected() {
        let mut config = google_models().into_iter().next().unwrap();
        config.encoding = "gemini-unknown".to_string();
        assert!(GoogleTokenizer::new(config).is_err());
    }
}
