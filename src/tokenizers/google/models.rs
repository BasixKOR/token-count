//! Google Gemini model definitions and metadata
//!
//! Models and their tokenizers follow the mapping in Google's GenAI SDK
//! (`google/genai/_local_tokenizer_loader.py` in python-genai): older models use the Gemma 3
//! SentencePiece model and Gemini 3.1 / 3.5 models use the Gemma 4 tokenizer. Models the SDK
//! does not map (such as Gemini 3.6+, 3.8 and 4) are not listed.

use crate::tokenizers::registry::ModelConfig;

/// Encoding name for models tokenized with the Gemma 3 SentencePiece model
pub const GEMMA3_ENCODING: &str = "gemini-gemma3";

/// Encoding name for models tokenized with the Gemma 4 tokenizer
pub const GEMMA4_ENCODING: &str = "gemini-gemma4";

/// Get all Google Gemini model configurations
///
/// Returns a vector of ModelConfig for all supported Gemini models.
/// Models are ordered by generation (newest first), with available models before shut-down
/// models that are kept for counting historical prompts.
pub fn google_models() -> Vec<ModelConfig> {
    vec![
        // Gemini 3.5 / 3.1 Series (Gemma 4 tokenizer)
        ModelConfig {
            name: "gemini-3.5-flash".to_string(),
            encoding: GEMMA4_ENCODING.to_string(),
            context_window: 1_000_000,
            description: "Flash model, 1M context (deprecated, API routes to gemini-3.6-flash)"
                .to_string(),
            aliases: vec!["gemini-3.5".to_string()],
        },
        ModelConfig {
            name: "gemini-3.1-pro-preview".to_string(),
            encoding: GEMMA4_ENCODING.to_string(),
            context_window: 1_000_000,
            description: "Pro model, 1M context (Preview)".to_string(),
            aliases: vec![
                "gemini-pro".to_string(),
                "gemini-3.1-pro".to_string(),
                "google/gemini-pro".to_string(),
            ],
        },
        ModelConfig {
            name: "gemini-3.1-flash-lite".to_string(),
            encoding: GEMMA4_ENCODING.to_string(),
            context_window: 1_000_000,
            description: "Flash Lite model, 1M context (GA, fastest)".to_string(),
            aliases: vec![
                "gemini-lite".to_string(),
                "gemini-3.1-lite".to_string(),
                "google/gemini-lite".to_string(),
            ],
        },
        // Gemini 3 Series (Gemma 3 tokenizer)
        ModelConfig {
            name: "gemini-3-flash-preview".to_string(),
            encoding: GEMMA3_ENCODING.to_string(),
            context_window: 1_000_000,
            description: "Flash model, 1M context (Preview, default)".to_string(),
            aliases: vec![
                "gemini".to_string(),
                "gemini-flash".to_string(),
                "gemini-3-flash".to_string(),
                "google/gemini".to_string(),
                "google/gemini-flash".to_string(),
            ],
        },
        ModelConfig {
            name: "gemini-3-pro-preview".to_string(),
            encoding: GEMMA3_ENCODING.to_string(),
            context_window: 1_000_000,
            description: "Pro model, 1M context (Preview, shut down March 2026)".to_string(),
            aliases: vec!["gemini-3-pro".to_string(), "gemini-3".to_string()],
        },
        // Gemini 2.5 Series
        ModelConfig {
            name: "gemini-2.5-flash-lite".to_string(),
            encoding: GEMMA3_ENCODING.to_string(),
            context_window: 1_000_000,
            description: "Flash Lite model, 1M context (GA)".to_string(),
            aliases: vec!["gemini-2-lite".to_string(), "gemini-2.5-lite".to_string()],
        },
        ModelConfig {
            name: "gemini-2.5-pro".to_string(),
            encoding: GEMMA3_ENCODING.to_string(),
            context_window: 1_000_000,
            description: "Pro model, 1M context (GA, shut down December 2026)".to_string(),
            aliases: vec!["gemini-2-pro".to_string(), "gemini-2.5".to_string()],
        },
        ModelConfig {
            name: "gemini-2.5-flash".to_string(),
            encoding: GEMMA3_ENCODING.to_string(),
            context_window: 1_000_000,
            description: "Flash model, 1M context (GA, shut down December 2026)".to_string(),
            aliases: vec!["gemini-2-flash".to_string()],
        },
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_google_models_count() {
        let models = google_models();
        assert_eq!(models.len(), 8, "Should have 8 Gemini models");
    }

    #[test]
    fn test_default_alias() {
        let models = google_models();
        let flash = models.iter().find(|m| m.name == "gemini-3-flash-preview");
        assert!(flash.is_some());
        assert!(
            flash.unwrap().aliases.contains(&"gemini".to_string()),
            "gemini alias should point to gemini-3-flash-preview"
        );
    }

    #[test]
    fn test_all_have_1m_context() {
        let models = google_models();
        for model in models {
            assert_eq!(model.context_window, 1_000_000, "All models should have 1M context");
        }
    }

    #[test]
    fn test_encodings_follow_sdk_mapping() {
        let models = google_models();
        let encoding =
            |name: &str| models.iter().find(|m| m.name == name).unwrap().encoding.clone();

        for name in ["gemini-3.5-flash", "gemini-3.1-pro-preview", "gemini-3.1-flash-lite"] {
            assert_eq!(encoding(name), GEMMA4_ENCODING, "{} should use Gemma 4", name);
        }
        for name in [
            "gemini-3-flash-preview",
            "gemini-3-pro-preview",
            "gemini-2.5-flash-lite",
            "gemini-2.5-pro",
            "gemini-2.5-flash",
        ] {
            assert_eq!(encoding(name), GEMMA3_ENCODING, "{} should use Gemma 3", name);
        }
    }
}
