//! Claude model definitions and metadata
//!
//! This module defines all supported Claude models with their context windows,
//! descriptions, and aliases.

use crate::tokenizers::registry::ModelConfig;

/// Get all Claude model configurations
///
/// Returns a vector of ModelConfig for all supported Claude models.
/// Models are ordered by generation (newest first) and tier (Fable > Opus > Sonnet > Haiku).
pub fn claude_models() -> Vec<ModelConfig> {
    vec![
        // Claude 5.x Generation (Latest)
        ModelConfig {
            name: "claude-fable-5-2".to_string(),
            encoding: "anthropic-claude".to_string(),
            context_window: 1_000_000,
            description: "Claude Fable 5.2 - Most capable, 1M context (Nov 2026)".to_string(),
            aliases: vec![
                "fable-5-2".to_string(),
                "fable-5.2".to_string(),
                "fable".to_string(),
                "claude-fable-5.2".to_string(),
                "anthropic/claude-fable-5-2".to_string(),
            ],
        },
        ModelConfig {
            name: "claude-opus-5-5".to_string(),
            encoding: "anthropic-claude".to_string(),
            context_window: 1_000_000,
            description:
                "Claude Opus 5.5 - Agentic coding and knowledge work, 1M context (Sep 2026)"
                    .to_string(),
            aliases: vec![
                "opus-5-5".to_string(),
                "opus-5.5".to_string(),
                "opus".to_string(),
                "claude-opus-5.5".to_string(),
                "anthropic/claude-opus-5-5".to_string(),
            ],
        },
        ModelConfig {
            name: "claude-sonnet-5-5".to_string(),
            encoding: "anthropic-claude".to_string(),
            context_window: 1_000_000,
            description: "Claude Sonnet 5.5 - Balanced, 1M context (Sep 2026, recommended)"
                .to_string(),
            aliases: vec![
                "sonnet-5-5".to_string(),
                "sonnet-5.5".to_string(),
                "sonnet".to_string(),
                "claude".to_string(),
                "claude-sonnet-5.5".to_string(),
                "anthropic/claude-sonnet-5-5".to_string(),
            ],
        },
        ModelConfig {
            name: "claude-haiku-5-5".to_string(),
            encoding: "anthropic-claude".to_string(),
            context_window: 1_000_000,
            description: "Claude Haiku 5.5 - Fastest, 1M context (Oct 2026)".to_string(),
            aliases: vec![
                "haiku-5-5".to_string(),
                "haiku-5.5".to_string(),
                "haiku".to_string(),
                "claude-haiku-5.5".to_string(),
                "anthropic/claude-haiku-5-5".to_string(),
            ],
        },
        // Claude 4.x Generation (Previous)
        ModelConfig {
            name: "claude-opus-4-6".to_string(),
            encoding: "anthropic-claude".to_string(),
            context_window: 1_000_000,
            description: "Claude Opus 4.6 - Previous generation, 1M context (Feb 2026)".to_string(),
            aliases: vec![
                "opus-4-6".to_string(),
                "opus-4.6".to_string(),
                "claude-opus-4.6".to_string(),
                "anthropic/claude-opus-4-6".to_string(),
            ],
        },
        ModelConfig {
            name: "claude-sonnet-4-6".to_string(),
            encoding: "anthropic-claude".to_string(),
            context_window: 1_000_000,
            description: "Claude Sonnet 4.6 - Previous generation, 1M context (Feb 2026)"
                .to_string(),
            aliases: vec![
                "sonnet-4-6".to_string(),
                "sonnet-4.6".to_string(),
                "claude-sonnet-4.6".to_string(),
                "anthropic/claude-sonnet-4-6".to_string(),
            ],
        },
        ModelConfig {
            name: "claude-haiku-4-5".to_string(),
            encoding: "anthropic-claude".to_string(),
            context_window: 200_000,
            description: "Claude Haiku 4.5 - Previous generation, 200K context".to_string(),
            aliases: vec![
                "haiku-4-5".to_string(),
                "haiku-4.5".to_string(),
                "claude-haiku-4.5".to_string(),
                "anthropic/claude-haiku-4-5".to_string(),
            ],
        },
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_claude_models_count() {
        let models = claude_models();
        assert_eq!(models.len(), 7, "Should have 7 Claude models");
    }

    #[test]
    fn test_claude_default_alias() {
        let models = claude_models();
        let sonnet = models.iter().find(|m| m.name == "claude-sonnet-5-5");
        assert!(sonnet.is_some());
        assert!(
            sonnet.unwrap().aliases.contains(&"claude".to_string()),
            "claude alias should point to sonnet-5-5"
        );
    }

    #[test]
    fn test_generic_aliases_are_unique() {
        let models = claude_models();
        for alias in ["claude", "fable", "opus", "sonnet", "haiku"] {
            let owners = models.iter().filter(|m| m.aliases.contains(&alias.to_string())).count();
            assert_eq!(owners, 1, "alias {} should belong to exactly one model", alias);
        }
    }

    #[test]
    fn test_all_models_have_anthropic_encoding() {
        let models = claude_models();
        for model in models {
            assert_eq!(
                model.encoding, "anthropic-claude",
                "All Claude models should use anthropic-claude encoding"
            );
        }
    }

    #[test]
    fn test_context_windows() {
        let models = claude_models();
        let window = |name: &str| models.iter().find(|m| m.name == name).unwrap().context_window;

        assert_eq!(window("claude-fable-5-2"), 1_000_000);
        assert_eq!(window("claude-opus-5-5"), 1_000_000);
        assert_eq!(window("claude-sonnet-5-5"), 1_000_000);
        assert_eq!(window("claude-haiku-5-5"), 1_000_000);
        assert_eq!(window("claude-opus-4-6"), 1_000_000);
        assert_eq!(window("claude-sonnet-4-6"), 1_000_000);
        assert_eq!(window("claude-haiku-4-5"), 200_000);
    }

    #[test]
    fn test_all_models_have_aliases() {
        let models = claude_models();
        for model in models {
            assert!(!model.aliases.is_empty(), "Model {} should have aliases", model.name);
        }
    }
}
