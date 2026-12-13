# Gemma 4 tokenizer data

`tokenizer.bin.zlib` holds the vocabulary, merges and special tokens of Google's
Gemma 4 tokenizer in a compact binary format read by
`src/tokenizers/google/gemma4.rs`.

## Source

- Repository: [`google/gemma-4-E4B-it`](https://huggingface.co/google/gemma-4-E4B-it)
- File: `tokenizer.json` at revision `4ecc2ba63bcac23ba4a767fc87025b1450f84c9c`
- SHA-256: `91d9cf86906f78e197021fda88214d448e5c120665d0243a8e776e046986c6bc`
- License: Apache License 2.0 (see the model card); a copy is in `LICENSE` next to this file. The data is converted from the original file without changing any token, merge or id.

Google's GenAI SDK (`google/genai/_local_tokenizer_loader.py` in
[python-genai](https://github.com/googleapis/python-genai)) loads this tokenizer to count
tokens for `gemini-3.5-flash`, `gemini-3.1-flash-lite` and `gemini-3.1-pro-preview`.

## Regenerating

```bash
uv run scripts/build_gemma4_tokenizer.py data      # this file
uv run scripts/build_gemma4_tokenizer.py fixtures  # tests/fixtures/gemma4_reference.json
```

The script checks the download against the SHA-256 above and stops if the tokenizer
pipeline (normalizer, pre-tokenizer, post-processor, BPE options, special tokens) differs
from what the Rust port implements. Fixtures come from the Hugging Face `tokenizers`
engine and are cross-checked against `transformers.AutoTokenizer`, the path the SDK uses.

## Format

zlib-compressed, little-endian:

| Field | Type |
|-------|------|
| magic `GEMMA4TK` | 8 bytes |
| format version (`1`) | u32 |
| vocabulary size | u32 |
| each token, in id order | u8 byte length + UTF-8 bytes |
| merge count | u32 |
| each merge, in rank order | u32: merged token id (low 18 bits) and the left part's length in characters (high 14 bits) |
| added token count | u32 |
| each added token | u32 id |
