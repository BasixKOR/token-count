#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = ["tokenizers==0.23.3", "transformers==5.27.1"]
# ///
"""Build the embedded Gemma 4 tokenizer data and its parity fixtures.

Google's GenAI SDK (python-genai, `google/genai/_local_tokenizer_loader.py`)
counts tokens for Gemma 4 based Gemini models with the Hugging Face tokenizer
of `google/gemma-4-E4B-it`. This script converts that official
`tokenizer.json` into the compact binary that `src/tokenizers/google/gemma4.rs`
embeds, and records reference token ids produced by the official Hugging Face
`tokenizers` engine so the Rust port can be checked against it.

Usage:
    uv run scripts/build_gemma4_tokenizer.py data      # resources/gemma4/
    uv run scripts/build_gemma4_tokenizer.py fixtures  # tests/fixtures/
"""

import hashlib
import json
import random
import struct
import sys
import urllib.request
import zlib
from pathlib import Path

REPO = "google/gemma-4-E4B-it"
REVISION = "4ecc2ba63bcac23ba4a767fc87025b1450f84c9c"
TOKENIZER_SHA256 = "91d9cf86906f78e197021fda88214d448e5c120665d0243a8e776e046986c6bc"
URL = f"https://huggingface.co/{REPO}/resolve/{REVISION}/tokenizer.json"

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "target" / "gemma4" / f"tokenizer-{REVISION}.json"
DATA_OUT = ROOT / "resources" / "gemma4" / "tokenizer.bin.zlib"
FIXTURE_OUT = ROOT / "tests" / "fixtures" / "gemma4_reference.json"

MAGIC = b"GEMMA4TK"
FORMAT_VERSION = 1
ID_BITS = 18
SPLIT_BITS = 32 - ID_BITS


def fetch_tokenizer_json() -> Path:
    if not CACHE.exists():
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {URL}", file=sys.stderr)
        with urllib.request.urlopen(URL) as resp:
            CACHE.write_bytes(resp.read())
    digest = hashlib.sha256(CACHE.read_bytes()).hexdigest()
    if digest != TOKENIZER_SHA256:
        CACHE.unlink()
        sys.exit(f"tokenizer.json sha256 mismatch: {digest}")
    return CACHE


def check_pipeline(spec: dict) -> None:
    """Fail loudly if the tokenizer uses a pipeline the Rust port does not implement."""
    assert spec["normalizer"] == {
        "type": "Replace",
        "pattern": {"String": " "},
        "content": "\u2581",
    }, spec["normalizer"]
    assert spec["pre_tokenizer"] == {
        "type": "Split",
        "pattern": {"String": " "},
        "behavior": "MergedWithPrevious",
        "invert": False,
    }, spec["pre_tokenizer"]
    assert spec["post_processor"]["type"] == "TemplateProcessing"
    assert spec["post_processor"]["single"] == [{"Sequence": {"id": "A", "type_id": 0}}]
    model = spec["model"]
    assert model["type"] == "BPE"
    assert model["dropout"] is None
    assert model["continuing_subword_prefix"] is None
    assert model["end_of_word_suffix"] is None
    assert model["byte_fallback"] is True
    assert model["fuse_unk"] is True
    assert model["ignore_merges"] is False
    assert model["unk_token"] in model["vocab"]
    for tok in spec["added_tokens"]:
        assert tok["special"] and not tok["normalized"], tok
        assert not (tok["lstrip"] or tok["rstrip"] or tok["single_word"]), tok


def build_data() -> None:
    spec = json.loads(fetch_tokenizer_json().read_text(encoding="utf-8"))
    check_pipeline(spec)
    model = spec["model"]
    vocab: dict[str, int] = model["vocab"]

    id_to_token = [None] * len(vocab)
    for token, idx in vocab.items():
        id_to_token[idx] = token
    assert None not in id_to_token, "vocab ids must be contiguous"
    assert len(id_to_token) <= 1 << ID_BITS
    for b in range(256):
        assert f"<0x{b:02X}>" in vocab, "byte fallback tokens must all exist"

    out = bytearray(MAGIC)
    out += struct.pack("<II", FORMAT_VERSION, len(id_to_token))
    for token in id_to_token:
        raw = token.encode("utf-8")
        assert len(raw) < 256
        out += struct.pack("<B", len(raw)) + raw

    merges = model["merges"]
    out += struct.pack("<I", len(merges))
    for left, right in merges:
        merged = vocab[left + right]
        split = len(left)
        assert 0 < split < 1 << SPLIT_BITS
        out += struct.pack("<I", merged | (split << ID_BITS))

    added = spec["added_tokens"]
    out += struct.pack("<I", len(added))
    for tok in added:
        assert id_to_token[tok["id"]] == tok["content"]
        out += struct.pack("<I", tok["id"])

    DATA_OUT.parent.mkdir(parents=True, exist_ok=True)
    DATA_OUT.write_bytes(zlib.compress(bytes(out), 9))
    print(f"Wrote {DATA_OUT} ({DATA_OUT.stat().st_size} bytes)", file=sys.stderr)


def fixture_inputs() -> list[str]:
    cases = [
        "",
        " ",
        "a",
        "Hello world",
        "Hello, Gemini!",
        "The quick brown fox jumps over the lazy dog.",
        "my_var = get_user_id()",
        "snake_case_identifier and __dunder__ names",
        "emoji \U0001d518 here",
        "Emoji test: 🎉🎊🎈 👩‍👩‍👧‍👦 🏳️‍🌈",
        "Hello 世界 🌍",
        "한국어 텍스트입니다. 日本語も。 中文测试。",
        "Arabic: مرحبا بالعالم",
        "Combining: e\u0301 a\u0308 n\u0303 Z\u0335\u0321",
        "  leading and trailing spaces  ",
        "multiple     spaces\tand\ttabs\n\nand\r\nCRLF",
        "\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n",
        " " * 40,
        "1234567890 3.14159 1,000,000 0x1F",
        "<bos>hi<eos> <|turn>user\nHello<turn|>",
        "<|tool_call>call:f{}<tool_call|> <|\"|> <|think|>",
        "<unused5> <start_of_turn> <0x41> <mask> <pad>",
        "<<bos>> <|image|><|audio|><|video|>",
        "NUL\x00byte and \x07 bell and \x1b[31m escape",
        "\ufffd replacement \ufeff bom \u200b zero width",
        "def hello():\n    print('world')\n",
        "fn main() { let x: Vec<u8> = vec![1, 2, 3]; }",
        "SELECT * FROM users WHERE id = 42;",
        '{"key": "value", "list": [1, 2, 3], "nested": {"a": null}}',
        "https://example.com/path?query=1&other=two#frag",
        "a" * 300,
        "ab" * 200,
        "Word " * 120,
        "𝕳𝖊𝖑𝖑𝖔 𝔀𝓸𝓻𝓵𝓭 ꙮ 𓀀 🀄",
    ]
    rng = random.Random(4)
    alphabet = (
        list("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")
        + list(" _-.,;:!?'\"()[]{}<>/\\|@#$%^&*+=~`\n\t")
        + list("éüñßøçåæœ")
        + list("世界日本語中文测试한국어텍스트")
        + ["▁", "\u2581\u2581", "🎉", "🌍", "\U0001d518", "\u0301", "\x00", "<bos>", "<|turn>"]
    )
    for _ in range(300):
        n = rng.randint(1, 120)
        cases.append("".join(rng.choice(alphabet) for _ in range(n)))
    return cases


def build_fixtures() -> None:
    from tokenizers import Tokenizer
    from transformers import AutoTokenizer

    path = fetch_tokenizer_json()
    engine = Tokenizer.from_file(str(path))
    sdk = AutoTokenizer.from_pretrained(REPO, revision=REVISION)

    entries = []
    for text in fixture_inputs():
        ids = engine.encode(text).ids
        sdk_ids = sdk.encode([text])[0]
        assert ids == sdk_ids, (text, ids, sdk_ids)
        entries.append({"input": text, "ids": ids})

    FIXTURE_OUT.write_text(
        json.dumps(
            {
                "source": f"{REPO}@{REVISION}",
                "tokenizer_json_sha256": TOKENIZER_SHA256,
                "cases": entries,
            },
            ensure_ascii=False,
            indent=1,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {FIXTURE_OUT} ({len(entries)} cases)", file=sys.stderr)


if __name__ == "__main__":
    commands = {"data": build_data, "fixtures": build_fixtures}
    if len(sys.argv) != 2 or sys.argv[1] not in commands:
        sys.exit(f"usage: {sys.argv[0]} {{{'|'.join(commands)}}}")
    commands[sys.argv[1]]()
