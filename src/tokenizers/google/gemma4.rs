//! Gemma 4 tokenizer, ported from Google's official tokenizer definition
//!
//! Google's GenAI SDK (`google/genai/_local_tokenizer_loader.py` in python-genai) counts
//! tokens for Gemma 4 based Gemini models with the Hugging Face tokenizer of
//! `google/gemma-4-E4B-it`. That tokenizer is a byte-fallback BPE model whose pipeline is:
//!
//! 1. Split out added (special) tokens such as `<bos>` or `<|turn>`, matched leftmost-longest
//!    on the raw text.
//! 2. Replace every space with `▁` (U+2581).
//! 3. Run BPE over each remaining segment, starting from single characters and falling back
//!    to `<0xXX>` byte tokens for characters outside the vocabulary.
//!
//! No BOS/EOS tokens are added, matching the SDK's `count_tokens`.
//!
//! The vocabulary and merges are converted from Google's `tokenizer.json` by
//! `scripts/build_gemma4_tokenizer.py` into `resources/gemma4/tokenizer.bin.zlib`.

use crate::error::TokenError;
use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::OnceLock;

const DATA: &[u8] = include_bytes!("../../../resources/gemma4/tokenizer.bin.zlib");
const MAGIC: &[u8] = b"GEMMA4TK";
const FORMAT_VERSION: u32 = 1;
const ID_BITS: u32 = 18;
const ID_MASK: u32 = (1 << ID_BITS) - 1;

/// Largest input the tokenizer accepts; symbol positions are stored as `i32`
pub const MAX_INPUT_BYTES: usize = i32::MAX as usize;

/// Hasher for merge pairs packed into a `u64`
#[derive(Default)]
struct PairHasher(u64);

impl Hasher for PairHasher {
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_u64(u64::from(b));
        }
    }

    fn write_u64(&mut self, n: u64) {
        self.0 = (self.0 ^ n).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    }

    fn finish(&self) -> u64 {
        let mut h = self.0;
        h ^= h >> 33;
        h = h.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
        h ^= h >> 33;
        h = h.wrapping_mul(0xC4CE_B9FE_1A85_EC53);
        h ^ (h >> 33)
    }
}

type MergeMap = HashMap<u64, (u32, u32), BuildHasherDefault<PairHasher>>;

fn pair_key(left: u32, right: u32) -> u64 {
    (u64::from(left) << 32) | u64::from(right)
}

/// A pending merge, ordered so that `BinaryHeap` pops the lowest rank, then the leftmost position
#[derive(PartialEq, Eq)]
struct Merge {
    pos: u32,
    rank: u32,
    new_id: u32,
}

impl Ord for Merge {
    fn cmp(&self, other: &Self) -> Ordering {
        other.rank.cmp(&self.rank).then_with(|| other.pos.cmp(&self.pos))
    }
}

impl PartialOrd for Merge {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

#[derive(Clone, Copy)]
struct Symbol {
    id: u32,
    prev: i32,
    next: i32,
    len: u32,
}

/// Gemma 4 tokenizer (vocabulary of 262,144 tokens)
pub struct Gemma4Tokenizer {
    vocab_text: String,
    vocab_offsets: Vec<u32>,
    char_ids: HashMap<char, u32>,
    byte_ids: [u32; 256],
    merges: MergeMap,
    added_tokens: Vec<(u32, usize)>,
    added_first_bytes: [bool; 256],
}

struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self.pos.checked_add(n).filter(|&end| end <= self.data.len());
        let end = end.ok_or("unexpected end of Gemma 4 tokenizer data")?;
        let slice = &self.data[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn u8(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }

    fn u32(&mut self) -> Result<u32, String> {
        let bytes = self.take(4)?;
        Ok(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
    }
}

impl Gemma4Tokenizer {
    /// Get the shared tokenizer, loading the embedded data on first use
    pub fn global() -> Result<&'static Self, TokenError> {
        static TOKENIZER: OnceLock<Result<Gemma4Tokenizer, String>> = OnceLock::new();
        TOKENIZER.get_or_init(|| Self::load(DATA)).as_ref().map_err(|e| {
            TokenError::Tokenization(format!("Failed to initialize Gemma 4 tokenizer: {}", e))
        })
    }

    fn load(compressed: &[u8]) -> Result<Self, String> {
        let data = miniz_oxide::inflate::decompress_to_vec_zlib(compressed)
            .map_err(|e| format!("corrupt Gemma 4 tokenizer data: {:?}", e))?;
        let mut r = Reader { data: &data, pos: 0 };

        if r.take(MAGIC.len())? != MAGIC {
            return Err("invalid Gemma 4 tokenizer data".to_string());
        }
        let version = r.u32()?;
        if version != FORMAT_VERSION {
            return Err(format!("unsupported Gemma 4 tokenizer data version {}", version));
        }

        let vocab_size = r.u32()? as usize;
        let mut vocab_text = String::new();
        let mut vocab_offsets = Vec::with_capacity(vocab_size + 1);
        vocab_offsets.push(0);
        for _ in 0..vocab_size {
            let len = r.u8()? as usize;
            let token = std::str::from_utf8(r.take(len)?).map_err(|e| e.to_string())?;
            vocab_text.push_str(token);
            vocab_offsets.push(vocab_text.len() as u32);
        }

        let token =
            |id: usize| &vocab_text[vocab_offsets[id] as usize..vocab_offsets[id + 1] as usize];
        let mut ids: HashMap<&str, u32> = HashMap::with_capacity(vocab_size);
        let mut char_ids = HashMap::new();
        for id in 0..vocab_size {
            let text = token(id);
            ids.insert(text, id as u32);
            let mut chars = text.chars();
            if let (Some(c), None) = (chars.next(), chars.next()) {
                char_ids.insert(c, id as u32);
            }
        }

        let mut byte_ids = [0u32; 256];
        for (byte, slot) in byte_ids.iter_mut().enumerate() {
            let name = format!("<0x{:02X}>", byte);
            *slot = *ids.get(name.as_str()).ok_or("missing byte fallback token")?;
        }

        let merge_count = r.u32()? as usize;
        let mut merges = MergeMap::with_capacity_and_hasher(merge_count, Default::default());
        for rank in 0..merge_count {
            let packed = r.u32()?;
            let merged = (packed & ID_MASK) as usize;
            let split_chars = (packed >> ID_BITS) as usize;
            if merged >= vocab_size {
                return Err("merge refers to an unknown token".to_string());
            }
            let text = token(merged);
            let split = text.char_indices().nth(split_chars).map(|(i, _)| i).ok_or("bad merge")?;
            let left = *ids.get(&text[..split]).ok_or("merge token missing from vocabulary")?;
            let right = *ids.get(&text[split..]).ok_or("merge token missing from vocabulary")?;
            merges.insert(pair_key(left, right), (rank as u32, merged as u32));
        }

        let added_count = r.u32()? as usize;
        let mut added_tokens = Vec::with_capacity(added_count);
        let mut added_first_bytes = [false; 256];
        for _ in 0..added_count {
            let id = r.u32()?;
            if id as usize >= vocab_size {
                return Err("added token refers to an unknown token".to_string());
            }
            let text = token(id as usize);
            let first = *text.as_bytes().first().ok_or("empty added token")?;
            added_first_bytes[first as usize] = true;
            added_tokens.push((id, text.len()));
        }

        if r.pos != data.len() {
            return Err("trailing Gemma 4 tokenizer data".to_string());
        }
        drop(ids);

        Ok(Self {
            vocab_text,
            vocab_offsets,
            char_ids,
            byte_ids,
            merges,
            added_tokens,
            added_first_bytes,
        })
    }

    /// Number of tokens in the vocabulary
    pub fn vocab_size(&self) -> usize {
        self.vocab_offsets.len() - 1
    }

    /// The vocabulary entry for a token id, as written in `tokenizer.json`
    pub fn token(&self, id: u32) -> Option<&str> {
        let id = id as usize;
        let start = *self.vocab_offsets.get(id)? as usize;
        let end = *self.vocab_offsets.get(id + 1)? as usize;
        Some(&self.vocab_text[start..end])
    }

    /// The raw bytes a token stands for: `▁` becomes a space and `<0xXX>` tokens become one byte
    pub fn token_bytes(&self, id: u32) -> Option<Vec<u8>> {
        if let Some(byte) = self.byte_ids.iter().position(|&b| b == id) {
            return Some(vec![byte as u8]);
        }
        Some(self.token(id)?.replace('\u{2581}', " ").into_bytes())
    }

    /// Count the tokens in `text`
    pub fn count_tokens(&self, text: &str) -> Result<usize, TokenError> {
        Ok(self.encode(text)?.len())
    }

    /// Encode `text` into token ids
    pub fn encode(&self, text: &str) -> Result<Vec<u32>, TokenError> {
        if text.len() > MAX_INPUT_BYTES {
            return Err(TokenError::InputTooLarge { size: text.len(), limit: MAX_INPUT_BYTES });
        }
        let mut ids = Vec::new();
        let bytes = text.as_bytes();
        let mut segment_start = 0;
        let mut i = 0;
        while i < bytes.len() {
            if self.added_first_bytes[bytes[i] as usize] && text.is_char_boundary(i) {
                if let Some((id, len)) = self.match_added_token(&text[i..]) {
                    self.encode_segment(&text[segment_start..i], &mut ids);
                    ids.push(id);
                    i += len;
                    segment_start = i;
                    continue;
                }
            }
            i += 1;
        }
        self.encode_segment(&text[segment_start..], &mut ids);
        Ok(ids)
    }

    fn match_added_token(&self, rest: &str) -> Option<(u32, usize)> {
        self.added_tokens
            .iter()
            .filter(|&&(id, _)| self.token(id).is_some_and(|t| rest.starts_with(t)))
            .max_by_key(|&&(_, len)| len)
            .copied()
    }

    fn encode_segment(&self, segment: &str, ids: &mut Vec<u32>) {
        if segment.is_empty() {
            return;
        }
        let normalized = segment.replace(' ', "\u{2581}");

        let mut symbols: Vec<Symbol> = Vec::with_capacity(normalized.len());
        let mut push = |id: u32, len: u32| {
            let index = symbols.len() as i32;
            if let Some(last) = symbols.last_mut() {
                last.next = index;
            }
            symbols.push(Symbol { id, prev: index - 1, next: -1, len });
        };
        for c in normalized.chars() {
            if let Some(&id) = self.char_ids.get(&c) {
                push(id, c.len_utf8() as u32);
            } else {
                let mut buf = [0u8; 4];
                for &b in c.encode_utf8(&mut buf).as_bytes() {
                    push(self.byte_ids[b as usize], 1);
                }
            }
        }

        self.merge_all(&mut symbols);
        ids.extend(symbols.iter().filter(|s| s.len != 0).map(|s| s.id));
    }

    fn merge_all(&self, symbols: &mut [Symbol]) {
        let mut queue: BinaryHeap<Merge> = symbols
            .windows(2)
            .enumerate()
            .filter_map(|(pos, w)| {
                self.merges.get(&pair_key(w[0].id, w[1].id)).map(|&(rank, new_id)| Merge {
                    pos: pos as u32,
                    rank,
                    new_id,
                })
            })
            .collect();

        while let Some(top) = queue.pop() {
            let pos = top.pos as usize;
            let current = symbols[pos];
            if current.len == 0 || current.next == -1 {
                continue;
            }
            let next_pos = current.next as usize;
            let right = symbols[next_pos];

            let still_valid = self
                .merges
                .get(&pair_key(current.id, right.id))
                .is_some_and(|&(_, new_id)| new_id == top.new_id);
            if !still_valid {
                continue;
            }

            let merged = &mut symbols[pos];
            merged.id = top.new_id;
            merged.len += right.len;
            merged.next = right.next;
            symbols[next_pos].len = 0;
            if right.next > -1 && (right.next as usize) < symbols.len() {
                symbols[right.next as usize].prev = pos as i32;
            }

            let current = symbols[pos];
            if current.prev >= 0 {
                let prev = symbols[current.prev as usize];
                if let Some(&(rank, new_id)) = self.merges.get(&pair_key(prev.id, current.id)) {
                    queue.push(Merge { pos: current.prev as u32, rank, new_id });
                }
            }
            if current.next >= 0 && (current.next as usize) < symbols.len() {
                let next = symbols[current.next as usize];
                if let Some(&(rank, new_id)) = self.merges.get(&pair_key(current.id, next.id)) {
                    queue.push(Merge { pos: top.pos, rank, new_id });
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tokenizer() -> &'static Gemma4Tokenizer {
        Gemma4Tokenizer::global().expect("embedded Gemma 4 data should load")
    }

    #[test]
    fn test_loads_full_vocabulary() {
        let tok = tokenizer();
        assert_eq!(tok.vocab_size(), 262_144);
        assert_eq!(tok.token(2), Some("<bos>"));
        assert_eq!(tok.token(105), Some("<|turn>"));
    }

    #[test]
    fn test_empty_input() {
        assert!(tokenizer().encode("").unwrap().is_empty());
    }

    #[test]
    fn test_known_ids() {
        assert_eq!(tokenizer().encode("my_var = x").unwrap(), vec![3307, 236779, 1967, 578, 1123]);
    }

    #[test]
    fn test_special_tokens_are_matched() {
        let tok = tokenizer();
        assert_eq!(tok.encode("<bos>").unwrap(), vec![2]);
        assert_eq!(tok.encode("<|turn>user").unwrap(), vec![105, tok.encode("user").unwrap()[0]]);
    }

    #[test]
    fn test_byte_fallback() {
        let tok = tokenizer();
        let ids = tok.encode("\u{1D518}").unwrap();
        let bytes: Vec<u8> = ids.iter().flat_map(|&id| tok.token_bytes(id).unwrap()).collect();
        assert_eq!(bytes, "\u{1D518}".as_bytes());
    }

    #[test]
    fn test_token_bytes_replaces_word_boundary() {
        let tok = tokenizer();
        let ids = tok.encode("Hello world").unwrap();
        let text: Vec<u8> = ids.iter().flat_map(|&id| tok.token_bytes(id).unwrap()).collect();
        assert_eq!(text, b"Hello world");
    }
}
