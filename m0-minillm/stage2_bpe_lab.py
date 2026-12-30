"""第 2 站实战实验：亲眼对比 Character-level vs 手写 Byte-level BPE vs 工业级 BPE (GPT-2 / GPT-4o)。

两项实验（全部跑在你的真实中/英/日 5MB 语料上）：
  实验 A：~40 行透明纯 Python Byte-level BPE Trainer（无任何黑盒，完整展示 UTF-8 Bytes → Merge Table → Encode/Decode）
  实验 B：在你本地的 3 份 5MB 语料上，实测 CharTokenizer vs GPT-2 (50K) vs GPT-4o (200K) 的
          Token 数、Compression Ratio (bytes/tok)、有效 Context 视野、O(T²) Attention 算力倍数与中/日文 Token 税。
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import regex as re
import tiktoken

# GPT-4 风格 Pre-tokenization Regex：防止跨词/标点边界乱合并，保留前导空格
GPT4_PRETOK_PATTERN = (
    r"'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,3}"
    r"| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"
)
PRETOK_RE = re.compile(GPT4_PRETOK_PATTERN)


# ==============================================================================
# 实验 A：透明 40 行纯 Python Byte-level BPE
# ==============================================================================
class MiniByteBPE:
    def __init__(self) -> None:
        # 基础词表：0..255 全部单字节，永远不会 OOV
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        self.merges: list[tuple[int, int]] = []
        self.merge_rank: dict[tuple[int, int], tuple[int, int]] = {}  # (a,b) -> (rank, new_id)

    def train(self, text: str, num_merges: int = 64) -> None:
        # 1. Regex Pre-tokenization + 统计每个 Chunk 出现次数
        chunk_counts = Counter(PRETOK_RE.findall(text))
        word_freqs: list[tuple[list[int], int]] = [
            (list(chunk.encode("utf-8")), cnt) for chunk, cnt in chunk_counts.items()
        ]

        # 2. 贪心循环合并最高频相邻 Byte Pair
        for rank in range(num_merges):
            pair_counts: Counter[tuple[int, int]] = Counter()
            for ids, cnt in word_freqs:
                for i in range(len(ids) - 1):
                    pair_counts[(ids[i], ids[i + 1])] += cnt

            if not pair_counts:
                break
            # 频次最高胜出；并列时按字节字典序较大者稳定破局（Lexicographical Tie-breaking）
            best_pair, best_cnt = max(
                pair_counts.items(),
                key=lambda kv: (kv[1], self.vocab[kv[0][0]], self.vocab[kv[0][1]]),
            )
            if best_cnt < 2:
                break

            new_id = 256 + rank
            self.vocab[new_id] = self.vocab[best_pair[0]] + self.vocab[best_pair[1]]
            self.merges.append(best_pair)
            self.merge_rank[best_pair] = (rank, new_id)

            # 在所有 Chunk 内应用本次合并
            new_word_freqs: list[tuple[list[int], int]] = []
            for ids, cnt in word_freqs:
                merged: list[int] = []
                i = 0
                while i < len(ids):
                    if i < len(ids) - 1 and ids[i] == best_pair[0] and ids[i + 1] == best_pair[1]:
                        merged.append(new_id)
                        i += 2
                    else:
                        merged.append(ids[i])
                        i += 1
                new_word_freqs.append((merged, cnt))
            word_freqs = new_word_freqs

    def encode(self, text: str) -> list[int]:
        out: list[int] = []
        for chunk in PRETOK_RE.findall(text):
            ids = list(chunk.encode("utf-8"))
            # 严格按 Merge Table 里的 Rank 从小到大合并（绝不按当前句子频次！）
            while len(ids) >= 2:
                best: tuple[int, int, tuple[int, int]] | None = None
                for i in range(len(ids) - 1):
                    pair = (ids[i], ids[i + 1])
                    if pair in self.merge_rank:
                        rank, new_id = self.merge_rank[pair]
                        if best is None or rank < best[0]:
                            best = (rank, new_id, pair)
                if best is None:
                    break
                _, new_id, (a, b) = best
                nxt: list[int] = []
                i = 0
                while i < len(ids):
                    if i < len(ids) - 1 and ids[i] == a and ids[i + 1] == b:
                        nxt.append(new_id)
                        i += 2
                    else:
                        nxt.append(ids[i])
                        i += 1
                ids = nxt
            out.extend(ids)
        return out

    def decode(self, ids: list[int]) -> str:
        raw = b"".join(self.vocab[i] for i in ids)
        return raw.decode("utf-8", errors="replace")


def fmt_token_bytes(b: bytes) -> str:
    try:
        return repr(b.decode("utf-8"))
    except UnicodeDecodeError:
        return repr(b)


def run_experiment_a(en_path: Path, zh_path: Path) -> None:
    print("=" * 78)
    print("实验 A：40 行纯 Python Byte-level BPE 从零训练（中/英真实语料前 100KB）")
    print("=" * 78)
    for label, path, sample in [
        ("English", en_path, "Once upon a time, there was a friendly dog named Max."),
        ("Chinese", zh_path, "从前，有一个小女孩，名叫莉莉。她很喜欢和妈妈一起去公园玩。"),
    ]:
        corpus = path.read_text(encoding="utf-8")[:100_000]
        bpe = MiniByteBPE()
        bpe.train(corpus, num_merges=80)

        ids = bpe.encode(sample)
        decoded = bpe.decode(ids)
        assert decoded == sample, "Round-trip decode mismatch!"
        raw_bytes = len(sample.encode("utf-8"))

        print(f"\n[{label}] Vocab={len(bpe.vocab)} (256 base + {len(bpe.merges)} merges)")
        top8 = [f"#{r}:{fmt_token_bytes(bpe.vocab[256 + r])}" for r in range(min(8, len(bpe.merges)))]
        print("  最先学到的 8 个 Merge:", ", ".join(top8))
        print(f"  测试句 ({raw_bytes} UTF-8 bytes → {len(ids)} tokens, {raw_bytes/len(ids):.2f} B/tok):")
        tok_strs = [fmt_token_bytes(bpe.vocab[i]) for i in ids]
        print("  切分结果:", " | ".join(tok_strs[:18]) + (" | ..." if len(tok_strs) > 18 else ""))
        print(f"  无损还原校验 decode(encode(s)) == s : ✅")


def run_experiment_b(root: Path) -> None:
    print("\n" + "=" * 78)
    print("实验 B：真实 5MB 三语语料实测（CharTokenizer vs GPT-2 50K vs GPT-4o 200K）")
    print("=" * 78)
    datasets = [
        ("English (5MB)", root / "assignments/a1-basics/tests/fixtures/tinystories_sample_5M.txt"),
        ("Chinese (5MB)", root / "m0-minillm/data/tinystories_zh_5M.txt"),
        ("Japanese (5MB)", root / "m0-minillm/data/tinystories_ja_5M.txt"),
    ]
    enc_gpt2 = tiktoken.get_encoding("gpt2")        # Vocab 50,257 (英文主导)
    enc_gpt4o = tiktoken.get_encoding("o200k_base") # Vocab 200,019 (多语言现代大词表)

    header = f"{'Dataset':<15} | {'Tokenizer':<18} | {'Vocab':>7} | {'Total Tokens':>12} | {'B/tok':>6} | {'128-ctx 装多少字':>14} | {'O(T²)相对算力':>12}"
    print(header)
    print("-" * len(header))

    for name, path in datasets:
        if not path.exists():
            continue
        text = path.read_text(encoding="utf-8")
        # 抽前 500KB 即可极精准测出分布且 <1 秒跑完
        slice_text = text[:500_000]
        n_bytes = len(slice_text.encode("utf-8"))
        n_chars = len(slice_text)

        char_vocab = len(set(text))
        t_char = n_chars
        t_gpt2 = len(enc_gpt2.encode(slice_text, allowed_special={"<|endoftext|>"}))
        t_gpt4o = len(enc_gpt4o.encode(slice_text, allowed_special={"<|endoftext|>"}))

        rows = [
            ("CharTokenizer", char_vocab, t_char),
            ("GPT-2 BPE", enc_gpt2.n_vocab, t_gpt2),
            ("GPT-4o BPE", enc_gpt4o.n_vocab, t_gpt4o),
        ]
        for tok_name, v, t in rows:
            b_per_tok = n_bytes / t
            chars_in_128 = int(128 * (n_chars / t))
            attn_ratio = (t / t_gpt4o) ** 2
            print(
                f"{name:<15} | {tok_name:<18} | {v:>7,} | {t:>12,} | {b_per_tok:>6.2f} "
                f"| {chars_in_128:>11,} 字 | {attn_ratio:>10.2f}×"
            )
        print("-" * len(header))


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    en_path = root / "assignments/a1-basics/tests/fixtures/tinystories_sample_5M.txt"
    zh_path = root / "m0-minillm/data/tinystories_zh_5M.txt"
    run_experiment_a(en_path, zh_path)
    run_experiment_b(root)


if __name__ == "__main__":
    main()
