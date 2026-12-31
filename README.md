# GPT-2 BPE tokenizer in Blood

A small byte-level BPE encoder written in [Blood](https://github.com/anomalyco/blood), using the GPT-2 vocabulary and benchmarked against OpenAI's [tiktoken](https://github.com/openai/tiktoken).

It produces the same token count and token ID sum as `tiktoken` on the test corpus.

## Results
**Blood is about 2.0x as fast** as tiktoken on this test. It takes about half the time (50% less).

178 KB of ASCII text, single thread, three runs of best-of-5:

| Tokenizer | Time | Throughput |
|---|---|---|
| Blood 0.0.28, `--release` | 7.2 to 7.6 ms | about 24 MB/s |
| tiktoken 0.14.0 (from Python) | 14.5 to 14.9 ms | about 12 MB/s |

Measured on Linux x86-64, 2 cores, Intel(R) Xeon(R) Processor @ 2.10GHz. A default (non-release) Blood run took 57 ms.

### What this does not show

This is not a like-for-like comparison of Blood and Rust (tiktoken's core is Rust):

- This tokenizer splits text with hand-written ASCII rules. tiktoken runs a Unicode-aware regex.
- The tiktoken time includes building a Python list of token IDs.
- Only one small documentation corpus was tested.

## How it works

1. **Split** the text into pieces following the GPT-2 pattern (contractions, words, numbers, punctuation, whitespace).
2. **Map** each byte of a piece to its token ID.
3. **Merge** the adjacent pair with the best rank, repeating until no pair can merge.

## Limitations

- ASCII input only.
- Encoding only, with no decoder or special tokens.
- No cache for repeated words.
- Blood is pre-alpha, so newer releases may break this code. It was built with 0.0.28.

## Run it

You need [Blood](https://github.com/anomalyco/blood#get-started) (with Clang 16+), Python 3 and npm.

```sh
pip install tiktoken==0.14.0 regex
npm pack gpt-3-encoder && tar xzf gpt-3-encoder-*.tgz     # GPT-2 vocabulary, in ./package

# The corpus is built from Blood's docs, pinned so the numbers reproduce
git clone https://github.com/anomalyco/blood ../blood
git -C ../blood checkout 8d6bff1f422b869d09a3cf772212fcb391d01546

python3 bench.py package ../blood                          # tiktoken; writes ranks.txt and corpus.txt
blood run --release main.blood -- ranks.txt corpus.txt     # Blood
```

Expected from both: 63212 tokens with ID sum 416396726. Blood reports `best_ns`; divide by 1,000,000 for milliseconds.

## Files

| File | Purpose |
|---|---|
| `main.blood` | The tokenizer and its timing loop |
| `bench.py` | Prepares the inputs, times tiktoken and checks the logic |

`package/`, `*.tgz`, `ranks.txt` and `corpus.txt` are generated, so leave them out of the repo.
