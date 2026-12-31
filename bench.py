import json, sys, time, pathlib, tiktoken
pkg, repo = map(pathlib.Path, sys.argv[1:3])
enc = json.loads((pkg/"encoder.json").read_text())
bs = list(range(33,127))+list(range(161,173))+list(range(174,256)); cs = bs[:]; n = 0
for b in range(256):
    if b not in bs: bs.append(b); cs.append(256+n); n += 1
b2c = {b: chr(c) for b, c in zip(bs, cs)}; c2b = {c: b for b, c in b2c.items()}
ranks = {bytes(c2b[c] for c in t): i for t, i in enc.items() if t != "<|endoftext|>"}
byte_ids = [enc[b2c[b]] for b in range(256)]
merges = {}
for line in (pkg/"vocab.bpe").read_text().split("\n")[1:]:
    if line:
        a, b = line.split(" "); merges[(enc[a], enc[b])] = enc[a+b]
pathlib.Path("ranks.txt").write_text("".join(f"{i}\n" for i in byte_ids) + "".join(f"{a} {b} {c}\n" for (a,b),c in merges.items()))
text = "".join(p.read_text(errors="ignore") for p in sorted((repo/"docs").rglob("*.md")))
text = text.encode("ascii", "ignore").decode().replace("\r", "")[:1_000_000]
pathlib.Path("corpus.txt").write_text(text)
pat = r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
tk = tiktoken.Encoding(name="gpt2_local", pat_str=pat, mergeable_ranks=ranks, special_tokens={})
best = 9e9
for _ in range(5):
    t = time.perf_counter(); ids = tk.encode_ordinary(text); best = min(best, time.perf_counter()-t)
print(f"tiktoken {tiktoken.__version__}: tokens={len(ids)} id_sum={sum(ids)} best_ms={best*1000:.1f} MB/s={len(text)/best/1e6:.1f}")
# Python port of main.blood's algorithm, to check the logic
import regex
def py_encode(s):
    out = []
    for piece in regex.findall(pat, s):
        p = [byte_ids[b] for b in piece.encode()]
        while len(p) > 1:
            m = min((merges.get((p[i],p[i+1]), 1<<60) for i in range(len(p)-1)))
            if m == 1<<60: break
            q=[]; i=0
            while i < len(p):
                if i+1 < len(p) and merges.get((p[i],p[i+1])) == m: q.append(m); i+=2
                else: q.append(p[i]); i+=1
            p=q
        out += p
    return out
print("algorithm matches tiktoken:", py_encode(text) == ids)

def cls(c): return 0 if c in " \n\t\r\x0b\x0c" else 1 if c.isalpha() else 2 if c.isdigit() else 3
def next_end(s, i):  # same rules as next_end in main.blood
    n = len(s)
    if s[i] == "'" and i+1 < n:
        if s[i+1] in "stmd": return i+2
        if s[i+1:i+3] in ("re", "ve", "ll"): return i+3
    j = i
    if s[i] == " " and i+1 < n and cls(s[i+1]) != 0: j = i+1
    k = cls(s[j])
    if k != 0:
        while j < n and cls(s[j]) == k: j += 1
        return j
    while j < n and cls(s[j]) == 0: j += 1
    return j-1 if j < n and j-i > 1 else j
def split(s):
    i = 0; out = []
    while i < len(s):
        e = next_end(s, i); out.append(s[i:e]); i = e
    return out
print("splitter matches the GPT-2 regex:", split(text) == regex.findall(pat, text))
