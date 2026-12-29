#!/usr/bin/env python3
"""Generate Qwen4 tokenizer oracle fixtures for the C++ test.

Loads the official compat tokenizer.json with the `tokenizers` library, encodes a
set of synthetic (non-private) probe strings, and dumps the expected token ids
into cases.json.

Usage:
    python gen_fixture.py <tokenizer-compat__tokenizer.json> <out_dir>
"""
import json
import os
import sys

CASES = [
    "Hello, world! How are you doing today?",
    "你好，世界！这是一段中文测试文本。",
    "🎉 Welcome to the party! 🌟🚀",
    "alpha   beta    gamma\t\t\tdelta",
    "def add(a, b):\n    return a + b\n",
    "# Title\n\n- item one\n- item two\n\n**bold** text",
    "/usr/local/bin/python.exe  C:\\Users\\MuWinds\\proj\\main.cpp",
    '{"name": "coffin", "version": "0.1", "tags": ["a", "b"]}',
    "mcp__tabby_mcp  mcp__filesystem__read  __dunder__  snake_case",
    "It's I'm you're we've don't won't he's that's",
    "TensorFlow 和 PyTorch 都是深度学习框架，v2.1 版本很热门。",
    "line one.\nline two!\nline three?",
    "trailing spaces here    \n  next",
    "café résumé naïve jalapeño",
    "The number 1234567 is 99.9% of 1,000,000",
    "!!! ... --- ... ??? \"quotes\" 'single' (paren) [bracket] {brace}",
    "You are a helpful coding assistant.\n\n"
    "Tools available:\n"
    "- mcp__tabby_mcp__search\n"
    "- mcp__filesystem__read\n\n"
    "Please review the file `src/main.cpp` and summarize the changes.\n"
    "调用 read_file 读取路径 /usr/local/etc/config，参数如下：\n"
    '{"path": "/etc/hosts", "offset": 0}\n\n'
    "Then answer in Chinese, keep it short.",
]


def main() -> None:
    ref = sys.argv[1]
    out_dir = sys.argv[2]
    os.makedirs(out_dir, exist_ok=True)

    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(ref)
    out = []
    for text in CASES:
        enc = tok.encode(text, add_special_tokens=False)
        out.append({"text": text, "ids": list(enc.ids)})

    with open(os.path.join(out_dir, "cases.json"), "w", encoding="utf-8") as f:
        json.dump({"cases": out}, f, ensure_ascii=False, indent=1)

    with open(os.path.join(out_dir, "cases_ids.txt"), "w", encoding="utf-8") as f:
        for c in out:
            f.write(c["text"].replace("\n", "\\n") + "\n")
            f.write(" ".join(str(i) for i in c["ids"]) + "\n\n")

    print(f"Wrote {len(out)} cases to {out_dir}")


if __name__ == "__main__":
    main()
