"""Inspect the Qwen3-0.6B template without loading model weights."""
import hashlib
import sys
from pathlib import Path
from urllib.request import urlopen

from transformers import AutoTokenizer

CACHE = Path(__file__).resolve().parents[1] / "models" / "qwen3-tokenizer"
HASHES = {
    "tokenizer_config.json": "d5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101",
    "tokenizer.json": "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
}


def load_tokenizer():
    CACHE.mkdir(parents=True, exist_ok=True)
    for name, expected in HASHES.items():
        path = CACHE / name
        if not path.exists():
            url = "https://modelscope.cn/models/Qwen/Qwen3-0.6B/resolve/master/" + name
            with urlopen(url, timeout=60) as response:
                data = response.read()
            if hashlib.sha256(data).hexdigest() != expected:
                raise ValueError(f"Upstream file changed: {name}")
            path.write_bytes(data)
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Unexpected local file: {name}")
    return AutoTokenizer.from_pretrained(CACHE, local_files_only=True)


SYSTEM = {"role": "system", "content": "你是订单助手。"}
QUESTION = {"role": "user", "content": "查一下订单 A1024 的状态。"}
HISTORY = [{"role": "user", "content": "只查已付款订单。"},
           {"role": "assistant", "content": "好的。"}]
TOOLS = [{"type": "function", "function": {
    "name": "get_order", "description": "查询订单状态",
    "parameters": {"type": "object", "properties": {"order_id": {"type": "string"}},
                   "required": ["order_id"]}}}]


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    tok = load_tokenizer()
    print("BPE", tok.backend_tokenizer.model.__class__.__name__)
    for text in [QUESTION["content"], "order", " order", "订单", "A1024"]:
        ids = tok.encode(text, add_special_tokens=False)
        assert tok.decode(ids) == text
        print(repr(text), len(ids), ids, [tok.decode([i]) for i in ids])

    def measure(label, history=(), tools=None, thinking=True, generate=True):
        messages = [SYSTEM, *history, QUESTION]
        opts = dict(tools=tools, enable_thinking=thinking, add_generation_prompt=generate)
        rendered = tok.apply_chat_template(messages, tokenize=False, **opts)
        ids = tok.apply_chat_template(messages, tokenize=True, **opts)
        assert ids == tok.encode(rendered, add_special_tokens=False)
        print(f"\n--- {label}: {len(ids)} tokens ---\n{rendered}")
        return len(ids)

    base = measure("base")
    for label, options in [
        ("no_generation_prompt", dict(generate=False)),
        ("history", dict(history=HISTORY)),
        ("tools", dict(tools=TOOLS)),
        ("thinking_off", dict(thinking=False)),
        ("combined", dict(history=HISTORY, tools=TOOLS, thinking=False)),
    ]:
        count = measure(label, **options)
        print(f"delta vs base: {count - base:+d}")


if __name__ == "__main__":
    main()
