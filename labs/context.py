"""Estimate full BF16 KV cache for independent Qwen3-0.6B sessions."""
import argparse


def positive(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return n


def kv_mib(tokens, sessions=1):
    return tokens * sessions * 2 * 28 * 8 * 128 * 2 / 2**20


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name, default in dict(tool=2048, sessions=1, rounds=5, limit=8192,
                              base=1024, overhead=128, reserve=1024).items():
        parser.add_argument("--" + name, type=positive, default=default)
    a = parser.parse_args()
    print("round   input   with_output   remaining   total_KV_MiB")
    for r in range(1, a.rounds + 1):
        prompt = a.base + r * (a.overhead + a.tool)
        total = prompt + a.reserve
        left = a.limit - total
        print(f"{r:5} {prompt:7} {total:13} {left:11} {kv_mib(total, a.sessions):14.1f}",
              "OVER" if left < 0 else "")


if __name__ == "__main__":
    main()
