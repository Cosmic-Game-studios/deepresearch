"""Exhaust all nonempty byte fragmentations of a small, valid UTF-8 input."""
from codecs import getincrementaldecoder
import json

TEXT = "A\u20acB\U0001f6aaC"
DATA = TEXT.encode("utf-8")


def candidates(name, parts):
    if name == "independent":
        return [chunk.decode("utf-8") for chunk in parts]
    if name == "wait_for_end":
        return [""] * (len(parts) - 1) + [b"".join(parts).decode("utf-8")]
    if name == "incremental":
        decoder = getincrementaldecoder("utf-8")(errors="strict")
        return [decoder.decode(chunk, final=(i == len(parts)-1))
                for i, chunk in enumerate(parts)]
    raise ValueError(name)


def prefixes():
    # Build expected Unicode prefixes from code point lengths, not a stream decoder.
    result = {0: ""}
    for end in range(1, len(TEXT) + 1):
        result[len(TEXT[:end].encode("utf-8"))] = TEXT[:end]
    return [result[max(b for b in result if b <= k)] for k in range(len(DATA)+1)]


def run():
    expected = prefixes()
    count = 1 << (len(DATA) - 1)
    results = {}
    for name in ("independent", "wait_for_end", "incremental"):
        final_ok = prefix_ok = 0
        for mask in range(count):
            stops = [i for i in range(1, len(DATA)) if mask & (1 << (i-1))] + [len(DATA)]
            pieces = [DATA[a:b] for a, b in zip([0] + stops[:-1], stops)]
            try:
                output = candidates(name, pieces)
            except UnicodeDecodeError:
                continue
            final_ok += int("".join(output) == TEXT)
            prefix_ok += int(len(output) == len(stops) and all(
                "".join(output[:i+1]) == expected[n] for i, n in enumerate(stops)))
        results[name] = {"final": final_ok, "every_prefix": prefix_ok}
    return {"bytes": len(DATA), "partitions": count, "passes": results}


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
