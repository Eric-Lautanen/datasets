"""Voice scan for the jsonl datasets. Not part of the pipeline: it looks for
the writing faults a schema check cannot see. Run it after every batch:

    python tools/quality_scan.py            # both sets
    python tools/quality_scan.py english    # one set

Exit code 0 means no slop and no formula drift. A hit is a pointer, not a
verdict: read the row before you change it.
"""

import collections
import json
import os
import re
import sys

SLOP = [
    "delve", "dive into", "deep dive", "journey", "unlock", "leverage", "robust",
    "seamless", "tapestry", "testament", "ever-evolving", "game-chang", "landscape",
    "realm", "embark", "elevate", "harness", "foster", "meticulous", "plethora",
    "myriad", "pivotal", "crucial", "in today's", "at the end of the day", "the key is",
    "remember that", "keep in mind", "great question", "certainly", "of course",
    "let me know", "feel free", "i hope", "as an ai", "here's", "in conclusion",
    "supercharge", "empower", "unleash", "cutting-edge", "state-of-the-art",
    "best-in-class", "holistic", "synergy", "paradigm", "nuanced", "arguably",
    "it is important to note", "worth noting", "that said",
    # plain-English metaphors that slipped in as advice
    "it is the map", "is the truth", "a hope", "big city of files", "the glue",
]
FORMULA = ("then", "so", "and", "yes", "no", "okay", "right")
CEILING_FORMULA = 15.0


def words(text):
    return re.findall(r"[a-z0-9']+", text.lower())


def scan(base, prefix):
    slop, style, echo, n = [], [], [], 0
    openers = collections.Counter()
    for name in sorted(os.listdir(base)):
        if not name.endswith(".jsonl"):
            continue
        for line in open(os.path.join(base, name), encoding="utf-8"):
            if not line.strip():
                continue
            row = json.loads(line)
            n += 1
            rid = row.get("id", "?")
            turns = row["turns"]
            first = next(i for i, t in enumerate(turns) if t["role"] == "assistant")
            for i, turn in enumerate(turns):
                if turn["role"] != "assistant":
                    continue
                plain = re.sub(r"```.*?```", "", turn["text"], flags=re.S)
                plain = re.sub(r"`([^`]*)`", lambda m: m.group(1), plain).strip()
                prose = re.sub(r"`[^`]*`", "", turn["text"]).strip()
                low = plain.lower()
                for word in SLOP:
                    if word in low:
                        slop.append((rid, word, plain[:60]))
                if "!" in prose or re.search(r"\s[-–—]\s", prose) or "—" in prose:
                    style.append((rid, prose[:60]))
                if re.search(r"\b(is not just|isn't just|not only)\b", low):
                    style.append((rid, prose[:60]))
                if i > 0 and turns[i - 1]["role"] == "user":
                    said = words(turns[i - 1]["text"])
                    if said and not set(said) & set(words(plain)):
                        echo.append((rid, plain[:60]))
                if i == first:
                    openers[" ".join(words(plain)[:2])] += 1
    formula = sum(v for k, v in openers.items() if k.split()[0] in FORMULA)
    pct = round(100 * formula / max(n, 1), 1)
    print("== %s: %d rows ==" % (prefix, n))
    print("slop %d, style %d (%d dashes, %d bangs), no_echo %d"
          % (len(slop), len(style), len(style), len(style), len(echo)))
    print("formula_openers %d (%s%%) ceiling %s%%" % (formula, pct, CEILING_FORMULA))
    for hit in slop[:10]:
        print("  slop ", hit)
    for hit in echo[:10]:
        print("  echo ", hit)
    print("top two word openers", [(k, v) for k, v in openers.most_common(2)])
    return len(slop), len(style), pct > CEILING_FORMULA


def main():
    sets = sys.argv[1:] or ["english", "rust"]
    bad = 0
    for base in sets:
        if not os.path.isdir(base):
            print("no such folder:", base)
            return 2
        slop, style, drift = scan(base, base)
        bad += slop + style + (1 if drift else 0)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
