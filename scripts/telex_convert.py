#!/usr/bin/env python3
import json
import sys
from pathlib import Path

def fix_mojibake(s: str) -> str:
    r""" 
    Messenger exports sometimes double-escape UTF-8 as \u00XX sequences of the original UTF-8 bytes,
    which become mojibake like 'Nguy\u00e1\u00bb\u0085n' -> 'Nguyễn' after re-decoding.
    After json.load, those sequences appear as characters like 'Ã¡', 'Ã»', etc.
    Treat the string as if it were Latin-1 bytes and decode as UTF-8.
    """
    if not isinstance(s, str):
        return s
    try:
        return s.encode('latin-1', errors='strict').decode('utf-8', errors='strict')
    except Exception:
        # Fallback:
        try:
            return s.encode('latin-1', errors='ignore').decode('utf-8', errors='ignore')
        except Exception:
            return s

def main():
    if len(sys.argv) < 2:
        print("Usage: telex_convert.py <input_message_json> [output_jsonl]")
        sys.exit(1)

    in_path = Path(sys.argv[1])
    out_path = Path(sys.argv[2]) if len(sys.argv) >= 3 else in_path.with_suffix('.jsonl')

    with in_path.open('r', encoding='utf-8') as f:
        data = json.load(f)

    messages = data.get('messages', [])
    count_total = 0
    count_written = 0

    with out_path.open('w', encoding='utf-8') as out_f:
        for msg in messages:
            count_total += 1
            sender = msg.get('sender_name')
            content = msg.get('content')

            # Only keep text messages that actually have content
            if sender is None or content is None:
                continue

            sender = fix_mojibake(sender)
            content = fix_mojibake(content)

            # Normalize common whitespace artifacts
            content = content.replace('\r\n', '\n').replace('\r', '\n').strip()

            # Skip empty after cleaning
            if not content:
                continue

            out_obj = {
                "sender_name": sender,
                "content": content
            }
            out_f.write(json.dumps(out_obj, ensure_ascii=False) + "\n")
            count_written += 1

    print(f"Processed {count_total} messages. Wrote {count_written} text lines to {out_path}")

if __name__ == "__main__":
    main()
