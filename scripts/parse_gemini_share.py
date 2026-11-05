import re
import sys
import json

sys.stdout.reconfigure(encoding='utf-8')

with open('artifacts/gemini_share.html', 'r', encoding='utf-8') as f:
    html = f.read()

print('HTML length:', len(html))

# Let's search for text strings in html that look like conversational turns
# Look for JSON arrays of strings or escaped unicode
lines = html.splitlines()
print(f'Total lines: {len(lines)}')

# Look for large JS blocks
for i, line in enumerate(lines):
    if len(line) > 1000:
        print(f'Line {i}: len {len(line)}, preview: {line[:200]}...')
        # Check if line contains user text
        for kw in ['submission', 'casmi', '0.4', '0.5', '0.7', 'ranker', 'cleavage', 'formula', 'strategy', 'gemini']:
            if kw in line.lower():
                print(f'   -> contains keyword "{kw}"!')
