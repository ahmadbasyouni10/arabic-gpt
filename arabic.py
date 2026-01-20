from datasets import load_dataset
import re
from collections import Counter

ds = load_dataset("Jr23xd23/ArabicText-Large", split="train", streaming=True)

collectedText = []
charCount = 0
targetChars = 2_500_000
docCount = 0

print("Collecting Arabic text...\n")

for item in ds:
    text = item['text'].strip()
    text = re.sub(r'[^\u0600-\u06FF0-9\s.,!؟]', '', text)
    
    if len(text) < 100:
        continue
    
    collectedText.append(text)
    charCount += len(text)
    docCount += 1
    
    if docCount % 100 == 0:
        mb_size = charCount / 1_000_000
        print(f"Processed {docCount} documents | {mb_size:.2f}MB")
    
    if charCount >= targetChars:
        break

finalText = "\n\n".join(collectedText)
with open("arabic.txt", "w", encoding="utf-8") as f:
    f.write(finalText)

file_size_mb = len(finalText.encode("utf-8")) / (1024 * 1024)
vocab_size = len(set(finalText))
charCounts = Counter(finalText)

arabic_letters = {}
numbers = {}
latin = {}
for c, count in charCounts.items():
    if '\u0600' <= c <= '\u06FF':
        arabic_letters[c] = count
    elif c.isdigit():
        numbers[c] = count
    elif c.isalpha() and c not in arabic_letters:
        latin[c] = count

print(f"Created arabic.txt")
print(f"Characters: {len(finalText):,}")
print(f"File size: {file_size_mb:.2f} MB")
print(f"Documents: {docCount}")
print(f"Vocabulary: {vocab_size} unique characters")
print(f"  Arabic letters: {len(arabic_letters)} unique")
print(f"  Numbers: {len(numbers)} unique")
print(f"  Latin letters: {len(latin)} unique")

print(f"\nSAMPLE TEXT (first 1000 chars):")
print(finalText[:1000])