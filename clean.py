import sys

with open("kdd_paper.txt", "r", encoding="utf-8") as f:
    text = f.read()

words = text.split()
clean_text = " ".join(words)

with open("kdd_clean.txt", "w", encoding="utf-8") as f:
    f.write(clean_text)

print("Cleaned text saved to kdd_clean.txt")
