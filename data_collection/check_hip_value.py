
import os
current_dir = os.path.dirname(os.path.abspath(__file__))
base_dir = os.path.abspath(os.path.join(current_dir, ".."))
filePath = os.path.join(base_dir, "data", "スリーサイズ（ヒップ） _ U-tools（ウマ娘攻略ツール集）.html")
target = "アイネスフウジン"

with open(filePath, "r", encoding="utf-8") as f:
    content = f.read()

index = content.find(target)
if index != -1:
    start = max(0, index - 200)
    end = min(len(content), index + 400)
    print(f"Match found at index {index}")
    print(f"Context:\n{content[start:end]}")
else:
    print(f"Target '{target}' not found.")
