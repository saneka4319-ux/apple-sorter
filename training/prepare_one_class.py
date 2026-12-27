from pathlib import Path

DATA_DIR = Path(r"D:\apple-sorter\data")

for split in ("train", "valid", "test"):
    labels_dir = DATA_DIR / split / "labels"
    if not labels_dir.exists():
        continue

    for txt_file in labels_dir.glob("*.txt"):
        lines = txt_file.read_text(encoding="utf-8").splitlines()
        new_lines = []
        for line in lines:
            parts = line.strip().split()
            if len(parts) >= 5:
                parts[0] = "0"
                new_lines.append(" ".join(parts))
        txt_file.write_text("\n".join(new_lines) + ("\n" if new_lines else ""), encoding="utf-8")

print("Готово: разметка приведена к классу 0 (apple).")