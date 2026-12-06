from pathlib import Path

progress_file = Path("data/index/progress.txt")

if not progress_file.exists():
    progress_file.write_text("0")

current = int(progress_file.read_text())

print("Current:", current)

progress_file.write_text(str(current + 50))

print("Updated:", current + 50)