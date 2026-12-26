"""Git filter: commits notebooks without outputs, while yours keep theirs.

    python tools/strip_notebook.py --install

Outputs show how a home uses power. Run the line above once per copy of the project.
"""
import json
import subprocess
import sys

if "--install" in sys.argv:
    for key, value in {"clean": "python tools/strip_notebook.py", "smudge": "cat", "required": "true"}.items():
        subprocess.run(["git", "config", f"filter.strip-notebook.{key}", value], check=True)
    print("From now on this copy commits notebooks without outputs.")
    sys.exit()
book = json.loads(sys.stdin.buffer.read().decode("utf-8"))
for cell in book["cells"]:
    cell["metadata"] = {}
    if cell["cell_type"] == "code":
        cell["outputs"], cell["execution_count"] = [], None
sys.stdout.buffer.write((json.dumps(book, indent=1, ensure_ascii=False) + "\n").encode("utf-8"))
