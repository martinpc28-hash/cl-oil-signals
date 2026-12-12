"""Inyecta data/analysis.json en template.html y genera index.html."""
import json
from pathlib import Path

BASE = Path(__file__).parent
data = json.loads((BASE / "data" / "analysis.json").read_text(encoding="utf-8"))
blob = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
html = (BASE / "template.html").read_text(encoding="utf-8").replace("/*DATA*/null", blob)
(BASE / "index.html").write_text(html, encoding="utf-8")
print(f"index.html: {len(html)/1024:.0f} KB")
