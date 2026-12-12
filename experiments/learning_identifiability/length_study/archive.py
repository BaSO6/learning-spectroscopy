"""Bundle the sources, data, frozen predictions, tables and figures using relative paths."""
from pathlib import Path
import hashlib
import zipfile

root=Path(__file__).resolve().parent
parent=root.parent
target=root/"length_identifiability.zip"
support=[parent/"runtime.py",parent/"setup_arms.py"]
support += [parent/"results"/f"p2_{k}.json" for k in ("key","support","future_private","library")]
files=sorted(p for p in root.rglob("*") if p.is_file() and "__pycache__" not in p.parts
             and not p.name.startswith(".") and p.suffix!=".zip" and p.name!="SHA256SUMS")
hashfile=root/"results"/"SHA256SUMS"
paths=sorted(files+support)
hashfile.write_text("".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(parent)}\n" for p in paths))
with zipfile.ZipFile(target,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=7) as z:
    for p in paths+[hashfile]:
        z.write(p,p.relative_to(parent.parent))
with zipfile.ZipFile(target) as z:
    assert z.testzip() is None
    print(f"{len(z.namelist())} archived files, {target.stat().st_size:,} bytes")
