"""Run a real one-PDF inference, without starting a web server."""
import argparse
import json
import os
from pathlib import Path
from .engine import Engine, MAX_BYTES, pdf_paper, check_question

def example_pdf(text="The pilot enrolled 120 participants. The model attained 82 percent accuracy."):
    """A small real text PDF with no external data or dependency."""
    stream = f"BT /F1 12 Tf 50 700 Td ({text}) Tj ET".encode("ascii")
    objs = [b"<< /Type /Catalog /Pages 2 0 R >>", b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>",
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
            b"<< /Length "+str(len(stream)).encode()+b" >>\nstream\n"+stream+b"\nendstream"]
    pdf = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for i,obj in enumerate(objs,1):
        offsets.append(len(pdf));pdf.extend(f"{i} 0 obj\n".encode()+obj+b"\nendobj\n")
    start = len(pdf)
    pdf.extend(f"xref\n0 {len(offsets)}\n0000000000 65535 f \n".encode())
    for offset in offsets[1:]:
        pdf.extend(f"{offset:010d} 00000 n \n".encode())
    pdf.extend(f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{start}\n%%EOF\n".encode())
    return bytes(pdf)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets", default=os.environ.get("PAPERLENS_SCIENTIFIC_ASSETS", "private_scientific_assets"))
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--pdf", type=Path)
    p.add_argument("--synthetic", action="store_true", help="Use a known-answer fictional PDF.")
    p.add_argument("--question")
    p.add_argument("--out", type=Path)
    p.add_argument("--preflight", action="store_true")
    a = p.parse_args()
    eng = Engine(a.assets, a.gpu)
    print("Preflight:", eng.preflight(), flush=True)
    if a.preflight:
        return
    if bool(a.pdf) == a.synthetic or not a.question:
        p.error("Choose exactly one of --pdf or --synthetic, and supply --question")
    question = check_question(a.question)
    if a.synthetic:
        paper = pdf_paper(example_pdf(), "fictional-pilot.pdf")
    else:
        with a.pdf.open("rb") as f:
            paper = pdf_paper(f.read(MAX_BYTES+1), a.pdf.name)
    result = eng.answer(paper, question)
    payload = json.dumps(result, ensure_ascii=False, indent=2)
    if a.out:
        a.out.write_text(payload, encoding="utf-8")
    print(payload)
if __name__ == "__main__":
    main()
