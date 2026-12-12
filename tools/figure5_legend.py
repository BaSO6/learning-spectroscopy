"""Correct the uncertainty label in the original vector artwork."""
from pathlib import Path
import pymupdf as pdf
from matplotlib import font_manager

paper = Path(__file__).resolve().parents[1] / 'paper'
with pdf.open(paper / 'figures_current/main/fig05_persistence_boundary.pdf') as doc:
    page = doc[0]
    old = 'D4 history cosine (mean ± s.d.)'
    matches = [span for block in page.get_text('dict')['blocks'] for line in block.get('lines', [])
               for span in line['spans'] if span['text'] == old]
    span, = matches
    page.add_redact_annot(pdf.Rect(span['bbox']), fill=False)
    page.apply_redactions(images=0, graphics=0)
    page.insert_text(span['origin'], 'D4 history cosine (95% CI)', fontsize=span['size'],
                     fontname='LegendSans', fontfile=str(font_manager.findfont('DejaVu Sans')))
    doc.subset_fonts()
    doc.save(paper/'fig05_detail.pdf', garbage=4, deflate=True)
