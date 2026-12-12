"""Add vector emphasis to the archived figures and extend the online RL plate in place."""
import csv
import io
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager
import pymupdf as pdf

ROOT = Path(__file__).resolve().parent
ORIGINAL = ROOT / "figures_current" / "main"
TEAL = (0.0, 0.46, 0.44)
CORAL = (0.96, 0.32, 0.06)
ARMS = ("untouched", "task_only", "structured")
TASKS = ("Product", "Difference", "Complement")


def annotated(number):
    doc = pdf.open(next(ORIGINAL.glob(f"fig0{number}_*.pdf")))
    page = doc[0]
    if number == 1:
        # The original footer extends just below its media box.
        page.set_mediabox(pdf.Rect(0, -9, page.rect.width, page.rect.height))
        page.insert_text((617, 316), "Same displacement across each row", fontsize=11,
                         fontname="DejaVuBold", fontfile=str(font_manager.findfont(
                             font_manager.FontProperties(family="DejaVu Sans", weight="bold"))),
                         color=TEAL)
    elif number == 2:
        for phrase in ("Flat! Curvature removed", "Pure saddle"):
            r = page.search_for(phrase)[0]
            if phrase == "Pure saddle":
                r.x1 = 848.3
            page.draw_rect(r + (-2.3, -1.8, 2.3, 1.8), color=TEAL, width=1.25)
    elif number == 3:
        for x in (732.1, 878.6):
            page.draw_rect(pdf.Rect(x-13.2, 95.3, x+13.2, 121.4),
                           color=CORAL, width=1.65)
    doc.save(ROOT / f"fig0{number}_detail.pdf", deflate=True)
    doc.close()


def rows(filename):
    with (ROOT / filename).open() as stream:
        return list(csv.DictReader(stream))


def extend_trajectories():
    grid = rows("credit_function_grid.csv")
    endpoint = {(r["preparation"], r["task"]): r for r in rows("online_rl_source_data.csv")
                if r["comparison"] == "recovered" and r["step"] == "16"}
    assert len(endpoint) == 9
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.8,
                         "pdf.fonttype": 42, "axes.linewidth": .65, "xtick.major.width": .6,
                         "ytick.major.width": .6, "axes.spines.top": False,
                         "axes.spines.right": False})
    fig = plt.figure(figsize=(6.3, 2.05))
    ax = fig.add_axes([.113, .244, .35, .63])
    ax.set_title(r"$\mathbf{c}$   Credit at a fixed context", loc="left", fontsize=9.1, pad=6)
    for arm, label, color in zip(ARMS, ("Untouched", "Task only", "Structured"),
                                 ("#38618c", "#007b75", "#ad5f2c")):
        line = sorted((r for r in grid if r["arm"] == arm and float(r["task_context"]) == 0),
                      key=lambda r: float(r["answer_quality"]))
        assert len(line) == 21
        xx = [float(r["answer_quality"]) for r in line]
        ax.plot(xx, [float(r["recovered_credit"]) for r in line],
                color=color, label=label, lw=1.25)
    ax.plot(xx, [float(r["sealed_credit"]) for r in line], color=".14", ls="--",
            label="Sealed", lw=1.1)
    ax.set(xlabel="Answer quality", ylabel="Assigned credit", xticks=[-1,0,1], yticks=[-1,0,1])
    ax.legend(frameon=False, loc="upper left", fontsize=6.8, handlelength=1.35,
              borderaxespad=.12, labelspacing=.1)
    table = fig.add_axes([.537, .244, .438, .63])
    table.axis("off")
    table.set_title(r"$\mathbf{d}$   Weight displacement error", loc="left", fontsize=9.1, pad=6)
    # The error is the recorded norm of the difference of two full vectors.
    xs = (.025, .58, .88, 1.16)
    for x,t in zip(xs, ("Task", "Untouched", "Task only", "Structured")):
        table.text(x,.83,t,ha="left" if x == xs[0] else "center",fontsize=7.1)
    table.plot([.02,1.27],[.76,.76],lw=.55,color=".55",clip_on=False)
    for j,task in enumerate(TASKS):
        y = .56 - .255*j
        table.text(xs[0], y, task, fontsize=7.3)
        for arm,x in zip(ARMS,xs[1:]):
            row=endpoint[arm,task]
            pct=100*float(row["weight_displacement_difference_l2"])/float(row["true_weight_displacement_l2"])
            table.text(x,y,f"{pct:.1f}%",ha="center",fontsize=7.3)
    table.set(xlim=(0,1.28),ylim=(0,1))
    buf = io.BytesIO()
    fig.savefig(buf,format="pdf")
    plt.close(fig)
    with pdf.open(ROOT/"online_rl_trajectories.pdf") as original, pdf.open(stream=buf.getvalue(),filetype="pdf") as strip:
        w,h = original[0].rect.width,original[0].rect.height
        delta = strip[0].rect.height
        combined = pdf.open()
        page=combined.new_page(width=w,height=h+delta)
        page.show_pdf_page(pdf.Rect(0,0,w,h),original,0)
        page.show_pdf_page(pdf.Rect(0,h,w,h+delta),strip,0)
        combined.save(ROOT/"fig04_detail.pdf",deflate=True)
        combined.close()


if __name__ == "__main__":
    for number in (1,2,3):
        annotated(number)
    extend_trajectories()
