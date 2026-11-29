"""Собирает PDF-отчёт для эксперта: reports/avito_report.pdf.

Берёт числа из reports/*.txt и runs/*/report.json, строит графики matplotlib.
"""
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from reportlab.lib import colors  # noqa: E402
from reportlab.lib.enums import TA_LEFT  # noqa: E402
from reportlab.lib.pagesizes import A4  # noqa: E402
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet  # noqa: E402
from reportlab.lib.units import cm  # noqa: E402
from reportlab.pdfbase import pdfmetrics  # noqa: E402
from reportlab.pdfbase.ttfonts import TTFont  # noqa: E402
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle, Preformatted  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
REP = ROOT / "reports"
RUNS = ROOT / "runs"
FIG = REP / "fig"
FIG.mkdir(parents=True, exist_ok=True)

pdfmetrics.registerFont(TTFont("Arial", "C:/Windows/Fonts/arial.ttf"))
pdfmetrics.registerFont(TTFont("Arial-Bold", "C:/Windows/Fonts/arialbd.ttf"))
pdfmetrics.registerFont(TTFont("Consolas", "C:/Windows/Fonts/consola.ttf"))
ss = getSampleStyleSheet()
H1 = ParagraphStyle("h1", parent=ss["Heading1"], fontName="Arial-Bold", fontSize=16, spaceAfter=8)
H2 = ParagraphStyle("h2", parent=ss["Heading2"], fontName="Arial-Bold", fontSize=12.5, spaceBefore=10, spaceAfter=5)
P = ParagraphStyle("p", parent=ss["BodyText"], fontName="Arial", fontSize=9.5, leading=12.5, alignment=TA_LEFT)
SMALL = ParagraphStyle("s", parent=P, fontSize=8.5, leading=11)
CODE = ParagraphStyle("c", parent=P, fontName="Consolas", fontSize=7.8, leading=9.5, backColor=colors.HexColor("#f4f4f4"))


def table(rows, widths=None, head=True):
    t = Table([[Paragraph(str(c), SMALL) for c in r] for r in rows], colWidths=widths, repeatRows=1 if head else 0)
    st = [("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#bbbbbb")), ("VALIGN", (0, 0), (-1, -1), "TOP"),
          ("LEFTPADDING", (0, 0), (-1, -1), 3), ("RIGHTPADDING", (0, 0), (-1, -1), 3)]
    if head:
        st.append(("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8eef7")))
    t.setStyle(TableStyle(st))
    return t


def bullets(items):
    return [Paragraph("• " + x, P) for x in items]


def run(name):
    f = RUNS / name / "report.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None


def fig_ctr_by_pos():
    txt = (REP / "eda.txt").read_text(encoding="utf-8")
    pts = [(int(a), float(b)) for a, b in re.findall(r"pos\s+(\d+): ctr=([\d.]+)", txt)]
    fig, ax = plt.subplots(figsize=(7, 2.6))
    ax.plot([p for p, _ in pts], [c for _, c in pts], marker="o", ms=3, color="#2a6fdb")
    ax.axhline(0.0158, color="#d9480f", ls="--", lw=1, label="pos rate в val (случайный порядок) = 0.0158")
    ax.set_xlabel("исходная позиция в ленте (bucket 10), train")
    ax.set_ylabel("доля target=1")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    p = FIG / "ctr_by_pos.png"
    fig.savefig(p, dpi=160)
    plt.close(fig)
    return p


def fig_single_feats():
    rows = []
    for line in (REP / "single_feat_val.txt").read_text(encoding="utf-8").splitlines():
        m = re.match(r"\s*(\S+) ([\d.]+) ([+-])", line)
        if m:
            rows.append((m.group(1), float(m.group(2)), m.group(3)))
    rows = [r for r in rows if not r[0].endswith(("_rk", "_dm"))][:22][::-1]
    fig, ax = plt.subplots(figsize=(7, 4.4))
    ax.barh([f"{n} ({s})" for n, _, s in rows], [v for _, v, _ in rows], color="#2a6fdb")
    ax.axvline(0.2904, color="#d9480f", ls="--", lw=1, label="случайный порядок 0.290")
    ax.set_xlim(0.18, max(v for _, v, _ in rows) + 0.01)
    ax.set_xlabel("NDCG на val, если ранжировать только по признаку (знак в скобках)")
    ax.tick_params(axis="y", labelsize=7.5)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    p = FIG / "single_feats.png"
    fig.savefig(p, dpi=160)
    plt.close(fig)
    return p


def fig_importance(name):
    r = run(name)
    if not r:
        return None
    imp = r["importance_gain_top"][:22][::-1]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.barh([n for n, _ in imp], [g for _, g in imp], color="#2a6fdb")
    ax.set_xlabel(f"gain importance, модель {name}")
    ax.tick_params(axis="y", labelsize=7.5)
    fig.tight_layout()
    p = FIG / f"imp_{name}.png"
    fig.savefig(p, dpi=160)
    plt.close(fig)
    return p


if __name__ == "__main__":
    import sys

    sys.path.insert(0, str(Path(__file__).parent))
    from pdf_content import build  # содержание отчёта — отдельным файлом

    doc = SimpleDocTemplate(str(REP / "avito_report.pdf"), pagesize=A4, leftMargin=1.6 * cm, rightMargin=1.6 * cm,
                            topMargin=1.4 * cm, bottomMargin=1.4 * cm, title="Avito ranking: EDA и бейзлайн")
    story = build(dict(H1=H1, H2=H2, P=P, SMALL=SMALL, CODE=CODE, table=table, bullets=bullets, run=run,
                       fig_ctr_by_pos=fig_ctr_by_pos, fig_single_feats=fig_single_feats, fig_importance=fig_importance,
                       Image=Image, Spacer=Spacer, PageBreak=PageBreak, Paragraph=Paragraph, Preformatted=Preformatted, cm=cm))
    doc.build(story)
    print("ok", REP / "avito_report.pdf")
