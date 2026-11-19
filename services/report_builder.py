"""
PDF report generation (ReportLab + matplotlib chart), isolated from the WS/
MJPEG camera pipelines. build_report_sync() and build_session_report_sync()
are pure sync functions — both are called via loop.run_in_executor() from
routers/reports.py so neither ever blocks the asyncio event loop used by
streaming routes.
"""
import os
import io
import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from fastapi import HTTPException

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    Image as RLImage, HRFlowable,
)

from exercises.registry import display_name, exercise_key
from config import (
    PDF_NAVY, PDF_GREY_BORDER, PDF_GREY_BG, PDF_GREY_TEXT,
    PDF_ROW_ALT, PDF_BODY_TEXT,
)
from database import get_db
from models import Patient, SessionModel, Report
from game.registry import get_game
import threading
from services.timeutil import to_local, utc_now
from services.helpers import (
    calculate_recovery_score, calculate_improvement, split_sessions,
    is_game_session, game_steps, game_left_steps, game_right_steps, game_final_score,
    game_id_of, is_balloon_session, balloon_stats,
)


# Time zone of the person who asked for the report (set per call; each report runs in its own
# executor thread). Session times are stored in UTC and printed in this zone.
_ZONE = threading.local()


def _loc(dt):
    return to_local(dt, getattr(_ZONE, "zone", None)) if dt is not None else dt


def _now_local():
    return to_local(utc_now(), getattr(_ZONE, "zone", None))


def game_label(game_id: str | None) -> str:
    """Friendly display name for a game_id (game/registry.py), falling back
    to the raw id if it's ever missing from the registry."""
    if not game_id:
        return "Game"
    entry = get_game(game_id)
    return entry["label"] if entry else game_id


def _make_progress_chart(sessions: list) -> io.BytesIO:
    plot_sessions = sessions[-10:]
    idx   = list(range(1, len(plot_sessions) + 1))
    acc   = [s.accuracy_percentage for s in plot_sessions]
    rom   = [s.average_rom for s in plot_sessions]
    dates = [_loc(s.start_time).strftime("%m/%d") for s in plot_sessions]

    fig, ax1 = plt.subplots(figsize=(6.5, 2.3), dpi=150)
    fig.patch.set_facecolor("white")
    ax1.set_facecolor("white")

    ax1.plot(idx, acc, color="#1B2A4A", linewidth=2, marker="o",
              markersize=4, label="Accuracy %")
    ax2 = ax1.twinx()
    ax2.plot(idx, rom, color="#8B93A1", linewidth=1.6, linestyle="--",
              marker="s", markersize=3.5, label="ROM °")

    ax1.set_xticks(idx)
    ax1.set_xticklabels(dates, fontsize=7, color="#5A6472")
    ax1.tick_params(axis="y", labelsize=7, colors="#5A6472")
    ax2.tick_params(axis="y", labelsize=7, colors="#5A6472")
    ax1.set_ylim(0, 100)

    for spine in ("top",):
        ax1.spines[spine].set_visible(False)
        ax2.spines[spine].set_visible(False)
    ax1.spines["left"].set_color("#B7BEC9")
    ax1.spines["bottom"].set_color("#B7BEC9")
    ax2.spines["right"].set_color("#B7BEC9")
    ax1.grid(axis="y", color="#EEF1F5", linewidth=1)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=7,
               frameon=False, ncol=2, bbox_to_anchor=(0, 1.22))

    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor="white")
    plt.close(fig)
    buf.seek(0)
    return buf


def _build_recommendations(sessions, avg_acc, avg_rom, rec_score, improvement) -> list:
    """
    Rule-based (non-AI) recommendation engine. Looks at every metric already
    stored per session — not just accuracy/ROM — and returns a short,
    priority-ordered list: real problems first, general coaching next,
    positive reinforcement last. Capped so the PDF section stays readable
    instead of dumping every possible sentence.
    """
    n = len(sessions)

    def _avg(attr):
        return sum((getattr(s, attr) or 0) for s in sessions) / n

    avg_stability = _avg("stability_score")
    # Balance only exists for exercises that see the whole body; hand grip / finger sessions
    # store 0 for it, so average over the sessions that really have a value.
    _bal_vals     = [s.balance_score for s in sessions if s.balance_score]
    avg_balance   = (sum(_bal_vals) / len(_bal_vals)) if _bal_vals else None
    avg_smooth    = _avg("movement_smoothness")
    avg_fatigue   = _avg("fatigue_estimation")
    avg_incorrect = _avg("incorrect_movements")
    has_rom       = any(s.average_rom for s in sessions)   # Balance Exercise has no ROM at all

    # timed sessions have no rep target (total_reps 0): only sessions that had one count here
    total_reps_target = sum(s.total_reps or 0 for s in sessions if s.total_reps)
    total_reps_done   = sum(s.completed_reps or 0 for s in sessions if s.total_reps)
    rep_completion = (total_reps_done / total_reps_target * 100) if total_reps_target else 100

    # `sessions` is already ordered oldest -> newest by the caller's query,
    # so consecutive differences give real day-gaps between visits.
    gaps = [
        (sessions[i + 1].start_time - sessions[i].start_time).days
        for i in range(len(sessions) - 1)
    ]
    avg_gap_days = (sum(gaps) / len(gaps)) if gaps else None

    priority, general, positive = [], [], []

    # --- Priority: needs attention now ---
    if avg_acc < 60:
        priority.append("Accuracy is below target — slow down repetitions and prioritize correct form over speed.")
    if has_rom and avg_rom < 50:
        priority.append("Range of motion is limited — add gentle stretching/mobility work before each session.")
    if avg_fatigue > 60:
        priority.append("Fatigue levels are running high during sessions — consider shorter sets with more rest between reps.")
    if avg_incorrect > 3:
        priority.append(f"An average of {avg_incorrect:.1f} incorrect movements per session were recorded — review technique with the therapist.")
    if avg_balance is not None and avg_balance < 50:
        priority.append("Balance scores are low — incorporate dedicated balance/stability drills.")
    if improvement < -5:
        priority.append(f"Performance has dipped ({improvement:+.1f}%) compared to earlier sessions — worth discussing with the therapist.")

    # --- General: moderate areas still worth coaching ---
    if 60 <= avg_acc < 75:
        general.append("Accuracy is moderate — continued focus on controlled movement should improve this further.")
    if has_rom and 50 <= avg_rom < 65:
        general.append("Range of motion is improving but still limited — keep up mobility exercises.")
    if avg_smooth < 60:
        general.append("Movement smoothness could improve — practicing at a slower, steadier pace may help.")
    if 50 <= avg_stability < 65:
        general.append("Stability is improving but still developing — focus on keeping the body / hand steady during each rep.")
    if rep_completion < 80:
        general.append(f"Only {rep_completion:.0f}% of prescribed reps were completed on average — encourage finishing full sets where possible.")
    if avg_gap_days is not None and avg_gap_days > 5:
        general.append(f"Sessions are averaging {avg_gap_days:.1f} days apart — more frequent sessions (2–3x/week) would support faster recovery.")
    if n < 5:
        general.append("Still early in the program — consistent practice over at least 10 sessions is recommended before re-evaluation.")

    # --- Positive reinforcement ---
    if avg_acc >= 85 and avg_rom >= 80:
        positive.append("Excellent progress on both accuracy and range of motion — consider introducing more advanced functional exercises.")
    elif avg_acc >= 75 and avg_rom >= 70:
        positive.append("Good overall progress — maintain the current routine and gradually increase intensity.")
    if improvement > 15:
        positive.append(f"Strong improvement trend ({improvement:+.1f}%) since the first session — keep up the momentum.")

    # Priority issues surface first, then coaching notes, then encouragement.
    # Capped at 6 so the section stays focused rather than an unfocused wall
    # of every possible sentence.
    recs = priority + general + positive
    if not recs:
        recs = ["Continue current therapy plan.", "Regular monitoring is recommended."]
    return recs[:6]


def _pdf_style_kit(doc_width: float) -> dict:
    """Paragraph styles + layout helpers (section headers, metric boxes,
    striped data tables) shared by every report flavour — period report and
    single-session report alike — so the look stays identical no matter
    which build_*_sync function produced the PDF. Helvetica family only,
    navy/grey/white palette (see config.py PDF_* constants)."""
    styles = {
        "title": ParagraphStyle(
            "PDFTitle", fontName="Helvetica-Bold", fontSize=19,
            textColor=PDF_NAVY, alignment=TA_CENTER, leading=22,
        ),
        "subtitle": ParagraphStyle(
            "PDFSubtitle", fontName="Helvetica", fontSize=9,
            textColor=PDF_GREY_TEXT, alignment=TA_CENTER, spaceAfter=4,
        ),
        "section_title": ParagraphStyle(
            "SectionTitle", fontName="Helvetica-Bold", fontSize=11,
            textColor=PDF_NAVY, leading=14,
        ),
        "info_label": ParagraphStyle(
            "InfoLabel", fontName="Helvetica-Bold", fontSize=9,
            textColor=PDF_NAVY, leading=13,
        ),
        "info_value": ParagraphStyle(
            "InfoValue", fontName="Helvetica", fontSize=9,
            textColor=PDF_BODY_TEXT, leading=13,
        ),
        "body": ParagraphStyle(
            "Body", fontName="Helvetica", fontSize=9.5,
            textColor=PDF_BODY_TEXT, leading=15,
        ),
        "metric_label": ParagraphStyle(
            "MetricLabel", fontName="Helvetica", fontSize=7.5,
            textColor=PDF_GREY_TEXT, leading=10,
        ),
        "metric_value": ParagraphStyle(
            "MetricValue", fontName="Helvetica-Bold", fontSize=16,
            textColor=PDF_NAVY, leading=19, spaceBefore=2,
        ),
        "table_header": ParagraphStyle(
            "TableHeader", fontName="Helvetica-Bold", fontSize=8.5,
            textColor=colors.white, alignment=TA_CENTER,
        ),
        "table_cell": ParagraphStyle(
            "TableCell", fontName="Helvetica", fontSize=8.5,
            textColor=PDF_BODY_TEXT, alignment=TA_CENTER,
        ),
    }

    def section_header(text):
        """Light-grey banded section header — the only place grey fill is used."""
        tbl = Table([[Paragraph(text, styles["section_title"])]], colWidths=[doc_width])
        tbl.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), PDF_GREY_BG),
            ("LEFTPADDING", (0, 0), (-1, -1), 10),
            ("RIGHTPADDING", (0, 0), (-1, -1), 10),
            ("TOPPADDING", (0, 0), (-1, -1), 7),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
            ("LINEBELOW", (0, 0), (-1, -1), 0.75, PDF_GREY_BORDER),
        ]))
        return tbl

    def metric_box(label, value, width):
        """Bordered white box for a single summary metric."""
        inner = Table(
            [[Paragraph(label.upper(), styles["metric_label"])],
             [Paragraph(str(value), styles["metric_value"])]],
            colWidths=[width],
        )
        inner.setStyle(TableStyle([
            ("BOX", (0, 0), (-1, -1), 0.75, PDF_GREY_BORDER),
            ("BACKGROUND", (0, 0), (-1, -1), colors.white),
            ("TOPPADDING", (0, 0), (-1, -1), 9),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 9),
            ("LEFTPADDING", (0, 0), (-1, -1), 12),
            ("RIGHTPADDING", (0, 0), (-1, -1), 12),
        ]))
        return inner

    def metric_row(items, gap=8):
        """Lay N metric boxes side by side with an even gap between them."""
        n_items = len(items)
        box_w   = (doc_width - gap * (n_items - 1)) / n_items
        boxes   = [metric_box(l, v, box_w) for l, v in items]
        row = Table([boxes], colWidths=[box_w] * n_items)
        row.setStyle(TableStyle([
            ("LEFTPADDING", (0, 0), (-1, -1), 0),
            ("RIGHTPADDING", (0, 0), (-2, -1), gap),
            ("RIGHTPADDING", (-1, 0), (-1, -1), 0),
            ("TOPPADDING", (0, 0), (-1, -1), 0),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ]))
        return row

    def data_table(header, rows, col_weights):
        """Striped table (navy header, alternating row fill) — used for
        session history, rep breakdowns, and joint-angle summaries."""
        col_w = [doc_width * w for w in col_weights]
        data = [[Paragraph(h, styles["table_header"]) for h in header]] + rows
        tbl = Table(data, colWidths=col_w, repeatRows=1)
        style_cmds = [
            ("BACKGROUND", (0, 0), (-1, 0), PDF_NAVY),
            ("TOPPADDING", (0, 0), (-1, -1), 6),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ("GRID", (0, 0), (-1, -1), 0.5, PDF_GREY_BORDER),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ]
        for i in range(1, len(data)):
            bg = colors.white if i % 2 == 1 else PDF_ROW_ALT
            style_cmds.append(("BACKGROUND", (0, i), (-1, i), bg))
        tbl.setStyle(TableStyle(style_cmds))
        return tbl

    styles["section_header"] = section_header
    styles["metric_row"]     = metric_row
    styles["data_table"]     = data_table
    return styles


def _patient_info_block(p: Patient, st: dict, doc_width: float) -> list:
    """Two-column patient info grid + rule, identical across every report."""
    label_w = 72
    info_rows = [
        [Paragraph("Patient", st["info_label"]),     Paragraph(p.name, st["info_value"]),
         Paragraph("Patient ID", st["info_label"]),   Paragraph(p.id, st["info_value"])],
        [Paragraph("Age / Gender", st["info_label"]), Paragraph(f"{p.age} yrs · {p.gender}", st["info_value"]),
         Paragraph("Therapist", st["info_label"]),     Paragraph(p.therapist_name or "—", st["info_value"])],
        [Paragraph("Diagnosis", st["info_label"]),     Paragraph(p.diagnosis or "—", st["info_value"]),
         Paragraph("Affected Area", st["info_label"]), Paragraph(p.affected_body_part or "—", st["info_value"])],
    ]
    info_tbl = Table(
        info_rows,
        colWidths=[label_w, doc_width / 2 - label_w, label_w + 10, doc_width / 2 - label_w - 10],
    )
    info_tbl.setStyle(TableStyle([
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LEFTPADDING", (0, 0), (-1, -1), 0),
    ]))
    return [
        info_tbl,
        HRFlowable(width="100%", thickness=0.75, color=PDF_GREY_BORDER, spaceBefore=6, spaceAfter=22),
    ]


def _footer_block(st: dict) -> list:
    return [
        Spacer(1, 22),
        HRFlowable(width="100%", thickness=0.75, color=PDF_GREY_BORDER, spaceAfter=14),
        Paragraph(f"Generated: {_now_local().strftime('%Y-%m-%d %H:%M')}", st["body"]),
        Spacer(1, 26),
        Paragraph("Therapist Signature: _________________________", st["body"]),
        Spacer(1, 10),
        Paragraph("Date: _________________________", st["body"]),
    ]


# ── Balloon Pop sections ─────────────────────────────────────────────────
# Balloon Pop is a shoulder-rehab game (reps / angles), so it gets its own
# report sections instead of the Rehab Runner "steps / score / lives" ones.
_FINISH_LABEL = {"target": "Target reached", "time": "Time up", "manual": "Stopped early"}
_B_ARM     = {"left": "Left", "right": "Right"}
_B_PLANE   = {"abd": "Abduction", "flex": "Flexion"}
def _make_balloon_chart(sessions: list):
    """Pop rate (%) and average pop time (s) over the last 10 Balloon Pop
    sessions. Returns None when there is nothing worth plotting (fewer than 2
    sessions, or no session with miss data so pop rate is unknown)."""
    plot = sessions[-10:]
    if len(plot) < 2:
        return None
    nan = float("nan")
    rates, times = [], []
    for s in plot:
        b = balloon_stats(s)
        judged = b["reps"] + (b["misses"] or 0)
        rates.append(b["reps"] / judged * 100 if b["misses"] is not None and judged else nan)
        times.append(b["avg_time_to_pop"] if b["reps"] else nan)
    if all(r != r for r in rates):             # NaN != NaN -> no pop rate anywhere
        return None
    idx   = list(range(1, len(plot) + 1))
    dates = [_loc(s.start_time).strftime("%m/%d") for s in plot]

    fig, ax1 = plt.subplots(figsize=(6.5, 2.3), dpi=150)
    fig.patch.set_facecolor("white")
    ax1.set_facecolor("white")
    ax1.plot(idx, rates, color="#1B2A4A", linewidth=2, marker="o", markersize=4, label="Pop rate %")
    ax2 = ax1.twinx()
    ax2.plot(idx, times, color="#8B93A1", linewidth=1.6, linestyle="--", marker="s",
             markersize=3.5, label="Avg pop time (s)")

    ax1.set_xticks(idx)
    ax1.set_xticklabels(dates, fontsize=7, color="#5A6472")
    ax1.tick_params(axis="y", labelsize=7, colors="#5A6472")
    ax2.tick_params(axis="y", labelsize=7, colors="#5A6472")
    ax1.set_ylim(0, 100)
    ax2.set_ylim(bottom=0)
    for ax in (ax1, ax2):
        ax.spines["top"].set_visible(False)
    ax1.spines["left"].set_color("#B7BEC9")
    ax1.spines["bottom"].set_color("#B7BEC9")
    ax2.spines["right"].set_color("#B7BEC9")
    ax1.grid(axis="y", color="#EEF1F5", linewidth=1)

    l1, n1 = ax1.get_legend_handles_labels()
    l2, n2 = ax2.get_legend_handles_labels()
    ax1.legend(l1 + l2, n1 + n2, loc="upper left", fontsize=7, frameon=False, ncol=2,
               bbox_to_anchor=(0, 1.22))
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor="white")
    plt.close(fig)
    buf.seek(0)
    return buf


_B_LEVEL   = {0: "Low", 1: "Mid", 2: "High"}
_B_ARMCFG  = {"left": "Left arm", "right": "Right arm", "both_alt": "Both (alternate)"}
_B_MODECFG = {"abd": "Abduction (side)", "flex": "Flexion (forward)", "mixed": "Mixed"}
_B_ORDER   = {0: "Random", 1: "Low to high", 2: "High to low"}
_B_EVENT_ROWS_MAX = 100


def _fmt_deg(v) -> str:
    return f"{float(v):.1f}°" if v not in (None, "") else "—"


def _balloon_period_blocks(sessions: list, st: dict, doc_width: float = None) -> list:
    """Summary + progress chart + history table for every Balloon Pop session
    in a period report."""
    if not sessions:
        return []
    pairs = [(s, balloon_stats(s)) for s in sessions]
    reps = sum(b["reps"] for _, b in pairs)
    known = [(s, b) for s, b in pairs if b["misses"] is not None]
    misses = sum(b["misses"] for _, b in known)
    judged = sum(b["reps"] + b["misses"] for _, b in known)
    pop_rate = f"{sum(b['reps'] for _, b in known) / judged * 100:.1f}%" if judged else "—"
    avg_pop = (sum(b["avg_time_to_pop"] * b["reps"] for _, b in pairs) / reps) if reps else 0.0
    max_elev = max((b["max_elevation"] for _, b in pairs), default=0.0)
    targets_met = sum(1 for s, _ in pairs if (s.session_data or {}).get("finish_reason") == "target")

    story = [
        st["section_header"]("Balloon Pop Summary"),
        Spacer(1, 12),
        st["metric_row"]([
            ("Balloon Sessions", str(len(pairs))),
            ("Balloons Popped",  str(reps)),
            ("Targets Met",      f"{targets_met}/{len(pairs)}"),
        ]),
        Spacer(1, 8),
        st["metric_row"]([
            ("Missed",        str(misses) if known else "—"),
            ("Pop Rate",      pop_rate),
            ("Avg Pop Time",  f"{avg_pop:.1f}s" if reps else "—"),
        ]),
        Spacer(1, 8),
        st["metric_row"]([
            ("Max Elevation",      _fmt_deg(max_elev) if reps else "—"),
            ("Left / Right Pops",  f"{sum(b['left_reps'] for _, b in pairs)} / {sum(b['right_reps'] for _, b in pairs)}"),
            ("Trunk Lean Events",  str(sum(b["lean_events"] for _, b in pairs))),
        ]),
        Spacer(1, 10),
    ]
    if len(known) < len(pairs):
        story += [
            Paragraph("Note: sessions saved before this update have no miss data; "
                      "missed / pop-rate figures cover the sessions that do.", st["body"]),
            Spacer(1, 6),
        ]
    story.append(Spacer(1, 12))

    chart_buf = _make_balloon_chart(sessions) if doc_width else None
    if chart_buf is not None:
        story += [
            st["section_header"]("Balloon Pop Progress"), Spacer(1, 10),
            RLImage(chart_buf, width=doc_width, height=doc_width * 0.34),
            Spacer(1, 18),
        ]

    story += [st["section_header"]("Balloon Pop History (Last 10)"), Spacer(1, 10)]
    rows = []
    for s, b in pairs[-10:]:
        sd = s.session_data or {}
        target = b["target_reps"]
        reason = sd.get("finish_reason") or "—"
        rows.append([
            Paragraph(s.id[:8], st["table_cell"]),
            Paragraph(_loc(s.start_time).strftime("%Y-%m-%d"), st["table_cell"]),
            Paragraph(f"{b['reps']}/{target}" if target else str(b["reps"]), st["table_cell"]),
            Paragraph(str(b["misses"]) if b["misses"] is not None else "—", st["table_cell"]),
            Paragraph(f"{b['avg_time_to_pop']:.1f}s" if b["reps"] else "—", st["table_cell"]),
            Paragraph(_fmt_deg(b["max_elevation"]) if b["reps"] else "—", st["table_cell"]),
            Paragraph(f"{b['left_reps']} / {b['right_reps']}", st["table_cell"]),
            Paragraph(str(b["lean_events"]), st["table_cell"]),
            Paragraph(f"{s.duration_seconds}s" if s.duration_seconds else "—", st["table_cell"]),
            Paragraph(_FINISH_LABEL.get(reason, reason), st["table_cell"]),
        ])
    story += [
        st["data_table"](
            ["Session", "Date", "Popped", "Missed", "Avg Pop", "Max Elev.", "L / R", "Lean", "Duration", "Result"],
            rows,
            [0.10, 0.11, 0.10, 0.08, 0.09, 0.11, 0.09, 0.07, 0.10, 0.15],
        ),
        Spacer(1, 24),
    ]
    return story


def _balloon_session_blocks(s: SessionModel, st: dict) -> list:
    """Full detail for one Balloon Pop round: overview, per-plane and per-arm
    results, calibration, the settings used, and every balloon popped."""
    sd = s.session_data or {}
    b = balloon_stats(s)
    cfg = b["settings"]
    reason = sd.get("finish_reason") or "—"
    target = b["target_reps"]
    judged = (b["reps"] + b["misses"]) if b["misses"] is not None else 0
    pop_rate = f"{b['reps'] / judged * 100:.1f}%" if judged else "—"

    story = [
        st["metric_row"]([
            ("Game",     "Balloon Pop"),
            ("Duration", f"{s.duration_seconds}s" if s.duration_seconds else "—"),
            ("Result",   _FINISH_LABEL.get(reason, reason)),
        ]),
        Spacer(1, 8),
        st["metric_row"]([
            ("Balloons Popped", f"{b['reps']}/{target}" if target else str(b["reps"])),
            ("Missed",          str(b["misses"]) if b["misses"] is not None else "—"),
            ("Pop Rate",        pop_rate),
        ]),
        Spacer(1, 8),
        st["metric_row"]([
            ("Avg Time to Pop",    f"{b['avg_time_to_pop']:.1f}s" if b["reps"] else "—"),
            ("Max Elevation",      _fmt_deg(b["max_elevation"]) if b["reps"] else "—"),
            ("Trunk Lean Events",  str(b["lean_events"])),
        ]),
        Spacer(1, 8),
        st["metric_row"]([
            ("Arm",        _B_ARMCFG.get(cfg.get("arm"), "—")),
            ("Movement",   _B_MODECFG.get(cfg.get("mode"), "—")),
            ("Left / Right Pops", f"{b['left_reps']} / {b['right_reps']}"),
        ]),
        Spacer(1, 22),
    ]
    if not b["complete"]:
        story += [
            Paragraph("Note: this session was saved before miss / calibration / settings data was recorded; "
                      "figures shown are rebuilt from the per-balloon log.", st["body"]),
            Spacer(1, 14),
        ]

    # Per movement plane
    rows = []
    for p in ("abd", "flex"):
        v = b["by_plane"].get(p) or {}
        if v.get("reps", 0) > 0:
            rows.append([
                Paragraph(_B_PLANE[p], st["table_cell"]),
                Paragraph(str(v.get("reps", 0)), st["table_cell"]),
                Paragraph(_fmt_deg(v.get("peak")), st["table_cell"]),
            ])
    if rows:
        story += [
            st["section_header"]("Results by Movement"), Spacer(1, 10),
            st["data_table"](["Movement", "Balloons Popped", "Peak Angle"], rows, [0.40, 0.30, 0.30]),
            Spacer(1, 22),
        ]

    # Per arm + plane, with the calibrated maximum
    keys = list(dict.fromkeys(list(b["by_arm_plane"].keys()) + list(b["calibration"].keys())))
    rows = []
    for k in keys:
        side, _, plane = k.partition("_")
        v = b["by_arm_plane"].get(k) or {}
        cal = v.get("calibrated_max") if v.get("calibrated_max") is not None else b["calibration"].get(k)
        peak = v.get("peak")
        pct = f"{peak / cal * 100:.0f}%" if (cal and peak) else "—"
        rows.append([
            Paragraph(f"{_B_ARM.get(side, side)} · {_B_PLANE.get(plane, plane)}", st["table_cell"]),
            Paragraph(str(v.get("reps", 0)), st["table_cell"]),
            Paragraph(_fmt_deg(peak) if peak else "—", st["table_cell"]),
            Paragraph(_fmt_deg(cal) if cal else "—", st["table_cell"]),
            Paragraph(pct, st["table_cell"]),
        ])
    if rows:
        story += [
            st["section_header"]("Arm & Calibration"), Spacer(1, 10),
            st["data_table"](["Arm · Movement", "Popped", "Peak Angle", "Calibrated Max", "% of Max Reached"],
                             rows, [0.28, 0.14, 0.18, 0.20, 0.20]),
            Spacer(1, 22),
        ]

    # Settings used for this round
    if cfg:
        def _row(label, value):
            return [Paragraph(label, st["table_cell"]), Paragraph(str(value), st["table_cell"])]
        lean = cfg.get("lean")
        rows = [
            _row("Balloon heights (low / mid / high, % of max)",
                 f"{cfg.get('lvl_low', '—')} / {cfg.get('lvl_mid', '—')} / {cfg.get('lvl_high', '—')}"),
            _row("Height order", _B_ORDER.get(cfg.get("order"), "—")),
            _row("Balloon size", f"{cfg.get('size', '—')}%"),
            _row("Distance from shoulder", f"{cfg.get('reach', '—')}%"),
            _row("Touch time needed to pop", f"{cfg.get('dwell', '—')} ms"),
            _row("Time before a balloon counts as missed", f"{cfg.get('timeout', '—')} s"),
            _row("Angle tolerance below target", f"{cfg.get('gate', '—')}°"),
            _row("Trunk lean limit", "Off" if lean == 0 else f"{lean}°" if lean is not None else "—"),
        ]
        story += [
            st["section_header"]("Settings Used"), Spacer(1, 10),
            st["data_table"](["Setting", "Value"], rows, [0.65, 0.35]),
            Spacer(1, 22),
        ]

    # Every balloon, popped AND missed, in the order they appeared
    log = [dict(e, _result="Popped") for e in b["events"]] + \
          [dict(m, _result="Missed") for m in (b.get("miss_log") or [])]
    if log:
        if all(x.get("n") is not None for x in log):
            log.sort(key=lambda x: x["n"])
        rows, bad_rows = [], []
        for i, e in enumerate(log[:_B_EVENT_ROWS_MAX], start=1):
            if e["_result"] == "Missed":
                bad_rows.append(i)
            rows.append([
                Paragraph(str(i), st["table_cell"]),
                Paragraph(_B_ARM.get(e.get("side"), "—"), st["table_cell"]),
                Paragraph(_B_PLANE.get(e.get("plane"), "—"), st["table_cell"]),
                Paragraph(_B_LEVEL.get(e.get("level"), "—"), st["table_cell"]),
                Paragraph(_fmt_deg(e.get("target")), st["table_cell"]),
                Paragraph(_fmt_deg(e.get("peak")), st["table_cell"]),
                Paragraph(f"{e.get('time_to_pop', 0):.1f}s", st["table_cell"]),
                Paragraph(str(e.get("lean_events", 0)), st["table_cell"]),
                Paragraph(e["_result"] if e["_result"] == "Popped" else "<b>Missed</b>", st["table_cell"]),
            ])
        tbl = st["data_table"](
            ["#", "Arm", "Movement", "Height", "Target", "Peak Reached", "Time", "Lean", "Result"],
            rows, [0.06, 0.10, 0.15, 0.10, 0.12, 0.15, 0.10, 0.08, 0.14])
        tbl.setStyle(TableStyle([("BACKGROUND", (0, i), (-1, i), colors.HexColor("#FBE9E7")) for i in bad_rows]))
        story += [
            st["section_header"]("Balloon-by-Balloon Log"), Spacer(1, 8),
            Paragraph("Peak Reached = highest arm angle in that balloon; Target = angle needed to pop it. "
                      "Missed balloons (red) show how far the arm got before time ran out.", st["body"]),
            Spacer(1, 8), tbl,
        ]
        if len(log) > _B_EVENT_ROWS_MAX:
            story += [Spacer(1, 6),
                      Paragraph(f"Showing the first {_B_EVENT_ROWS_MAX} of {len(log)} balloons.", st["body"])]
        story.append(Spacer(1, 22))
    return story


# ── Rehab Runner: one row per movement ───────────────────────────────────
_RUNNER_MOVES = {"STEP_L": "Step · Left foot", "STEP_R": "Step · Right foot", "CROUCH": "Crouch",
                 "LEFT": "Side move · Left", "RIGHT": "Side move · Right"}
_RUNNER_ROWS_MAX = 100


def _clock(sec) -> str:
    sec = int(round(sec or 0))
    return f"{sec // 60:02d}:{sec % 60:02d}"


def _plan_blocks(plan, st: dict) -> list:
    """Planned vs done for one session: the time that was set, the time done, how it ended,
    the target and when it was met, and the pace. Sessions saved before this was recorded
    have no plan and get nothing."""
    if not isinstance(plan, dict) or plan.get("done_seconds") is None:
        return []
    ended = {"time": "Time up", "target": "Target reached", "manual": "Stopped early"}.get(plan.get("ended_by"), "—")
    planned = plan.get("planned_seconds")
    unit = plan.get("unit") or "reps"
    if plan.get("target"):
        tgt = f"{plan.get('count', 0)} / {plan['target']} {unit}"
        met = ("Yes" + (f" (at {_clock(plan['target_met_at_s'])})" if plan.get("target_met_at_s") is not None else "")
               if plan.get("target_met") else "No")
    else:
        tgt, met = f"{plan.get('count', 0)} {unit}", "—"
    pace = f"{plan['per_min']} {unit}/min" if plan.get("per_min") is not None and plan.get("count") else "—"
    return [
        st["metric_row"]([
            ("Time Set", _clock(planned) if planned else "No limit"),
            ("Time Done", _clock(plan["done_seconds"])),
            ("Ended", ended),
        ]),
        Spacer(1, 8),
        st["metric_row"]([
            ("Target", tgt),
            ("Target Met", met),
            ("Pace", pace),
        ]),
        Spacer(1, 8),
    ]


def _runner_movement_blocks(sd: dict, st: dict) -> list:
    """Every step / crouch / side move of a Rehab Runner round with the joint angles of
    that movement. Sessions saved before this data was recorded have no leg/knee values, so
    the table is skipped for them rather than filled with dashes."""
    events = [e for e in (sd.get("events") or []) if e.get("type") in _RUNNER_MOVES]
    if not any(("leg_peak" in e) or ("bend" in e) for e in events):
        return []

    def deg(v):
        return f"{v:.0f}°" if v is not None else "—"

    rows = []
    for i, e in enumerate(events[:_RUNNER_ROWS_MAX], start=1):
        t = e.get("type")
        rows.append([
            Paragraph(str(i), st["table_cell"]),
            Paragraph(_RUNNER_MOVES[t], st["table_cell"]),
            Paragraph(deg(e.get("leg_peak")) if t.startswith("STEP") else "—", st["table_cell"]),
            Paragraph(deg(e.get("knee_bend") if t.startswith("STEP") else e.get("bend")), st["table_cell"]),
            Paragraph(f"{e['drop'] * 100:.0f}%" if t == "CROUCH" and e.get("drop") is not None else "—", st["table_cell"]),
            Paragraph(f"{e['speed_peak']:.1f}" if e.get("speed_peak") is not None else "—", st["table_cell"]),
            Paragraph(f"{e['duration']:.1f}s" if e.get("duration") else "—", st["table_cell"]),
        ])
    out = [
        st["section_header"]("Movement Log"), Spacer(1, 8),
        Paragraph("Leg angle = highest angle the leg lifted away from straight down. "
                  "Knee bend = degrees the knee bent from standing. "
                  "Hip drop = how far the hips lowered, as % of torso length. "
                  "Speed in torso-lengths per second.", st["body"]),
        Spacer(1, 8),
        st["data_table"](["#", "Movement", "Leg angle", "Knee bend", "Hip drop", "Speed", "Time"],
                         rows, [0.07, 0.27, 0.14, 0.14, 0.12, 0.12, 0.14]),
    ]
    if len(events) > _RUNNER_ROWS_MAX:
        out += [Spacer(1, 6), Paragraph(f"Showing the first {_RUNNER_ROWS_MAX} of {len(events)} movements.", st["body"])]
    out.append(Spacer(1, 22))
    return out


def build_report_sync(
    patient_id: str,
    report_type: str,
    range_start: datetime.datetime | None = None,
    range_end: datetime.datetime | None = None,
    exercise_type: str | None = None,
    game_id: str | None = None,
    zone=None,
) -> str:
    """Pure sync function — safe to run in executor alongside async WS loop.

    report_type controls which sessions are included:
      - "weekly"  -> sessions from the last 7 days
      - "monthly" -> sessions from the last 30 days
      - "custom"  -> sessions between range_start and range_end (inclusive)
      - anything else (e.g. "history") -> all sessions

    exercise_type / game_id (optional, mutually exclusive — pass at most
    one) narrow that same period down to a single exercise or a single
    game, so a therapist can pull e.g. "last 30 days of Shoulder Flexion"
    or "full history of Rehab Runner" instead of every session mixed
    together.
    """
    _ZONE.zone = zone
    with get_db() as db:
        p = db.query(Patient).filter(Patient.id == patient_id).first()
        if not p:
            raise HTTPException(404, "Patient not found")

        all_sessions = (
            db.query(SessionModel)
            .filter(SessionModel.patient_id == patient_id)
            .order_by(SessionModel.start_time)
            .all()
        )
        if not all_sessions:
            raise HTTPException(404, "No sessions found for this patient")

        now = utc_now()                    # sessions are stored in UTC
        if report_type == "weekly":
            cutoff = now - datetime.timedelta(days=7)
            sessions = [s for s in all_sessions if s.start_time >= cutoff]
            period_label = f"Weekly Report — last 7 days (as of {_now_local().strftime('%Y-%m-%d')})"
        elif report_type == "monthly":
            cutoff = now - datetime.timedelta(days=30)
            sessions = [s for s in all_sessions if s.start_time >= cutoff]
            period_label = f"Monthly Report — last 30 days (as of {_now_local().strftime('%Y-%m-%d')})"
        elif report_type == "custom":
            sessions = [
                s for s in all_sessions
                if range_start <= s.start_time <= range_end
            ]
            period_label = (
                f"Custom Report — {_loc(range_start).strftime('%Y-%m-%d')} "
                f"to {_loc(range_end).strftime('%Y-%m-%d')}"
            )
        else:
            sessions = all_sessions
            period_label = "Full History Report"

        # Narrow to a single exercise or a single game, on top of the period
        # filter above. Kept mutually exclusive: a report is either about
        # one named exercise or one named game, never both.
        if exercise_type:
            from exercises.registry import get_registry
            _want = get_registry().find(exercise_type)
            sessions = [s for s in sessions if not is_game_session(s) and (
                s.exercise_type == exercise_type or (_want is not None and
                (get_registry().find(s.exercise_type or "") or {}).get("id") == _want["id"]))]
            period_label += f"  ·  Exercise: {display_name(exercise_type)}"
        elif game_id:
            g_label = game_label(game_id)
            sessions = [s for s in sessions if is_game_session(s) and (s.session_data or {}).get("game_id") == game_id]
            period_label += f"  ·  Game: {g_label}"

        if not sessions:
            scope = f" for {display_name(exercise_type)}" if exercise_type else f" for {game_label(game_id)}" if game_id else ""
            raise HTTPException(404, f"No sessions found in the selected date range{scope}")

        # Filter slug folded into the filename too (not just the download
        # name in routers/reports.py) — otherwise a "weekly" report and a
        # "weekly · Exercise: X" report generated in the same second would
        # collide on disk and silently overwrite one another.
        scope_slug = ""
        if exercise_type:
            scope_slug = "_" + "".join(c if c.isalnum() else "_" for c in exercise_type)
        elif game_id:
            scope_slug = "_" + "".join(c if c.isalnum() else "_" for c in game_id)

        report_dir = f"reports/{patient_id}"
        os.makedirs(report_dir, exist_ok=True)
        ts       = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        filepath = os.path.join(report_dir, f"{patient_id}_{report_type}{scope_slug}_{ts}.pdf")

        # 28pt margins (~20-30px range) on every side, generous internal
        # whitespace is handled via Spacers between sections below.
        doc = SimpleDocTemplate(
            filepath, pagesize=A4,
            rightMargin=28, leftMargin=28, topMargin=28, bottomMargin=28,
        )
        st = _pdf_style_kit(doc.width)

        # Stats — exercise-quality averages exclude game sessions (Rehab
        # Runner etc. store 0 for ROM/stability by design; mixing them in
        # would understate real exercise performance). Game sessions get
        # their own summary block + table below instead.
        exercise_sessions, game_sessions = split_sessions(sessions)
        stat_sessions = exercise_sessions or sessions  # fall back if patient has only played games
        n           = len(stat_sessions)
        avg_acc     = sum(s.accuracy_percentage for s in stat_sessions) / n
        avg_rom     = sum(s.average_rom for s in stat_sessions) / n
        total_reps  = sum(s.completed_reps for s in stat_sessions)
        rec_score   = calculate_recovery_score(sessions)
        improvement = calculate_improvement(sessions)

        # Header
        story = [
            Paragraph("NovaMotion", st["title"]),
            Paragraph(period_label, st["subtitle"]),
            Spacer(1, 14),
        ]

        # Patient info — clean two-column key/value grid, no fills
        story += _patient_info_block(p, st, doc.width)

        # Summary metrics — bordered boxes. Exercise-quality numbers (accuracy / ROM /
        # recovery) only mean something for exercise sessions, so a games-only
        # report shows play totals instead of a wall of 0s.
        if exercise_sessions:
            story += [
                st["section_header"]("Summary Metrics"),
                Spacer(1, 12),
                st["metric_row"]([
                    ("Total Sessions", str(n)),
                    ("Avg Accuracy",   f"{avg_acc:.1f}%"),
                    ("Avg ROM",        f"{avg_rom:.1f}°"),
                ]),
                Spacer(1, 8),
                st["metric_row"]([
                    ("Total Reps",     str(total_reps)),
                    ("Exercises",      str(len({exercise_key(x.exercise_type) for x in exercise_sessions}))),
                    ("Improvement",    f"{improvement:+.1f}%"),
                ]),
                Spacer(1, 22),
            ]

        else:
            play_secs = sum(x.duration_seconds or 0 for x in sessions)
            story += [
                st["section_header"]("Summary Metrics"),
                Spacer(1, 12),
                st["metric_row"]([
                    ("Total Sessions",  str(len(sessions))),
                    ("Games Played",    str(len({game_id_of(x) for x in sessions}))),
                    ("Total Play Time", f"{play_secs // 60}m {play_secs % 60:02d}s"),
                ]),
                Spacer(1, 22),
            ]

        # Game session summary — only shown if this patient has any (Rehab
        # Runner etc., services/game_state.py). Steps/target completion
        # instead of ROM/reps, since those don't apply to game sessions.
        # Each game reports its own metrics: Balloon Pop gets reps/angle sections,
        # every other (step-driven) game keeps the steps/score sections.
        balloon_sessions = [x for x in game_sessions if is_balloon_session(x)]
        step_sessions    = [x for x in game_sessions if not is_balloon_session(x)]

        if step_sessions:
            total_steps = sum(game_steps(s) for s in step_sessions)
            total_left_steps = sum(game_left_steps(s) for s in step_sessions)
            total_right_steps = sum(game_right_steps(s) for s in step_sessions)
            total_score = sum(game_final_score(s) for s in step_sessions)
            targets_met = sum(1 for s in step_sessions if (s.session_data or {}).get("finish_reason") == "target")

            story += [
                st["section_header"]("Game Session Summary"),
                Spacer(1, 12),
                st["metric_row"]([
                    ("Game Sessions",  str(len(step_sessions))),
                    ("Total Steps",    str(total_steps)),
                    ("Targets Met",    f"{targets_met}/{len(step_sessions)}"),
                ]),
                Spacer(1, 8),
                st["metric_row"]([
                    ("Left Steps",     str(total_left_steps)),
                    ("Right Steps",    str(total_right_steps)),
                    ("Total Score",    str(total_score)),
                ]),
                Spacer(1, 22),
            ]

        # Progress chart (matplotlib, embedded as PNG) — exercise sessions only,
        # same reasoning as the stats above (a 0° ROM game session would show
        # as a misleading dip in the trend line). Skipped when there isn't at
        # least one real exercise session to plot (e.g. a game-only report).
        if exercise_sessions:
            chart_buf = _make_progress_chart(stat_sessions)
            story += [
                st["section_header"]("Progress Trend"),
                Spacer(1, 10),
                RLImage(chart_buf, width=doc.width, height=doc.width * 0.34),
                Spacer(1, 22),
            ]

        # Session history — alternating row colors (exercise sessions only;
        # game sessions get their own table right after this one)
        if exercise_sessions:
            story += [st["section_header"]("Session History (Last 10)"), Spacer(1, 10)]

            rows = []
            for s in exercise_sessions[-10:]:
                rows.append([
                    Paragraph(s.id[:8], st["table_cell"]),
                    Paragraph(_loc(s.start_time).strftime("%Y-%m-%d"), st["table_cell"]),
                    Paragraph(display_name(s.exercise_type), st["table_cell"]),
                    Paragraph(f"{s.accuracy_percentage:.1f}%", st["table_cell"]),
                    Paragraph(f"{s.average_rom:.1f}°", st["table_cell"]),
                    Paragraph(str(s.completed_reps), st["table_cell"]),
                    Paragraph(f"{s.stability_score:.1f}" if s.stability_score else "N/A", st["table_cell"]),
                ])

            story += [
                st["data_table"](
                    ["Session", "Date", "Exercise", "Accuracy", "ROM", "Reps", "Stability"],
                    rows,
                    [0.14, 0.16, 0.22, 0.13, 0.12, 0.10, 0.13],
                ),
                Spacer(1, 24),
            ]

        # Game session history — separate table (steps/target instead of ROM/reps)
        if step_sessions:
            story += [st["section_header"]("Game Session History (Last 10)"), Spacer(1, 10)]

            rows = []
            for s in step_sessions[-10:]:
                sd = s.session_data or {}
                target = sd.get("target_steps")
                reason = sd.get("finish_reason") or "—"
                result = {"target": "Target reached", "time": "Time up", "manual": "Stopped early"}.get(reason, reason)
                rows.append([
                    Paragraph(s.id[:8], st["table_cell"]),
                    Paragraph(_loc(s.start_time).strftime("%Y-%m-%d"), st["table_cell"]),
                    Paragraph(game_label(sd.get("game_id"))[:20], st["table_cell"]),
                    Paragraph(str(game_steps(s)), st["table_cell"]),
                    Paragraph(f"{game_left_steps(s)} / {game_right_steps(s)}", st["table_cell"]),
                    Paragraph(str(game_final_score(s)), st["table_cell"]),
                    Paragraph(str(target) if target else "—", st["table_cell"]),
                    Paragraph(f"{s.duration_seconds}s" if s.duration_seconds else "—", st["table_cell"]),
                    Paragraph(result, st["table_cell"]),
                ])

            story += [
                st["data_table"](
                    ["Session", "Date", "Game", "Steps", "L / R", "Score", "Target", "Duration", "Result"],
                    rows,
                    [0.10, 0.12, 0.14, 0.08, 0.10, 0.09, 0.09, 0.10, 0.18],
                ),
                Spacer(1, 24),
            ]

        # Balloon Pop — reps / angle based sections
        story += _balloon_period_blocks(balloon_sessions, st, doc.width)

        # AI Recommendations — rule-based, exercise metrics only; skipped
        # for a game-only report since accuracy/ROM/stability are 0 there
        # by design and would just produce noise.
        if exercise_sessions:
            story += [st["section_header"]("AI Recommendations"), Spacer(1, 10)]
            recs = _build_recommendations(stat_sessions, avg_acc, avg_rom, rec_score, improvement)
            for r in recs:
                story.append(Paragraph(f"■&nbsp;&nbsp;{r}", st["body"]))
                story.append(Spacer(1, 5))

        # Footer / signature
        story += _footer_block(st)

        doc.build(story)

        report_data = None
        if exercise_type:
            report_data = {"exercise_type": exercise_type}
        elif game_id:
            report_data = {"game_id": game_id}

        db.add(Report(patient_id=patient_id, report_type=report_type, file_path=filepath, report_data=report_data))
        db.commit()

    return filepath



# ── Per-rep based session numbers ────────────────────────────────────────
# Every figure in an exercise session report is built from the individual reps (the
# Repetition Breakdown rows), never from the live frame-by-frame readings. Sessions saved
# before per-rep stability/smoothness/balance existed fall back to the stored session values.
_JOINT_ORDER = ["Thumb", "Index finger", "Middle finger", "Ring finger", "Pinky finger"]


def _is_hand_exercise(name: str) -> bool:
    n = (name or "").lower()
    return "grip" in n or "finger" in n


def _ordered_joint_names(names: list) -> list:
    """Fixed column order (the DB's JSON column does not keep the order the keys were saved in)."""
    return sorted(names, key=lambda n: _JOINT_ORDER.index(n) if n in _JOINT_ORDER else len(_JOINT_ORDER))


def _mean(vals):
    vals = [v for v in vals if v is not None]
    return sum(vals) / len(vals) if vals else None


def _rep_summary(s: SessionModel, attempts: list) -> dict:
    """Session-level numbers computed from the per-rep rows (correct reps only)."""
    sd = s.session_data or {}
    stats = [x if isinstance(x, dict) else {} for x in (sd.get("rep_stats") or [])]
    has_stats = any(x.get("stab") is not None for x in stats)
    rows = []
    for i, er in enumerate(attempts):
        st_ = stats[i] if i < len(stats) else {}
        rows.append(dict(done=bool(er.is_completed), acc=er.accuracy, rom=er.rom_achieved,
                         stab=st_.get("stab"), smooth=st_.get("smooth"), bal=st_.get("bal")))
    ok = [r for r in rows if r["done"]]
    n_wrong = len(rows) - len(ok)

    fatigue = None
    if len(ok) >= 4:
        half = len(ok) // 2
        early = _mean([r["acc"] for r in ok[:half]])
        late = _mean([r["acc"] for r in ok[half:]])
        fatigue = min(100.0, max(0.0, early - late) * 2.5)
    elif ok:
        fatigue = 0.0
    return dict(
        rows=rows, has_stats=has_stats, n_wrong=n_wrong,
        rom=_mean([r["rom"] for r in ok]) if ok else None,
        stab=_mean([r["stab"] for r in ok]), smooth=_mean([r["smooth"] for r in ok]),
        bal=_mean([r["bal"] for r in ok]), fatigue=fatigue,
    )


def _session_notes(s: SessionModel, rs: dict, rep_joints: list, names: list) -> list:
    """Notes that talk about THIS session's reps (which rep was weak, how quality changed
    from the first to the second half, which finger moved least ...), not generic advice."""
    rows, notes = rs["rows"], []
    if not rows:
        return notes
    ok = [(i + 1, r) for i, r in enumerate(rows) if r["done"]]
    bad = [i + 1 for i, r in enumerate(rows) if not r["done"]]

    if bad:
        shown = ", ".join(f"#{n}" for n in bad[:8]) + ("…" if len(bad) > 8 else "")
        notes.append(f"{len(bad)} of {len(rows)} attempts were wrong (rep {shown}) — the movement fell back "
                     f"before reaching the target range. Check the Feedback column for each one.")
    else:
        notes.append(f"All {len(rows)} attempts reached the target range.")

    if len(ok) >= 2:
        best = max(ok, key=lambda x: x[1]["acc"]); worst = min(ok, key=lambda x: x[1]["acc"])
        notes.append(f"Best rep: #{best[0]} ({best[1]['acc']:.0f}%) · weakest correct rep: #{worst[0]} ({worst[1]['acc']:.0f}%).")

    if len(ok) >= 4:
        half = len(ok) // 2
        early = _mean([r["acc"] for _, r in ok[:half]]); late = _mean([r["acc"] for _, r in ok[half:]])
        if early - late >= 5:
            notes.append(f"Rep quality dropped from {early:.0f}% (first half) to {late:.0f}% (second half) — "
                         f"signs of fatigue; try shorter sets with rest.")
        elif late - early >= 5:
            notes.append(f"Rep quality improved from {early:.0f}% to {late:.0f}% as the session went on.")
        else:
            notes.append("Rep quality stayed consistent from the first half to the second half.")

    if rs["smooth"] is not None and rs["smooth"] < 60:
        notes.append(f"Reps averaged {rs['smooth']:.0f} for smoothness — slower, steadier movement will help.")
    if rs["stab"] is not None and rs["stab"] < 60:
        held = "hand" if _is_hand_exercise(s.exercise_type) else "body"
        notes.append(f"Reps averaged {rs['stab']:.0f} for stability — keep the {held} still between movements.")

    # Hand grip: the finger that moved the least over the correct reps
    fingers = [n for n in names if n in _JOINT_ORDER and n != "Thumb"]
    if fingers and _is_hand_exercise(s.exercise_type):
        ok_idx = [i for i, r in enumerate(rows) if r["done"]]
        avgs = {}
        for f in fingers:
            v = _mean([(rep_joints[i] or {}).get(f) for i in ok_idx if i < len(rep_joints)])
            if v is not None:
                avgs[f] = v
        if len(avgs) >= 2:
            lo = min(avgs, key=avgs.get); hi = max(avgs, key=avgs.get)
            if avgs[hi] > 0 and (avgs[hi] - avgs[lo]) / avgs[hi] >= 0.15:
                notes.append(f"{lo} moved the least (avg {avgs[lo]:.0f}° per rep vs {avgs[hi]:.0f}° for {hi.lower()}) "
                             f"— give it extra attention.")
    return notes[:6]


def build_session_report_sync(patient_id: str, session_id: str, zone=None) -> str:
    """Detailed report for a single session — one game round or one
    exercise session, shown in full rather than averaged into a period
    report. Pure sync function, same executor-safety note as build_report_sync."""
    _ZONE.zone = zone
    with get_db() as db:
        p = db.query(Patient).filter(Patient.id == patient_id).first()
        if not p:
            raise HTTPException(404, "Patient not found")

        s = (
            db.query(SessionModel)
            .filter(SessionModel.id == session_id, SessionModel.patient_id == patient_id)
            .first()
        )
        if not s:
            raise HTTPException(404, "Session not found for this patient")

        is_game = is_game_session(s)
        sd = s.session_data or {}

        report_dir = f"reports/{patient_id}"
        os.makedirs(report_dir, exist_ok=True)
        ts       = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        filepath = os.path.join(report_dir, f"{patient_id}_session_{s.id}_{ts}.pdf")

        doc = SimpleDocTemplate(
            filepath, pagesize=A4,
            rightMargin=28, leftMargin=28, topMargin=28, bottomMargin=28,
        )
        st = _pdf_style_kit(doc.width)

        title_label = game_label(sd.get("game_id")) if is_game else display_name(s.exercise_type)
        story = [
            Paragraph("NovaMotion", st["title"]),
            Paragraph(
                f"Session Report — {title_label}  ·  {_loc(s.start_time).strftime('%Y-%m-%d %H:%M')}  ·  {s.id}",
                st["subtitle"],
            ),
            Spacer(1, 14),
        ]

        story += _patient_info_block(p, st, doc.width)

        story += [st["section_header"]("Session Overview"), Spacer(1, 12)]
        story += _plan_blocks(sd.get("plan"), st)
        if is_game and is_balloon_session(s):
            story += _balloon_session_blocks(s, st)
        elif is_game:
            target = sd.get("target_steps")
            reason = sd.get("finish_reason") or "—"
            result = {"target": "Target reached", "time": "Time up", "manual": "Stopped early"}.get(reason, reason)
            lives  = sd.get("lives_remaining")
            story += [
                st["metric_row"]([
                    ("Game",     title_label),
                    ("Duration", f"{s.duration_seconds}s" if s.duration_seconds else "—"),
                    ("Result",   result),
                ]),
                Spacer(1, 8),
                st["metric_row"]([
                    ("Total Steps",  str(game_steps(s))),
                    ("Left / Right", f"{game_left_steps(s)} / {game_right_steps(s)}"),
                    ("Score",        str(game_final_score(s))),
                ]),
                Spacer(1, 8),
                st["metric_row"]([
                    ("Target Steps",     str(target) if target else "—"),
                    ("Lives Remaining",  str(lives) if lives is not None else "—"),
                ]),
                Spacer(1, 8),
                st["metric_row"]([
                    ("Crouches",   str(sum(1 for e in (sd.get("events") or []) if e.get("type") == "CROUCH"))),
                    ("Side Moves", str(sum(1 for e in (sd.get("events") or []) if e.get("type") in ("LEFT", "RIGHT")))),
                    # knee-lift line on the camera view (sessions from the new Runner view)
                    ("Knee Lift",  f"{sd.get('knee_lift_steps')}/{sd.get('knee_lift_counted')} steps"
                                   if sd.get("knee_lift_counted") else "—"),
                ]),
                Spacer(1, 8),
                st["metric_row"]([
                    ("Obstacles",  {"both": "Side-step + crouch", "side": "Side-step only", "crouch": "Crouch only",
                                    "none": "None (stepping)"}.get((sd.get("options") or {}).get("obstacles"), "—")),
                    ("Spacing",    {"normal": "Normal", "wide": "Wide"}.get((sd.get("options") or {}).get("spacing"), "—")),
                    ("Knee Line",  str((sd.get("options") or {}).get("knee_lift") or "—").capitalize()),
                    ("Side Step",  str((sd.get("options") or {}).get("step_size") or "—").capitalize()),
                ]),
                Spacer(1, 22),
            ]
            story += _runner_movement_blocks(sd, st)
        else:
            # All numbers come from the individual reps; sessions saved before per-rep
            # stability/smoothness existed fall back to the values stored on the session.
            _att = sorted(s.exercise_results, key=lambda e: e.repetition_number)
            rs = _rep_summary(s, _att)
            hand = _is_hand_exercise(s.exercise_type)

            def _f(per_rep, stored, suffix=""):
                v = per_rep if (per_rep is not None and rs["has_stats"]) else stored
                return f"{v:.1f}{suffix}" if v else "N/A"

            avg_rom_v = rs["rom"] if rs["rom"] is not None else s.average_rom
            _m = [e.dtw_score for e in _att if e.dtw_score is not None]
            match_v = f"{sum(_m) / len(_m):.0f}%" if _m else "No baseline"
            story += [
                st["metric_row"]([
                    ("Exercise", display_name(s.exercise_type)),
                    ("Duration", f"{s.duration_seconds}s" if s.duration_seconds else "—"),
                    ("Reps",     f"{s.completed_reps}/{s.total_reps}" if s.total_reps
                                 else f"{s.completed_reps} in {_clock(s.duration_seconds or 0)}"),
                ]),
                Spacer(1, 8),
                st["metric_row"]([
                    ("Accuracy",       f"{s.accuracy_percentage:.1f}%"),
                    ("Avg ROM",        f"{avg_rom_v:.1f}°" if avg_rom_v else "N/A"),
                    ("Baseline Match", match_v),
                ]),
                Spacer(1, 8),
                st["metric_row"]([
                    ("Stability",  _f(rs["stab"], s.stability_score)),
                    ("Smoothness", _f(rs["smooth"], s.movement_smoothness)),
                    ("Balance",    "N/A" if hand else _f(rs["bal"], s.balance_score)),
                ]),
                Spacer(1, 8),
                st["metric_row"]([
                    ("Fatigue",         _f(rs["fatigue"], s.fatigue_estimation) if rs["fatigue"] is None
                                        else f"{rs['fatigue']:.1f}"),
                    ("Wrong Attempts",  str(rs["n_wrong"] if rs["rows"] else s.incorrect_movements)),
                    ("Session ID",      s.id[:8]),
                ]),
                Spacer(1, 22),
            ]

        # Per-rep breakdown — exercise sessions only (game rounds don't log
        # ExerciseResult rows, they log steps/score in session_data instead)
        if s.exercise_results:
            attempts = sorted(s.exercise_results, key=lambda e: e.repetition_number)[:60]
            n_ok  = sum(1 for er in attempts if er.is_completed)
            n_bad = len(attempts) - n_ok
            rows, bad_rows = [], []
            _rs = _rep_summary(s, attempts)
            _hand = _is_hand_exercise(s.exercise_type)
            _show_bal = (not _hand) and any(r["bal"] is not None for r in _rs["rows"])
            _show_st = _rs["has_stats"]
            _show_match = any(er.dtw_score is not None for er in attempts)

            def _c(v):
                return Paragraph(f"{v:.0f}" if v is not None else "—", st["table_cell"])

            for i, er in enumerate(attempts, start=1):
                # ROM / speed are only real when the attempt was saved with them; older
                # sessions stored 0 there, so show "—" instead of a misleading 0.0.
                if not er.is_completed:
                    bad_rows.append(i)
                r = _rs["rows"][i - 1]
                row = [
                    Paragraph(str(er.repetition_number), st["table_cell"]),
                    Paragraph(f"{er.accuracy:.1f}%", st["table_cell"]),
                    Paragraph(f"{er.rom_achieved:.1f}°" if er.rom_achieved else "—", st["table_cell"]),
                    Paragraph(f"{er.speed:.1f}" if er.speed else "—", st["table_cell"]),
                ]
                if _show_st:
                    row += [_c(r["stab"]), _c(r["smooth"])]
                if _show_bal:
                    row.append(_c(r["bal"]))
                if _show_match:
                    row.append(_c(er.dtw_score))
                row += [
                    Paragraph("Yes" if er.is_completed else "<b>No</b>", st["table_cell"]),
                    Paragraph(er.feedback or "—", st["table_cell"]),
                ]
                rows.append(row)
            _hdr = ["Rep", "Accuracy", "ROM", "Speed (°/s)"]
            _w = [0.07, 0.12, 0.11, 0.12]
            if _show_st:
                _hdr += ["Stability", "Smooth"]; _w += [0.10, 0.10]
            if _show_bal:
                _hdr += ["Balance"]; _w += [0.09]
            if _show_match:
                _hdr += ["Match"]; _w += [0.08]
            _hdr += ["Done", "Feedback"]; _w += [0.08, 0.0]
            _w[-1] = round(1.0 - sum(_w), 3)
            tbl = st["data_table"](_hdr, rows, _w)
            # wrong attempts get a light red row so they stand out at a glance
            tbl.setStyle(TableStyle([("BACKGROUND", (0, i), (-1, i), colors.HexColor("#FBE9E7")) for i in bad_rows]))
            story += [
                st["section_header"]("Repetition Breakdown"), Spacer(1, 8),
                Paragraph(f"Correct reps: <b>{n_ok}</b> &nbsp;·&nbsp; Wrong attempts: <b>{n_bad}</b> "
                          f"&nbsp;·&nbsp; ROM = "
                          + ("average curl of the 4 fingers (thumb not counted) in that rep."
                             if _hand else "highest angle reached in that rep.")
                          + ("<br/>Stability / Smooth / Balance = average during that rep only." if _show_st else "")
                          + ("<br/>Match = how closely the rep's angle curve follows the therapist baseline (0-100)."
                             if _show_match else ""),
                          st["body"]),
                Spacer(1, 8),
                tbl,
                Spacer(1, 22),
            ]

        # Joint movement per rep — for every rep (and wrong attempt) how many degrees each
        # joint moved (largest minus smallest angle in that rep). Replaces the old averaged
        # "Joint Angle Summary", which was just one end-of-session snapshot.
        rep_joints = sd.get("rep_joints") or []
        names = []
        for rj in rep_joints:
            for k in (rj or {}):
                if k not in names:
                    names.append(k)
        names = _ordered_joint_names(names)
        if names and s.exercise_results:
            attempts = sorted(s.exercise_results, key=lambda e: e.repetition_number)[:60]
            rows, bad_rows = [], []
            for i, er in enumerate(attempts, start=1):
                rj = rep_joints[i - 1] if i - 1 < len(rep_joints) and rep_joints[i - 1] else {}
                if not er.is_completed:
                    bad_rows.append(i)
                rows.append([Paragraph(str(er.repetition_number), st["table_cell"])] + [
                    Paragraph(f"{rj[n]:.1f}°" if n in rj else "—", st["table_cell"]) for n in names
                ])
            rest = 0.88 / len(names)
            tbl = st["data_table"](["Rep"] + names, rows, [0.12] + [rest] * len(names))
            tbl.setStyle(TableStyle([("BACKGROUND", (0, i), (-1, i), colors.HexColor("#FBE9E7")) for i in bad_rows]))
            story += [
                st["section_header"]("Joint Movement per Rep"), Spacer(1, 8),
                Paragraph("Degrees each joint moved in that rep (largest angle minus smallest angle).",
                          st["body"]),
                Spacer(1, 8),
                tbl,
                Spacer(1, 22),
            ]

        # Timed cues shown to the patient during the session (Stage 7), with when they appeared.
        cues = [c for c in (sd.get("cues") or []) if isinstance(c, dict) and c.get("message")][:60]
        if cues:
            def _mmss(t):
                t = int(t or 0)
                return f"{t // 60:02d}:{t % 60:02d}"
            rows = [[Paragraph(_mmss(c.get("t")), st["table_cell"]),
                     Paragraph(str(c.get("rep") or c.get("attempt")
                                   or ("Posture" if c.get("kind") == "posture" else "—")), st["table_cell"]),
                     Paragraph(str(c["message"]), st["table_cell"])] for c in cues]
            story += [
                st["section_header"]("Cues During the Session"), Spacer(1, 8),
                st["data_table"](["Time", "Rep", "Cue"], rows, [0.14, 0.12, 0.74]),
                Spacer(1, 22),
            ]

        tn = sd.get("therapist_notes") or {}
        if tn.get("text"):
            by = f" — {tn['by_name']}" if tn.get("by_name") else ""
            story += [
                st["section_header"]("Therapist Notes"), Spacer(1, 8),
                Paragraph(str(tn["text"]).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
                          .replace("\n", "<br/>"), st["body"]),
                Spacer(1, 4),
                Paragraph(f"<font color='#888888'>{(tn.get('at') or '')[:10]}{by}</font>", st["body"]),
                Spacer(1, 22),
            ]

        # Notes — rule-based recommendations, exercise sessions only (a
        # single game round has no ROM/stability data for the engine to
        # reason about; see helpers.py).
        if not is_game:
            story += [st["section_header"]("Notes"), Spacer(1, 10)]
            recs = []
            if s.exercise_results:
                _att2 = sorted(s.exercise_results, key=lambda e: e.repetition_number)
                recs = _session_notes(s, _rep_summary(s, _att2), rep_joints, names)
            if not recs:      # no reps recorded (e.g. Balance exercise) -> the general rules
                recs = _build_recommendations(
                    [s], s.accuracy_percentage, s.average_rom,
                    calculate_recovery_score([s]), 0.0,
                )
            for r in recs:
                story.append(Paragraph(f"■&nbsp;&nbsp;{r}", st["body"]))
                story.append(Spacer(1, 5))

        story += _footer_block(st)

        doc.build(story)

        db.add(Report(
            patient_id=patient_id, report_type="session", file_path=filepath,
            report_data={"session_id": s.id, "is_game_session": is_game},
        ))
        db.commit()

    return filepath