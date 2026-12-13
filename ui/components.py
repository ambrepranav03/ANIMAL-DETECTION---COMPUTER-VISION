"""Reusable UI building blocks."""
from __future__ import annotations

import streamlit as st

from config.settings import STYLES_PATH
from detection.carnivore_alert import AlertInfo, alert_html
from reports.export_csv import to_csv_bytes
from reports.export_json import to_json_bytes
from reports.export_pdf import to_pdf_bytes


def load_css() -> None:
    st.markdown(f"<style>{STYLES_PATH.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


def page_header(icon: str, title: str, subtitle: str) -> None:
    st.markdown(f'<div class="page-head"><h1>{icon}&nbsp; {title}</h1><p>{subtitle}</p></div>',
                unsafe_allow_html=True)


def section(title: str) -> None:
    st.markdown(f'<div class="section-title">{title}</div>', unsafe_allow_html=True)


def stat_card_html(label: str, value, accent: str = "green", sub: str = "") -> str:
    sub_html = f'<div class="stat-sub">{sub}</div>' if sub else ""
    return (f'<div class="stat-card {accent}"><div class="stat-label">{label}</div>'
            f'<div class="stat-value">{value}</div>{sub_html}</div>')


def stat_row(cards: list[tuple]) -> None:
    """cards: (label, value, accent, sub)"""
    cols = st.columns(len(cards))
    for col, card in zip(cols, cards):
        col.markdown(stat_card_html(*card), unsafe_allow_html=True)


def badge(text: str, kind: str = "unknown") -> str:
    return f'<span class="badge {kind}">{text}</span>'


def legend() -> None:
    st.markdown('<div class="legend"><span><i style="background:#e5484d"></i>Carnivore</span>'
                '<span><i style="background:#2f8cff"></i>Herbivore / Omnivore</span></div>',
                unsafe_allow_html=True)


def note(text: str, warn: bool = False) -> None:
    st.markdown(f'<div class="note {"warn" if warn else ""}">{text}</div>', unsafe_allow_html=True)


def alert_banner(alert: AlertInfo | None) -> None:
    st.markdown(alert_html(alert), unsafe_allow_html=True)


@st.dialog("Carnivore alert")
def _alert_dialog(alert: AlertInfo) -> None:
    st.markdown(alert_html(alert), unsafe_allow_html=True)
    if st.button("Dismiss", type="primary", key="dismiss_alert"):
        st.rerun()


def show_alert_popup(alert: AlertInfo | None) -> None:
    """Pop-up dialog; only when carnivores were found (never for herbivores/omnivores)."""
    if alert is not None and alert.total > 0:
        _alert_dialog(alert)


def model_banner(detector, error: str | None) -> bool:
    """Shows model warnings. Returns False if the model is unusable."""
    if detector is None:
        st.error(f"Model not available. {error}")
        return False
    if detector.is_fallback:
        note("<b>Fallback model active.</b> No custom-trained weights were found at "
             "<code>models/weights/best.pt</code>, so the generic COCO baseline (10 animal classes) is "
             "being used. It is <b>not</b> a custom-trained model and cannot recognise lions, tigers, etc. "
             "Run the training pipeline (see README) to enable full species support.", warn=True)
    return True


def report_downloads(summary: dict, key: str, annotated_jpg: bytes | None = None) -> None:
    stamp = summary["analysis_date"].replace(":", "").replace(" ", "_").replace("-", "")
    c1, c2, c3 = st.columns(3)
    c1.download_button("Download CSV report", to_csv_bytes(summary), f"report_{stamp}.csv", "text/csv",
                       key=f"{key}_csv", width="stretch")
    c2.download_button("Download JSON report", to_json_bytes(summary), f"report_{stamp}.json",
                       "application/json", key=f"{key}_json", width="stretch")
    c3.download_button("Download PDF report", to_pdf_bytes(summary, annotated_jpg), f"report_{stamp}.pdf",
                       "application/pdf", key=f"{key}_pdf", width="stretch")
