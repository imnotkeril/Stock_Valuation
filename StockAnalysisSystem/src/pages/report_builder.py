"""Report builder controls of the Reports page: sections, order, own text, look and templates (SPEC F30)."""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Mapping

import streamlit as st

from StockAnalysisSystem.src.utils import report_layout
from StockAnalysisSystem.src.utils.export import DEFAULT_COLOR, Branding, Report

NO_TEMPLATE = "All sections"
#: Documents of a few pages start without a table of contents
SHORT = ("Passport", "Note")


def first_layout(report_type: str, report: Report, template: str = NO_TEMPLATE) -> Dict[str, Any]:
    """Layout of a new report: the template when one is chosen, otherwise every section."""
    titles = [s.title for s in report.sections]
    saved = report_layout.templates(report_type).get(template)
    sections = [t for t in saved["sections"] if t in titles] if saved else titles
    return {"template": template if saved else NO_TEMPLATE, "sections": sections or titles,
            "contents": bool(saved.get("contents")) if saved else report_type not in SHORT, "interactive": True,
            "conclusions": report_layout.draft_conclusions(report), "comments": {}}


def keep_own_text(layout: Dict[str, Any], previous: Mapping[str, Any]) -> Dict[str, Any]:
    """Carry the user's text over to a new report on the same subject; an unedited draft is renewed."""
    old, draft = previous.get("layout") or {}, previous.get("draft")
    if old and old.get("conclusions") != draft:
        layout["conclusions"] = old.get("conclusions", "")
    layout["comments"] = dict(old.get("comments") or {})
    return layout


def arranged(report: Report, layout: Mapping[str, Any]) -> Report:
    return report_layout.customise(report, layout["sections"], layout["conclusions"], layout["comments"],
                                   layout["contents"], report_layout.load_branding(), layout["interactive"])


def reset_widgets(prefix: str) -> None:
    """Forget the inputs of the previous report, so they start from the new layout."""
    for key in [k for k in st.session_state if isinstance(k, str) and k.startswith(f"{prefix}_c_")]:
        del st.session_state[key]


def _start(key: str, value: Any) -> str:
    if key not in st.session_state:
        st.session_state[key] = value
    return key


def _message(prefix: str, kind: str, text: str) -> None:
    st.session_state[f"{prefix}_message"] = (kind, text)


def _use_template(report_type: str, prefix: str, titles: List[str]) -> None:
    saved = report_layout.templates(report_type).get(st.session_state[f"{prefix}_c_template"])
    st.session_state[f"{prefix}_c_sections"] = ([t for t in saved["sections"] if t in titles] if saved else titles)
    st.session_state[f"{prefix}_c_contents"] = bool(saved.get("contents")) if saved else report_type not in SHORT


def _save_template(report_type: str, prefix: str) -> None:
    try:
        name = st.session_state.get(f"{prefix}_c_template_name", "")
        if " ".join(str(name).split()) == NO_TEMPLATE:
            raise ValueError("Choose another name.")
        name = report_layout.save_template(report_type, name, st.session_state[f"{prefix}_c_sections"],
                                           st.session_state[f"{prefix}_c_contents"])
    except (ValueError, OSError) as exc:
        _message(prefix, "warning", str(exc))
        return
    st.session_state[f"{prefix}_c_template"], st.session_state[f"{prefix}_c_template_name"] = name, ""
    _message(prefix, "success", f"Saved template '{name}'.")


def _delete_template(report_type: str, prefix: str) -> None:
    name = st.session_state[f"{prefix}_c_template"]
    report_layout.delete_template(report_type, name)
    st.session_state[f"{prefix}_c_template"] = NO_TEMPLATE
    _message(prefix, "success", f"Deleted template '{name}'.")


def _save_branding(prefix: str) -> None:
    current = report_layout.load_branding()
    upload = st.session_state.get(f"{prefix}_c_logo")
    try:
        logo = report_layout.check_logo(upload.getvalue()) if upload else current.logo
        if st.session_state.get(f"{prefix}_c_logo_remove"):
            logo = None
        report_layout.save_branding(Branding(author=str(st.session_state[f"{prefix}_c_author"]).strip(),
                                             color=st.session_state[f"{prefix}_c_color"], logo=logo))
    except (ValueError, OSError) as exc:
        _message(prefix, "warning", str(exc))
        return
    _message(prefix, "success", "Look saved for all reports. Click Apply to use it in this one.")


def _render_look(prefix: str) -> None:
    branding = report_layout.load_branding()
    st.text_input("Prepared by", key=_start(f"{prefix}_c_author", branding.author), max_chars=80,
                  placeholder="Your name or company")
    st.color_picker("Heading colour", key=_start(f"{prefix}_c_color", branding.color or DEFAULT_COLOR))
    st.file_uploader("Logo (PNG or JPEG, up to 1 MB)", type=["png", "jpg", "jpeg"], key=f"{prefix}_c_logo")
    if branding.logo:
        st.image(branding.logo, width=120)
        st.checkbox("Remove the logo", key=f"{prefix}_c_logo_remove")
    st.button("Save look", key=f"{prefix}_c_look_save", on_click=_save_branding, args=(prefix,), width="stretch")


def render_builder(report_type: str, prefix: str, outcome: Dict[str, Any],
                   render_files: Callable[[Report], Dict[str, Any]]) -> None:
    """Controls for one generated report. ``outcome`` is updated when the user clicks Apply."""
    layout = outcome["layout"]
    titles = [s.title for s in outcome["base"].sections]
    names = [NO_TEMPLATE, *sorted(report_layout.templates(report_type))]
    if st.session_state.get(_start(f"{prefix}_c_template", layout["template"])) not in names:
        st.session_state[f"{prefix}_c_template"] = NO_TEMPLATE

    pick, save, look = st.columns([2, 1, 1], vertical_alignment="bottom")
    template = pick.selectbox("Template", names, key=f"{prefix}_c_template", on_change=_use_template,
                              args=(report_type, prefix, titles),
                              help="A template remembers the sections and their order. New reports of this type use it.")
    sections = st.multiselect("Sections, in this order", titles, key=_start(f"{prefix}_c_sections", layout["sections"]),
                              help="To move a section to the end, remove it and choose it again.")
    contents = st.toggle("Table of contents (PDF, HTML)", key=_start(f"{prefix}_c_contents", layout["contents"]))
    interactive = st.toggle("Interactive charts in HTML (adds about 5 MB)",
                            key=_start(f"{prefix}_c_interactive", layout["interactive"]))
    with save.popover("Save template", icon=":material/bookmark:", width="stretch"):
        st.text_input("Template name", key=f"{prefix}_c_template_name", placeholder="e.g. Short summary")
        st.button("Save sections and order", key=f"{prefix}_c_template_save", on_click=_save_template,
                  args=(report_type, prefix), width="stretch")
        if template != NO_TEMPLATE:
            st.button(f"Delete '{template}'", key=f"{prefix}_c_template_delete", on_click=_delete_template,
                      args=(report_type, prefix), width="stretch")
    with look.popover("Look", icon=":material/palette:", width="stretch"):
        _render_look(prefix)

    conclusions = st.text_area("Conclusions (first section; empty leaves it out)", height=140,
                               key=_start(f"{prefix}_c_conclusions", layout["conclusions"]))
    comments = dict(layout["comments"])
    with st.popover("Comments on sections", icon=":material/comment:"):
        for title in sections:
            comments[title] = st.text_input(title, max_chars=600,
                                            key=_start(f"{prefix}_c_comment_{title}", comments.get(title, "")))

    if st.button("Apply", key=f"{prefix}_apply", type="primary", disabled=not sections):
        outcome["layout"] = {"template": template, "sections": sections, "contents": contents, "interactive": interactive,
                             "conclusions": conclusions, "comments": {t: c for t, c in comments.items() if c}}
        with st.spinner("Updating the files ..."):
            outcome["report"] = arranged(outcome["base"], outcome["layout"])
            outcome.update(render_files(outcome["report"]))
        _message(prefix, "success", "The files are updated.")
        st.rerun()
    kind, text = st.session_state.pop(f"{prefix}_message", (None, ""))
    if kind:
        getattr(st, kind)(text)
