"""Choice of the language model, consent, limit and the button with the cost, for every section that asks a model (SPEC AC76.2)."""

from __future__ import annotations

from typing import Any, Callable, Optional

import streamlit as st

from StockAnalysisSystem.src.ai import budget, harness, providers
from StockAnalysisSystem.src.pages.company_analysis.page_helpers import plain_text

CLAUDE_LABEL = "Claude (Anthropic, paid)"
#: The local model that did best in our trial; any other can be chosen
PREFERRED = "qwen3.5:9b"


def choose_model(key: str) -> Optional[providers.Provider]:
    """The chosen model, or None with an explanation of what is missing."""
    local = providers.local_models()
    ready, missing = providers.claude_state()
    options = [*local, *([CLAUDE_LABEL] if ready else [])]
    if not options:
        st.info("No language model is connected, and the rest of the application does not need one. Two ways to connect one:\n\n"
                f"- **On this computer, free:** start [Ollama](https://ollama.com) with a model such as `{PREFERRED}`. Reports stay on this computer.\n"
                f"- **Claude, paid:** {missing} Reports are then sent to Anthropic in the USA.", icon=":material/info:")
        return None
    start = options.index(PREFERRED) if PREFERRED in options else max(len(local) - 1, 0)
    if st.session_state.get(f"{key}model") not in options:
        st.session_state[f"{key}model"] = options[start]
    chosen = st.selectbox("Model", options, key=f"{key}model",
                          help="Models without a price run on this computer. A larger one reads better and takes longer.")
    if chosen != CLAUDE_LABEL:
        return providers.Local(chosen)
    return providers.Claude() if _render_consent(key) else None


def _render_consent(key: str) -> bool:
    """Consent before the first upload and the limit for a month."""
    if not budget.consent_given():
        st.info("Passages of company reports and of your PDF, together with your question, go to Anthropic in the USA. For a text in a document made here "
                "its figures go too, and with them the conditions and notes you wrote into it. Anthropic may keep them for 30 days or longer under "
                "its own terms. This application stores nothing there. Send a PDF only when its licence allows it.", icon=":material/cloud_upload:")
        st.button("I agree to send them", key=f"{key}consent", on_click=budget.set_consent, args=(True,))
        return False
    left, right = st.columns([2, 1], vertical_alignment="bottom")
    limit = left.number_input("Limit per month, USD", min_value=0.0, max_value=500.0, step=1.0, value=budget.limit(), key=f"{key}limit")
    if limit != budget.limit():
        budget.set_limit(limit)
    right.button("Withdraw the consent", key=f"{key}withdraw", on_click=budget.set_consent, args=(False,), width="stretch")
    st.caption(f"Spent this month: {budget.spent():.2f} USD. A request that could pass the limit is not sent.")
    return True


def run_button(key: str, label: str, provider: providers.Provider, answers: int, phrases: bool, disabled: bool = False) -> bool:
    """The button with the cost beside it."""
    if provider.local:
        st.caption(f"Runs on this computer and costs nothing. Expect about half a minute for each of {answers} parts."
                   if answers > 1 else "Runs on this computer and costs nothing. Expect about half a minute.")
    else:
        highest = harness.highest_cost(provider, answers, phrases)
        st.caption(f"Costs at most {highest:.2f} USD, usually much less.")
        if budget.spent() + highest > budget.limit():
            st.caption("The run may stop halfway, because it could pass your limit.")
    return st.button(label, key=f"{key}run", type="primary", disabled=disabled)


def work(job: Callable[[harness.Progress], Any]) -> Any:
    """``job`` with its progress on the page; None when the model failed."""
    with st.status("Reading...", expanded=True) as status:
        try:
            result = job(lambda text: st.write(plain_text(text)))
        except (providers.ModelError, ValueError) as exc:
            status.update(label="Stopped", state="error")
            st.error(plain_text(str(exc)), icon=":material/error:")
            return None
        status.update(label="Done", state="complete", expanded=False)
    return result
