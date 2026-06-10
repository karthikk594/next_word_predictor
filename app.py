from __future__ import annotations

from pathlib import Path
import html

import pandas as pd
import streamlit as st

from src.next_word_predictor import generate_text, load_bundle, predict_next_words


PROJECT_DIR = Path(__file__).resolve().parent


st.set_page_config(
    page_title="Next Word Predictor",
    page_icon="NW",
    layout="wide",
    initial_sidebar_state="auto",
)


@st.cache_resource(show_spinner="Loading LSTM model and tokenizer...")
def get_model_bundle():
    return load_bundle(PROJECT_DIR)


def inject_styles() -> None:
    st.markdown(
        """
        <style>
        :root {
            --ink: #17202a;
            --muted: #52616f;
            --line: #d8e0e8;
            --paper: #f7f9fb;
            --panel: #ffffff;
            --teal: #117c78;
            --teal-dark: #075e5b;
            --coral: #d65f48;
            --amber: #c88a13;
            --violet: #6750a4;
        }
        .stApp {
            background: linear-gradient(180deg, #f7f9fb 0%, #eef3f6 100%);
            color: var(--ink);
        }
        .block-container {
            padding-top: 1.2rem;
            padding-bottom: 2.4rem;
            max-width: 1240px;
        }
        .stApp, .stApp p, .stApp label, .stApp span, .stApp div, .stApp li,
        .stApp h1, .stApp h2, .stApp h3, .stApp h4 {
            color: var(--ink);
            letter-spacing: 0;
        }
        section[data-testid="stSidebar"] {
            background: #ffffff;
            border-right: 1px solid var(--line);
        }
        section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
        section[data-testid="stSidebar"] label {
            color: var(--ink);
        }
        .app-shell {
            border: 1px solid var(--line);
            border-radius: 8px;
            background: #ffffff;
            padding: 1rem 1.1rem;
            box-shadow: 0 18px 45px rgba(38, 52, 67, 0.08);
            margin-bottom: 1rem;
        }
        .topbar {
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 1rem;
            border-bottom: 1px solid var(--line);
            padding-bottom: .85rem;
            margin-bottom: .85rem;
        }
        .brand-lockup {
            display: flex;
            align-items: center;
            gap: .75rem;
            min-width: 0;
        }
        .brand-mark {
            width: 42px;
            height: 42px;
            border-radius: 8px;
            display: grid;
            place-items: center;
            font-weight: 800;
            color: #ffffff;
            background: linear-gradient(135deg, var(--teal), var(--coral));
            flex: 0 0 auto;
        }
        .brand-title {
            margin: 0;
            font-size: clamp(1.45rem, 2.2vw, 2.15rem);
            line-height: 1.1;
            font-weight: 760;
        }
        .brand-subtitle {
            color: var(--muted) !important;
            margin-top: .22rem;
            font-size: .96rem;
        }
        .model-pill {
            border: 1px solid var(--line);
            background: #f7faf9;
            border-radius: 999px;
            padding: .44rem .72rem;
            color: var(--teal-dark) !important;
            font-weight: 650;
            white-space: nowrap;
        }
        .section-title {
            font-size: .86rem;
            text-transform: uppercase;
            color: var(--muted) !important;
            font-weight: 760;
            margin-bottom: .4rem;
        }
        .suggestion-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
            gap: .8rem;
            margin-bottom: .95rem;
        }
        .suggestion-card {
            border: 1px solid var(--line);
            border-left: 4px solid var(--teal);
            border-radius: 8px;
            background: #ffffff;
            padding: .82rem .92rem;
            min-height: 92px;
        }
        .suggestion-word {
            font-size: 1.45rem;
            font-weight: 780;
            line-height: 1.15;
            overflow-wrap: anywhere;
        }
        .suggestion-meta {
            color: var(--muted) !important;
            font-size: .88rem;
            margin-top: .28rem;
        }
        .confidence-stack {
            display: grid;
            gap: .62rem;
            margin: .85rem 0 1.1rem;
        }
        .confidence-row {
            display: grid;
            grid-template-columns: minmax(92px, 180px) 1fr minmax(58px, auto);
            align-items: center;
            gap: .72rem;
        }
        .confidence-label {
            font-weight: 720;
            overflow-wrap: anywhere;
        }
        .confidence-track {
            height: .72rem;
            border-radius: 999px;
            background: #e7edf1;
            overflow: hidden;
        }
        .confidence-fill {
            height: 100%;
            border-radius: 999px;
            background: linear-gradient(90deg, var(--teal), var(--coral));
        }
        .confidence-value {
            color: var(--muted) !important;
            font-weight: 680;
            text-align: right;
        }
        .continuation-box {
            border: 1px solid #cbd7df;
            border-radius: 8px;
            background: #fbfcfd;
            padding: 1rem;
            font-size: 1.08rem;
            line-height: 1.75;
            overflow-wrap: anywhere;
        }
        .highlight-word {
            background: #e6f3ef;
            color: var(--teal-dark) !important;
            border: 1px solid #b7d9cf;
            padding: .1rem .28rem;
            border-radius: 6px;
            font-weight: 760;
        }
        .diagnostic-row {
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: .7rem;
            margin-top: .5rem;
        }
        .diagnostic-item {
            border: 1px solid var(--line);
            border-radius: 8px;
            background: #ffffff;
            padding: .72rem;
        }
        .diagnostic-label {
            color: var(--muted) !important;
            font-size: .78rem;
            text-transform: uppercase;
            font-weight: 760;
        }
        .diagnostic-value {
            color: var(--ink) !important;
            font-size: 1.2rem;
            font-weight: 760;
            margin-top: .18rem;
        }
        .warning-note {
            border: 1px solid #efc06a;
            border-left: 4px solid var(--amber);
            border-radius: 8px;
            background: #fff9ed;
            padding: .82rem .9rem;
            color: #6c4a04 !important;
        }
        .stButton > button {
            border-radius: 8px;
            border: 1px solid #0d6f6b;
            background: var(--teal);
            color: #ffffff;
            font-weight: 720;
            min-height: 2.55rem;
        }
        .stButton > button:hover {
            border-color: var(--teal-dark);
            background: var(--teal-dark);
            color: #ffffff;
        }
        .stButton > button p,
        .stButton > button span {
            color: #ffffff !important;
        }
        div[data-testid="stTextArea"] textarea,
        div[data-testid="stTextInput"] input,
        div[data-testid="stNumberInput"] input {
            border-radius: 8px;
            border-color: #cbd7df;
        }
        .stTabs [data-baseweb="tab-list"] {
            gap: .3rem;
            border-bottom: 1px solid var(--line);
        }
        .stTabs [data-baseweb="tab"] {
            border-radius: 8px 8px 0 0;
            padding: .65rem .9rem;
            color: var(--muted);
        }
        .stTabs [aria-selected="true"] {
            color: var(--teal-dark);
            background: #eef8f6;
        }
        @media (max-width: 760px) {
            .topbar { align-items: flex-start; flex-direction: column; }
            .model-pill { white-space: normal; }
            .diagnostic-row { grid-template-columns: 1fr; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_header(bundle) -> None:
    st.markdown(
        f"""
        <div class="app-shell">
            <div class="topbar">
                <div class="brand-lockup">
                    <div class="brand-mark">NW</div>
                    <div>
                        <h1 class="brand-title">Next Word Predictor</h1>
                        <div class="brand-subtitle">Write a phrase, inspect the model's ranked next-word choices, and extend the sentence.</div>
                    </div>
                </div>
                <div class="model-pill">LSTM - {bundle.vocabulary_size:,} words - {bundle.sequence_length} token context</div>
            </div>
            <div class="section-title">Prediction Workspace</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar(bundle):
    st.sidebar.markdown("### Controls")
    top_k = st.sidebar.slider("Suggestions", min_value=3, max_value=10, value=5, step=1)
    temperature = st.sidebar.slider(
        "Creativity",
        min_value=0.20,
        max_value=1.60,
        value=0.85,
        step=0.05,
        help="Lower values make confident predictions sharper. Higher values make alternatives more visible.",
    )
    continuation_steps = st.sidebar.slider("Continuation length", 3, 30, 12, 1)
    strategy = st.sidebar.selectbox("Continuation style", ["Best match", "Second option", "Third option"])

    st.sidebar.divider()
    st.sidebar.markdown("### Model Files")
    st.sidebar.caption(str(bundle.project_dir))
    st.sidebar.success("Artifacts loaded")

    st.sidebar.divider()
    st.sidebar.markdown("### Starter Prompts")
    starters = [
        "I am going to",
        "The best way to learn",
        "She looked at the sky and",
        "In the middle of the night",
    ]
    selected = st.sidebar.radio("Try one", starters, label_visibility="collapsed")
    use_sample = st.sidebar.button("Use selected prompt", use_container_width=True)
    if use_sample:
        st.session_state.prompt = selected

    return top_k, temperature, continuation_steps, strategy


def candidate_frame(candidates) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Rank": [candidate.rank for candidate in candidates],
            "Word": [candidate.word for candidate in candidates],
            "Confidence": [candidate.probability for candidate in candidates],
        }
    )


def render_candidate_cards(candidates) -> None:
    cards = []
    for candidate in candidates[:6]:
        cards.append(
            f'<div class="suggestion-card">'
            f'<div class="section-title">Rank {candidate.rank}</div>'
            f'<div class="suggestion-word">{html.escape(candidate.word)}</div>'
            f'<div class="suggestion-meta">Confidence {candidate.probability:.2%}</div>'
            f'</div>'
        )
    st.markdown(f'<div class="suggestion-grid">{"".join(cards)}</div>', unsafe_allow_html=True)


def render_confidence_bars(candidates) -> None:
    max_probability = max((candidate.probability for candidate in candidates), default=1.0) or 1.0
    rows = []
    for candidate in candidates:
        width = max(4.0, min(100.0, (candidate.probability / max_probability) * 100.0))
        rows.append(
            f'<div class="confidence-row">'
            f'<div class="confidence-label">{html.escape(candidate.word)}</div>'
            f'<div class="confidence-track"><div class="confidence-fill" style="width: {width:.2f}%"></div></div>'
            f'<div class="confidence-value">{candidate.probability:.2%}</div>'
            f'</div>'
        )
    st.markdown(f'<div class="confidence-stack">{"".join(rows)}</div>', unsafe_allow_html=True)


def render_continuation(prompt: str, continuation: str) -> None:
    prompt_words = [html.escape(word) for word in prompt.split()]
    continuation_words = continuation.split()
    new_words = continuation_words[len(prompt_words) :]
    if new_words:
        highlighted = [f'<span class="highlight-word">{html.escape(word)}</span>' for word in new_words]
        rendered = " ".join(prompt_words + highlighted)
    else:
        rendered = html.escape(continuation)
    st.markdown(f'<div class="continuation-box">{rendered}</div>', unsafe_allow_html=True)


def render_diagnostics(prediction, bundle) -> None:
    unknown = html.escape(", ".join(prediction.unknown_tokens[:8])) if prediction.unknown_tokens else "None"
    st.markdown(
        f"""
        <div class="diagnostic-row">
            <div class="diagnostic-item">
                <div class="diagnostic-label">Known tokens</div>
                <div class="diagnostic-value">{prediction.known_token_count}</div>
            </div>
            <div class="diagnostic-item">
                <div class="diagnostic-label">Sequence length</div>
                <div class="diagnostic-value">{prediction.token_count}/{bundle.sequence_length}</div>
            </div>
            <div class="diagnostic-item">
                <div class="diagnostic-label">Unknown words</div>
                <div class="diagnostic-value">{unknown}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def prediction_tab(bundle, top_k: int, temperature: float, continuation_steps: int, strategy: str) -> None:
    if "prompt" not in st.session_state:
        st.session_state.prompt = "I am going to"

    left, right = st.columns([1.05, 0.95], gap="large")
    with left:
        st.markdown('<div class="section-title">Prompt</div>', unsafe_allow_html=True)
        prompt = st.text_area(
            "Prompt",
            key="prompt",
            height=170,
            label_visibility="collapsed",
            placeholder="Start typing a sentence for the model to continue...",
        )
        predict_clicked = st.button("Predict next word", type="primary", use_container_width=True)

    with right:
        st.markdown('<div class="section-title">Live Summary</div>', unsafe_allow_html=True)
        words = len(prompt.split()) if prompt.strip() else 0
        chars = len(prompt)
        st.metric("Words", words)
        st.metric("Characters", chars)
        st.caption("The model works best when the prompt gives it a clear phrase or sentence fragment.")

    if not prompt.strip():
        st.info("Enter a short phrase to activate predictions.")
        return

    if predict_clicked or prompt.strip():
        try:
            prediction = predict_next_words(bundle, prompt, top_k=top_k, temperature=temperature)
            continuation, _ = generate_text(
                bundle,
                prompt,
                steps=continuation_steps,
                top_k=top_k,
                temperature=temperature,
                strategy=strategy,
            )
        except Exception as error:
            st.error(f"Prediction failed: {error}")
            return

        st.divider()
        st.markdown('<div class="section-title">Top Next Words</div>', unsafe_allow_html=True)
        render_candidate_cards(prediction.candidates)

        st.markdown('<div class="section-title">Confidence Spread</div>', unsafe_allow_html=True)
        render_confidence_bars(prediction.candidates)

        st.markdown('<div class="section-title">Generated Continuation</div>', unsafe_allow_html=True)
        render_continuation(prediction.cleaned_prompt, continuation)

        st.markdown('<div class="section-title">Prompt Diagnostics</div>', unsafe_allow_html=True)
        render_diagnostics(prediction, bundle)
        if prediction.unknown_tokens:
            st.markdown(
                '<div class="warning-note">Some words were not found in the saved tokenizer vocabulary. The model will lean more heavily on the known words in your prompt.</div>',
                unsafe_allow_html=True,
            )


def compare_tab(bundle, top_k: int, temperature: float) -> None:
    st.markdown('<div class="section-title">Batch Compare</div>', unsafe_allow_html=True)
    text = st.text_area(
        "One prompt per line",
        value="I want to\nThe world is\nOnce upon a time",
        height=180,
    )
    if st.button("Compare prompts", use_container_width=True):
        rows = []
        for prompt in [line.strip() for line in text.splitlines() if line.strip()]:
            try:
                prediction = predict_next_words(bundle, prompt, top_k=top_k, temperature=temperature)
                best = prediction.candidates[0]
                rows.append(
                    {
                        "Prompt": prompt,
                        "Best next word": best.word,
                        "Confidence": f"{best.probability:.2%}",
                        "Alternatives": ", ".join(candidate.word for candidate in prediction.candidates[1:top_k]),
                    }
                )
            except Exception as error:
                rows.append(
                    {
                        "Prompt": prompt,
                        "Best next word": "Prediction failed",
                        "Confidence": "-",
                        "Alternatives": str(error),
                    }
                )
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


def about_tab(bundle) -> None:
    st.markdown('<div class="section-title">About This App</div>', unsafe_allow_html=True)
    st.write(
        "This interface loads your saved Keras LSTM model, tokenizer, and max-length file from the project folder. "
        "It pads the prompt to the model input length, predicts the next-token distribution, and presents the strongest vocabulary matches."
    )
    st.code(
        f"""Project: {bundle.project_dir}
Model: lstm_model.h5
Tokenizer: tokenizer.pkl
Context length: {bundle.sequence_length}
Vocabulary: {bundle.vocabulary_size:,} words""",
        language="text",
    )


def main() -> None:
    inject_styles()
    try:
        bundle = get_model_bundle()
    except Exception as error:
        st.error(f"Unable to load model artifacts: {error}")
        st.stop()

    top_k, temperature, continuation_steps, strategy = render_sidebar(bundle)
    render_header(bundle)

    predict, compare, about = st.tabs(["Predict", "Compare", "About"])
    with predict:
        prediction_tab(bundle, top_k, temperature, continuation_steps, strategy)
    with compare:
        compare_tab(bundle, top_k, temperature)
    with about:
        about_tab(bundle)


if __name__ == "__main__":
    main()
