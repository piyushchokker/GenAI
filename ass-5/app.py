from __future__ import annotations

from datetime import datetime
import html
import io
from pathlib import Path, PurePosixPath
import time
import zipfile

import altair as alt
import pandas as pd
import streamlit as st
import torch

APP_DIR = Path(__file__).resolve().parent
DEFAULT_LOCAL_TARGET = APP_DIR / "lab_outputs" / "study_tip_gpt2"
BASE_MODEL_ID = "openai-community/gpt2"

PROJECT_META = {
    "course": "ETMMGA304 · Generative AI and Its Applications",
    "program": "MCA (AI/ML)",
    "author": "Kulsum Banoo",
    "roll_no": "2501940072",
    "date": "20-11-2026",
    "seed": 42,
    "epochs": 5,
    "learning_rate": "5e-5",
    "trainable_scope": "Last Transformer Block (transformer.h[-1])",
}

TRAIN_PAIRS: list[tuple[str, str]] = [
    ("graphs", "Sketch a graph, then mark a path through three vertices."),
    ("Python loops", "Trace a loop by writing the counter after each step."),
    ("fractions", "Draw equal parts and label the fraction you shaded."),
    ("sets", "Draw a Venn diagram and label the intersection."),
    ("sorting", "Sort five values by hand and record each swap."),
    ("probability", "List the outcomes of two coin tosses before counting."),
    ("functions", "Write the input and output of a function in a two-column table."),
    ("stacks", "Push and pop five cards by hand to see last in, first out."),
    ("queues", "Line up five items and remove them from the front one by one."),
    ("linked lists", "Draw boxes and arrows, then redraw them after inserting a node."),
    ("trees", "Draw a small tree and label the root, parent and children."),
    ("SQL joins", "Write two tiny tables and match their rows by hand first."),
    ("variables", "Write a variable name on a card and change the value inside."),
    ("conditionals", "List three inputs and trace which branch each one takes."),
    ("algebra", "Solve one step at a time and check by substituting the answer."),
    ("statistics", "Calculate the mean of five numbers by hand before using code."),
]

HELD_OUT_TOPICS: list[str] = [
    "recursion",
    "matrices",
    "binary search",
    "hash tables",
    "pointers",
    "dynamic programming",
    "graph traversal",
    "normalization",
    "regular expressions",
    "big-O notation",
]

TRAINING_LOSS_HISTORY = pd.DataFrame(
    {
        "Epoch": [1, 2, 3, 4, 5],
        "Mean Loss": [4.947, 4.588, 4.476, 4.174, 3.774],
    }
)


def inject_styles() -> None:
    """Apply clean, theme-adaptive editorial styling across the application."""
    st.markdown(
        """
        <style>
            .block-container {
                max-width: 1320px;
                padding-top: 1.8rem;
                padding-bottom: 3.5rem;
            }
            #MainMenu {visibility: hidden;}
            footer {visibility: hidden;}

            [data-testid="stAppViewContainer"] {
                background: linear-gradient(180deg, #f7f8ff 0%, #f8fafc 42%, #f8fafc 100%);
            }
            [data-testid="stSidebar"] {
                background: linear-gradient(180deg, #eef2ff 0%, #f8faff 42%, #ffffff 100%);
                border-right: 1px solid rgba(99, 102, 241, 0.12);
            }
            h1, h2, h3 {
                letter-spacing: -0.025em;
            }

            .st-hero {
                position: relative;
                overflow: hidden;
                border: 1px solid rgba(99, 102, 241, 0.18);
                border-left: 4px solid #4F46E5;
                border-radius: 20px;
                padding: 1.7rem 1.9rem;
                margin-bottom: 1.5rem;
                background: linear-gradient(
                    120deg,
                    rgba(238, 242, 255, 0.98) 0%,
                    rgba(255, 255, 255, 0.96) 58%,
                    rgba(245, 243, 255, 0.9) 100%
                );
                box-shadow: 0 12px 32px rgba(43, 53, 110, 0.08);
            }
            .st-hero::after {
                content: "";
                position: absolute;
                z-index: 0;
                top: -150px;
                right: -80px;
                width: 270px;
                height: 270px;
                border-radius: 50%;
                background: radial-gradient(circle, rgba(129, 140, 248, 0.18), transparent 68%);
                pointer-events: none;
            }
            .st-hero-top {
                position: relative;
                z-index: 1;
                display: flex;
                flex-wrap: wrap;
                align-items: flex-start;
                justify-content: space-between;
                gap: 1rem;
            }
            .st-eyebrow {
                font-size: 0.72rem;
                font-weight: 700;
                letter-spacing: 0.08em;
                text-transform: uppercase;
                color: var(--primary-color);
                margin-bottom: 0.35rem;
            }
            .st-hero-title {
                font-size: clamp(2rem, 3.5vw, 2.65rem);
                font-weight: 750;
                line-height: 1.2;
                letter-spacing: -0.04em;
                margin: 0;
                color: var(--text-color);
            }
            .st-hero-sub {
                font-size: 0.94rem;
                line-height: 1.5;
                opacity: 0.78;
                margin: 0.4rem 0 0 0;
                max-width: 680px;
            }
            .st-chip-row {
                display: flex;
                flex-wrap: wrap;
                gap: 0.5rem;
                align-items: center;
                margin-top: 0.15rem;
            }
            .st-chip {
                display: inline-flex;
                align-items: center;
                gap: 0.4rem;
                font-size: 0.76rem;
                font-weight: 600;
                padding: 0.32rem 0.7rem;
                border-radius: 999px;
                border: 1px solid rgba(99, 102, 241, 0.16);
                background: rgba(255, 255, 255, 0.86);
                color: var(--text-color);
                white-space: nowrap;
                box-shadow: 0 2px 6px rgba(30, 41, 59, 0.04);
            }
            .st-dot {
                width: 8px;
                height: 8px;
                border-radius: 50%;
                display: inline-block;
            }
            .st-dot-ok { background-color: #10B981; }
            .st-dot-warn { background-color: #F59E0B; }
            .st-dot-info { background-color: #6366F1; }

            .tip-card {
                border: 1px solid rgba(99, 102, 241, 0.16);
                border-left: 4px solid var(--primary-color);
                border-radius: 16px;
                padding: 1.35rem 1.5rem;
                background: var(--secondary-background-color);
                margin: 0.75rem 0 1.1rem 0;
                box-shadow: 0 8px 24px rgba(15, 23, 42, 0.06);
            }
            .tip-card-base {
                border-left-color: #64748B;
                border-color: rgba(100, 116, 139, 0.2);
            }
            .tip-card-header {
                display: flex;
                flex-wrap: wrap;
                align-items: center;
                justify-content: space-between;
                gap: 0.5rem;
                margin-bottom: 0.75rem;
            }
            .tip-badge {
                font-size: 0.73rem;
                font-weight: 700;
                letter-spacing: 0.04em;
                text-transform: uppercase;
                padding: 0.22rem 0.6rem;
                border-radius: 6px;
                background: rgba(79, 70, 229, 0.11);
                color: var(--primary-color);
            }
            .tip-badge-base {
                background: rgba(100, 116, 139, 0.14);
                color: var(--text-color);
                opacity: 0.85;
            }
            .tip-meta {
                font-size: 0.78rem;
                opacity: 0.68;
                font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
            }
            .tip-body {
                font-size: 1.08rem;
                line-height: 1.65;
                font-weight: 500;
                color: var(--text-color);
                margin: 0.25rem 0 0 0;
                white-space: pre-wrap;
            }
            .tip-empty {
                font-style: italic;
                opacity: 0.72;
            }

            .section-kicker {
                font-size: 0.75rem;
                font-weight: 700;
                letter-spacing: 0.06em;
                text-transform: uppercase;
                opacity: 0.65;
                margin: 0.2rem 0 0.55rem 0.1rem;
                color: #4F46E5;
            }
            .spec-row {
                display: flex;
                justify-content: space-between;
                gap: 1rem;
                padding: 0.52rem 0;
                border-bottom: 1px solid rgba(148, 163, 184, 0.2);
                font-size: 0.88rem;
            }
            .spec-row:last-child {
                border-bottom: none;
            }
            .spec-key {
                opacity: 0.72;
                font-weight: 500;
            }
            .spec-val {
                font-weight: 600;
                text-align: right;
                font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
                font-size: 0.84rem;
            }

            .sidebar-meta {
                border: 1px solid rgba(99, 102, 241, 0.16);
                border-radius: 14px;
                padding: 1rem 1.05rem;
                background: rgba(255, 255, 255, 0.76);
                font-size: 0.82rem;
                line-height: 1.55;
                box-shadow: 0 4px 14px rgba(30, 41, 59, 0.04);
            }
            [data-testid="stMetric"] {
                border: 1px solid rgba(99, 102, 241, 0.15);
                border-radius: 16px;
                padding: 1rem 1.1rem;
                background: linear-gradient(145deg, #ffffff, #f8f9ff);
                box-shadow: 0 6px 18px rgba(30, 41, 59, 0.045);
            }
            [data-testid="stTabs"] [role="tablist"] {
                gap: 0.3rem;
                padding: 0.35rem;
                border: 1px solid rgba(99, 102, 241, 0.12);
                border-radius: 14px;
                background: rgba(238, 242, 255, 0.72);
            }
            [data-testid="stTabs"] button[role="tab"] {
                min-height: 2.7rem;
                border-radius: 10px;
                transition: background 160ms ease, box-shadow 160ms ease;
            }
            [data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
                background: #ffffff;
                box-shadow: 0 2px 8px rgba(30, 41, 59, 0.08);
            }
            .stButton > button,
            .stDownloadButton > button {
                min-height: 2.65rem;
                border-radius: 10px;
                font-weight: 600;
                transition: transform 160ms ease, box-shadow 160ms ease;
            }
            .stButton > button:hover,
            .stDownloadButton > button:hover {
                transform: translateY(-1px);
                box-shadow: 0 5px 14px rgba(79, 70, 229, 0.14);
            }
            button[data-testid="stBaseButton-primary"] {
                border: 0;
                background: linear-gradient(135deg, #4F46E5, #6D5CE8);
                color: #ffffff;
            }
            button[data-testid="stBaseButton-primary"]:disabled {
                background: #e2e8f0;
                color: #64748b;
                box-shadow: none;
                opacity: 1;
            }
            div[data-baseweb="input"] > div {
                border-radius: 11px;
                transition: border-color 160ms ease, box-shadow 160ms ease;
            }
            div[data-baseweb="input"]:focus-within > div {
                border-color: #6366F1;
                box-shadow: 0 0 0 3px rgba(99, 102, 241, 0.14);
            }
            @media (max-width: 768px) {
                .block-container {
                    padding-top: 1rem;
                }
                .st-hero {
                    padding: 1.25rem;
                    border-radius: 16px;
                }
                .st-chip-row {
                    gap: 0.4rem;
                }
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def discover_model_folder(custom_path: str = "") -> Path | None:
    """Locate a valid exported model directory containing config.json."""
    candidates: list[Path] = []
    if custom_path.strip():
        candidates.append(Path(custom_path.strip()).expanduser())
    candidates.extend(
        [
            APP_DIR / "lab_outputs" / "study_tip_gpt2",
            APP_DIR / "study_tip_gpt2",
            Path.cwd() / "lab_outputs" / "study_tip_gpt2",
            Path.cwd() / "study_tip_gpt2",
        ]
    )
    seen: set[Path] = set()
    for path in candidates:
        resolved = path.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        if resolved.is_dir() and (resolved / "config.json").exists():
            return resolved
    return None


def discover_model_zip() -> Path | None:
    """Locate an unextracted study_tip_gpt2.zip archive beside the app."""
    for path in (
        APP_DIR / "study_tip_gpt2.zip",
        APP_DIR / "lab_outputs" / "study_tip_gpt2.zip",
        Path.cwd() / "study_tip_gpt2.zip",
    ):
        if path.is_file():
            return path
    return None


def discover_eval_csv() -> Path | None:
    """Prefer the scored held-out results, then fall back to raw outputs."""
    for path in (
        APP_DIR / "lab_outputs" / "heldout_outputs.csv",
        APP_DIR / "lab_outputs" / "evaluation_raw.csv",
        APP_DIR / "heldout_outputs.csv",
        APP_DIR / "evaluation_raw.csv",
        Path.cwd() / "lab_outputs" / "heldout_outputs.csv",
        Path.cwd() / "lab_outputs" / "evaluation_raw.csv",
        Path.cwd() / "heldout_outputs.csv",
        Path.cwd() / "evaluation_raw.csv",
    ):
        if path.is_file():
            return path
    return None


def extract_model_zip(source: Path | io.BytesIO, target_dir: Path) -> Path:
    """Safely extract a Colab-exported study_tip_gpt2 archive into target_dir."""
    target_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(source, "r") as zf:
        members = [info for info in zf.infolist() if not info.is_dir()]
        config_candidates = [
            PurePosixPath(info.filename)
            for info in members
            if PurePosixPath(info.filename).name == "config.json"
        ]
        if not config_candidates:
            raise ValueError("Archive does not contain config.json.")

        # Support both root-level archives (Colab shutil.make_archive) and nested folders.
        prefix_parts = config_candidates[0].parts[:-1]
        resolved_root = target_dir.resolve()

        for info in members:
            member_path = PurePosixPath(info.filename)
            if member_path.is_absolute() or ".." in member_path.parts:
                raise ValueError(f"Unsafe path detected inside archive: {info.filename}")
            if prefix_parts and member_path.parts[: len(prefix_parts)] != prefix_parts:
                continue
            rel_parts = member_path.parts[len(prefix_parts) :]
            if not rel_parts:
                continue
            dest = (resolved_root / Path(*rel_parts)).resolve()
            if resolved_root not in dest.parents and dest != resolved_root:
                raise ValueError(f"Unsafe extraction destination: {info.filename}")
            dest.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src_f, open(dest, "wb") as dst_f:
                dst_f.write(src_f.read())

    if not (target_dir / "config.json").exists():
        raise ValueError("Extraction completed, but config.json was not found.")
    return target_dir


def get_compute_device() -> torch.device:
    """Return CUDA when available, otherwise CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@st.cache_resource(show_spinner=False)
def load_local_model(folder: str):
    """Load the fine-tuned local tokenizer and model weights once per session."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = get_compute_device()
    tok = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    net = AutoModelForCausalLM.from_pretrained(folder, local_files_only=True).to(device).eval()
    return tok, net, str(device).upper()


@st.cache_resource(show_spinner=False)
def load_base_model(model_id: str = BASE_MODEL_ID):
    """Load base GPT-2 weights for side-by-side comparison."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = get_compute_device()
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    net = AutoModelForCausalLM.from_pretrained(model_id).to(device).eval()
    return tok, net


def generate_tip(
    tokenizer,
    model,
    topic: str,
    *,
    do_sample: bool,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
) -> dict[str, object]:
    """Run inference using the exact training prompt format and return diagnostics."""
    prompt = f"Topic: {topic.strip()}\nStudy tip:"
    model_device = next(model.parameters()).device
    inputs = tokenizer(prompt, return_tensors="pt").to(model_device)

    gen_kwargs: dict[str, object] = {
        "do_sample": do_sample,
        "max_new_tokens": int(max_new_tokens),
        "pad_token_id": tokenizer.eos_token_id,
    }
    if do_sample:
        gen_kwargs["temperature"] = float(temperature)
        gen_kwargs["top_p"] = float(top_p)

    t0 = time.perf_counter()
    with torch.inference_mode():
        output = model.generate(**inputs, **gen_kwargs)
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    input_len = int(inputs.input_ids.shape[1])
    generated_ids = output[0, input_len:]
    tip = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()

    return {
        "tip": tip,
        "prompt": prompt,
        "input_tokens": input_len,
        "output_tokens": int(generated_ids.shape[0]),
        "latency_ms": latency_ms,
    }


def build_default_eval_df() -> pd.DataFrame:
    """Create a blank instructor rubric DataFrame seeded with the 10 held-out topics."""
    return pd.DataFrame(
        [
            {
                "Topic": topic,
                "Model": "Adapted",
                "Output": "",
                "Relevance": None,
                "Readability": None,
                "Usefulness": None,
                "Notes": "",
            }
            for topic in HELD_OUT_TOPICS
        ]
    )


def normalize_eval_df(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure uploaded or loaded evaluation CSVs have all expected rubric columns."""
    expected = ["Topic", "Model", "Output", "Relevance", "Readability", "Usefulness", "Notes"]
    clean = df.copy()
    for col in expected:
        if col not in clean.columns:
            clean[col] = "" if col in {"Topic", "Model", "Output", "Notes"} else None
    clean = clean[expected]
    for score_col in ("Relevance", "Readability", "Usefulness"):
        clean[score_col] = pd.to_numeric(clean[score_col], errors="coerce")
    clean["Notes"] = clean["Notes"].fillna("").astype(str)
    clean["Output"] = clean["Output"].fillna("").astype(str)
    return clean


def init_session_state() -> None:
    """Initialize persistent UI state across reruns."""
    defaults = {
        "topic_input": "",
        "custom_model_path": "",
        "last_result": None,
        "history": [],
        "eval_df": None,
        "eval_version": 0,
        "last_eval_upload_id": None,
        "eval_source_label": "Held-out template (10 topics)",
        "held_out_pill": None,
        "train_pill": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

    if st.session_state.eval_df is None:
        csv_path = discover_eval_csv()
        if csv_path is not None:
            st.session_state.eval_df = normalize_eval_df(pd.read_csv(csv_path))
            st.session_state.eval_source_label = f"Loaded from {csv_path.name}"
        else:
            st.session_state.eval_df = build_default_eval_df()


def _on_select_held_out() -> None:
    choice = st.session_state.get("held_out_pill")
    if choice:
        st.session_state["topic_input"] = choice
        st.session_state["train_pill"] = None


def _on_select_train_topic() -> None:
    choice = st.session_state.get("train_pill")
    if choice:
        st.session_state["topic_input"] = choice
        st.session_state["held_out_pill"] = None


def render_header(model_folder: Path | None, device_label: str, decoding_label: str) -> None:
    """Render the compact project header with live system status indicators."""
    if model_folder is not None:
        model_chip = '<span class="st-chip"><span class="st-dot st-dot-ok"></span>Adapted GPT-2 Ready</span>'
    else:
        model_chip = '<span class="st-chip"><span class="st-dot st-dot-warn"></span>Model Weights Needed</span>'

    st.markdown(
        f"""
        <div class="st-hero">
            <div class="st-hero-top">
                <div>
                    <div class="st-eyebrow">{html.escape(PROJECT_META['course'])} · {html.escape(PROJECT_META['program'])}</div>
                    <h1 class="st-hero-title">Study Tip Studio</h1>
                    <p class="st-hero-sub">
                        Generate concise, beginner-friendly study actions from a fine-tuned GPT-2 checkpoint,
                        compare against base GPT-2, and score held-out topics using the instructor rubric.
                    </p>
                </div>
                <div class="st-chip-row">
                    {model_chip}
                    <span class="st-chip"><span class="st-dot st-dot-info"></span>{html.escape(device_label)}</span>
                    <span class="st-chip">{html.escape(decoding_label)}</span>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar() -> dict[str, object]:
    """Render model configuration, archive setup, and decoding parameter controls."""
    with st.sidebar:
        st.markdown("### :material/tune: Control Panel")

        custom_path = st.text_input(
            "Model folder override (optional)",
            key="custom_model_path",
            placeholder="lab_outputs/study_tip_gpt2",
            help="Leave blank to auto-detect lab_outputs/study_tip_gpt2 beside app.py.",
        )

        model_folder = discover_model_folder(custom_path)
        zip_found = discover_model_zip()

        if model_folder is not None:
            st.success(f"Model active: `{model_folder.name}`", icon=":material/check_circle:")
            st.caption(f"Resolved path: `{model_folder}`")
        else:
            st.warning("Fine-tuned weights not found locally.", icon=":material/folder_off:")
            if zip_found is not None:
                st.info(f"Detected archive `{zip_found.name}`.")
                if st.button("Extract detected archive", width="stretch", icon=":material/unarchive:"):
                    try:
                        extract_model_zip(zip_found, DEFAULT_LOCAL_TARGET)
                        st.toast("Model weights extracted successfully.", icon=":material/check_circle:")
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Extraction failed: {exc}")

        with st.expander("Upload `study_tip_gpt2.zip`", expanded=(model_folder is None)):
            uploaded_zip = st.file_uploader(
                "Colab-exported model archive",
                type=["zip"],
                help="Upload the study_tip_gpt2.zip file created in the final cell of the Capstone notebook.",
            )
            if uploaded_zip is not None and st.button(
                "Install Uploaded Weights",
                type="primary",
                width="stretch",
                icon=":material/download_done:",
            ):
                try:
                    extract_model_zip(io.BytesIO(uploaded_zip.getvalue()), DEFAULT_LOCAL_TARGET)
                    st.cache_resource.clear()
                    st.toast("Model weights installed to lab_outputs/study_tip_gpt2.", icon=":material/check_circle:")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Could not extract zip: {exc}")

        st.divider()
        st.markdown("### :material/settings: Decoding Settings")

        decoding_mode = st.segmented_control(
            "Decoding Strategy",
            options=["Greedy", "Sampled"],
            default="Greedy",
            width="stretch",
            help="Greedy (do_sample=False) matches the deterministic notebook evaluation.",
        )
        if decoding_mode is None:
            decoding_mode = "Greedy"

        do_sample = decoding_mode == "Sampled"
        temperature = 0.7
        top_p = 0.9
        if do_sample:
            temperature = st.slider("Temperature", min_value=0.1, max_value=1.2, value=0.7, step=0.05)
            top_p = st.slider("Top-p (Nucleus)", min_value=0.5, max_value=1.0, value=0.9, step=0.05)

        max_new_tokens = st.slider(
            "Max New Tokens",
            min_value=15,
            max_value=120,
            value=45,
            step=5,
            help="Notebook baseline uses 45 tokens.",
        )

        compare_base = st.toggle(
            "Compare with Base GPT-2",
            value=False,
            help="Loads base openai-community/gpt2 side-by-side (requires local HF cache or network).",
        )
        show_diagnostics = st.toggle("Show Prompt Diagnostics", value=True)

        st.divider()
        st.markdown(
            f"""
            <div class="sidebar-meta">
                <strong>Capstone Metadata</strong><br>
                Student: <strong>{html.escape(PROJECT_META['author'])}</strong><br>
                Roll No: <code>{html.escape(PROJECT_META['roll_no'])}</code><br>
                Date: {html.escape(PROJECT_META['date'])}<br>
                Adaptation: Last block <code>h[-1]</code> · {PROJECT_META['epochs']} epochs
            </div>
            """,
            unsafe_allow_html=True,
        )

    return {
        "model_folder": model_folder,
        "decoding_mode": decoding_mode,
        "do_sample": do_sample,
        "temperature": temperature,
        "top_p": top_p,
        "max_new_tokens": max_new_tokens,
        "compare_base": compare_base,
        "show_diagnostics": show_diagnostics,
    }


def render_tip_card(
    *,
    title: str,
    badge_text: str,
    tip_text: str,
    latency_ms: float | None,
    token_count: int | None,
    is_base: bool = False,
) -> None:
    """Render an elevated study tip output card with clean metadata."""
    card_cls = "tip-card tip-card-base" if is_base else "tip-card"
    badge_cls = "tip-badge tip-badge-base" if is_base else "tip-badge"
    meta_parts = []
    if token_count is not None:
        meta_parts.append(f"{token_count} tok")
    if latency_ms is not None:
        meta_parts.append(f"{latency_ms:.1f} ms")
    meta_html = " · ".join(meta_parts)

    if tip_text:
        body_html = f'<div class="tip-body">{html.escape(tip_text)}</div>'
    else:
        body_html = '<div class="tip-body tip-empty">No text was generated. Try a more specific topic or increase Max New Tokens.</div>'

    st.markdown(
        f"""
        <div class="{card_cls}">
            <div class="tip-card-header">
                <span class="{badge_cls}">{html.escape(badge_text)} · {html.escape(title)}</span>
                <span class="tip-meta">{html.escape(meta_html)}</span>
            </div>
            {body_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_setup_callout() -> None:
    """Display an actionable, non-blocking setup card when weights are missing."""
    with st.container(border=True):
        st.markdown("#### :material/inventory_2: Connect Your Fine-Tuned Model Weights")
        st.markdown(
            "The app could not find `lab_outputs/study_tip_gpt2/config.json` locally yet. "
            "All evaluation tools, training metrics, and dataset views remain available below—connect weights to enable live inference:"
        )
        col1, col2 = st.columns(2)
        with col1:
            st.markdown(
                "**Option A — Extract Colab Zip**\n"
                "Use the **Upload `study_tip_gpt2.zip`** panel in the sidebar to install your Colab export automatically."
            )
        with col2:
            st.markdown(
                "**Option B — Place Export Folder**\n"
                "Place the `study_tip_gpt2` folder at `lab_outputs/study_tip_gpt2` beside `app.py`."
            )


def append_to_review_table(topic: str, model_label: str, output_text: str) -> None:
    """Add or update a row in the instructor review table from a live generation."""
    df: pd.DataFrame = st.session_state.eval_df.copy()
    mask = (df["Topic"].str.lower() == topic.lower()) & (df["Model"] == model_label)
    if mask.any():
        idx = df.index[mask][0]
        df.loc[idx, "Output"] = output_text
    else:
        new_row = pd.DataFrame(
            [
                {
                    "Topic": topic,
                    "Model": model_label,
                    "Output": output_text,
                    "Relevance": None,
                    "Readability": None,
                    "Usefulness": None,
                    "Notes": "",
                }
            ]
        )
        df = pd.concat([df, new_row], ignore_index=True)
    st.session_state.eval_df = df
    st.session_state.eval_version += 1


def render_generator_tab(cfg: dict[str, object]) -> None:
    """Render the interactive Study Tip Generator workspace."""
    model_folder: Path | None = cfg["model_folder"]  # type: ignore[assignment]
    if model_folder is None:
        render_setup_callout()

    col_left, col_right = st.columns([3, 2], gap="large")
    with col_left:
        st.markdown('<div class="section-kicker">Held-Out Test Topics (Unseen During Training)</div>', unsafe_allow_html=True)
        st.pills(
            "Held-Out Topics",
            options=HELD_OUT_TOPICS,
            key="held_out_pill",
            on_change=_on_select_held_out,
            label_visibility="collapsed",
        )
    with col_right:
        st.markdown('<div class="section-kicker">Sample Training Topics</div>', unsafe_allow_html=True)
        st.pills(
            "Training Topics",
            options=[pair[0] for pair in TRAIN_PAIRS[:6]],
            key="train_pill",
            on_change=_on_select_train_topic,
            label_visibility="collapsed",
        )

    with st.form("tip_generator_form", border=True):
        input_col, btn_col = st.columns([4, 1], vertical_alignment="bottom")
        with input_col:
            topic = st.text_input(
                "Study Topic",
                key="topic_input",
                max_chars=120,
                placeholder="Enter a concept (e.g., binary search, recursion, SQL joins, big-O notation)",
            )
        with btn_col:
            submitted = st.form_submit_button(
                "Generate Tip",
                type="primary",
                icon=":material/auto_awesome:",
                width="stretch",
                disabled=(model_folder is None),
            )

    if submitted:
        cleaned = topic.strip()
        if not cleaned:
            st.warning("Enter a study topic first or select one of the topic chips above.", icon=":material/warning:")
        elif model_folder is not None:
            try:
                with st.spinner("Loading model & generating study tip..."):
                    tok, net, _ = load_local_model(str(model_folder))
                    adapted_res = generate_tip(
                        tok,
                        net,
                        cleaned,
                        do_sample=bool(cfg["do_sample"]),
                        max_new_tokens=int(cfg["max_new_tokens"]),
                        temperature=float(cfg["temperature"]),
                        top_p=float(cfg["top_p"]),
                    )
                    base_res = None
                    base_error = None
                    if cfg["compare_base"]:
                        try:
                            base_tok, base_net = load_base_model(BASE_MODEL_ID)
                            base_res = generate_tip(
                                base_tok,
                                base_net,
                                cleaned,
                                do_sample=bool(cfg["do_sample"]),
                                max_new_tokens=int(cfg["max_new_tokens"]),
                                temperature=float(cfg["temperature"]),
                                top_p=float(cfg["top_p"]),
                            )
                        except Exception as exc:
                            base_error = str(exc)

                record = {
                    "timestamp": datetime.now().strftime("%H:%M:%S"),
                    "topic": cleaned,
                    "decoding": str(cfg["decoding_mode"]),
                    "adapted": adapted_res,
                    "base": base_res,
                    "base_error": base_error,
                }
                st.session_state.last_result = record
                st.session_state.history.insert(
                    0,
                    {
                        "Time": record["timestamp"],
                        "Topic": cleaned,
                        "Decoding": record["decoding"],
                        "Adapted Tip": adapted_res["tip"],
                        "Base Tip": base_res["tip"] if base_res else "",
                        "Tokens": adapted_res["output_tokens"],
                        "Latency (ms)": adapted_res["latency_ms"],
                    },
                )
            except Exception as exc:
                st.error(f"Inference failed: {exc}", icon=":material/error:")

    result = st.session_state.last_result
    if result is not None:
        st.markdown(f"#### Generated Output for `{result['topic']}`")
        if result["base"] is not None:
            c1, c2 = st.columns(2, gap="medium")
            with c1:
                render_tip_card(
                    title="Adapted GPT-2",
                    badge_text="Fine-Tuned",
                    tip_text=result["adapted"]["tip"],
                    latency_ms=result["adapted"]["latency_ms"],
                    token_count=result["adapted"]["output_tokens"],
                    is_base=False,
                )
            with c2:
                render_tip_card(
                    title="Base GPT-2",
                    badge_text="Zero-Shot Base",
                    tip_text=result["base"]["tip"],
                    latency_ms=result["base"]["latency_ms"],
                    token_count=result["base"]["output_tokens"],
                    is_base=True,
                )
        else:
            render_tip_card(
                title="Adapted GPT-2",
                badge_text=f"Fine-Tuned · {result['decoding']}",
                tip_text=result["adapted"]["tip"],
                latency_ms=result["adapted"]["latency_ms"],
                token_count=result["adapted"]["output_tokens"],
                is_base=False,
            )
            if result.get("base_error"):
                st.info(
                    f"Base GPT-2 comparison unavailable offline/without cache ({result['base_error']}).",
                    icon=":material/info:",
                )

        action_cols = st.columns([1.6, 1.6, 2.8])
        with action_cols[0]:
            if st.button("Send to Instructor Rubric", icon=":material/playlist_add:", width="stretch"):
                append_to_review_table(result["topic"], "Adapted", result["adapted"]["tip"])
                if result["base"] is not None:
                    append_to_review_table(result["topic"], "Base", result["base"]["tip"])
                st.toast("Added to Instructor Review & Rubric tab.", icon=":material/check_circle:")
        with action_cols[1]:
            st.download_button(
                "Download Tip (.txt)",
                data=f"Topic: {result['topic']}\nModel: Adapted GPT-2\nStudy tip: {result['adapted']['tip']}\n",
                file_name=f"study_tip_{result['topic'].lower().replace(' ', '_')}.txt",
                mime="text/plain",
                icon=":material/download:",
                width="stretch",
            )

        if cfg["show_diagnostics"]:
            with st.expander("Prompt & Tokenization Diagnostics", expanded=False):
                d1, d2 = st.columns([2, 1])
                with d1:
                    st.caption("Exact Prompt Sent to Model")
                    st.code(result["adapted"]["prompt"], language="text")
                with d2:
                    st.caption("Inference Telemetry")
                    st.markdown(
                        f"""
                        <div class="spec-row"><span class="spec-key">Input tokens</span><span class="spec-val">{result['adapted']['input_tokens']}</span></div>
                        <div class="spec-row"><span class="spec-key">Generated tokens</span><span class="spec-val">{result['adapted']['output_tokens']}</span></div>
                        <div class="spec-row"><span class="spec-key">Latency</span><span class="spec-val">{result['adapted']['latency_ms']} ms</span></div>
                        <div class="spec-row"><span class="spec-key">Decoding</span><span class="spec-val">{html.escape(result['decoding'])}</span></div>
                        """,
                        unsafe_allow_html=True,
                    )

    if st.session_state.history:
        with st.expander(f"Session History ({len(st.session_state.history)})", expanded=False):
            hist_df = pd.DataFrame(st.session_state.history)
            st.dataframe(hist_df, width="stretch", hide_index=True)
            h_col1, h_col2 = st.columns([1, 4])
            with h_col1:
                if st.button("Clear History", icon=":material/delete_sweep:", width="stretch"):
                    st.session_state.history = []
                    st.session_state.last_result = None
                    st.rerun()
            with h_col2:
                st.download_button(
                    "Export Session History (.csv)",
                    data=hist_df.to_csv(index=False).encode("utf-8"),
                    file_name="study_tip_session_history.csv",
                    mime="text/csv",
                    icon=":material/table_view:",
                )


def render_review_tab(cfg: dict[str, object]) -> None:
    """Render the Instructor Rubric & Batch Held-Out Evaluation workbench."""
    model_folder: Path | None = cfg["model_folder"]  # type: ignore[assignment]

    st.markdown(
        "Score generated outputs from **0 to 2** on **Relevance**, **Readability**, and **Usefulness** "
        "(maximum **6 points** per tip), matching Stage 4 of the Capstone evaluation protocol."
    )

    top_a, top_b, top_c = st.columns([2, 1.5, 1.5], vertical_alignment="bottom")
    with top_a:
        uploaded_csv = st.file_uploader(
            "Load `evaluation_raw.csv` (from Colab or previous session)",
            type=["csv"],
            key="eval_csv_upload",
        )
        if uploaded_csv is not None:
            upload_token = f"{uploaded_csv.name}:{uploaded_csv.size}:{uploaded_csv.file_id}"
            if upload_token != st.session_state.last_eval_upload_id:
                try:
                    loaded_df = normalize_eval_df(pd.read_csv(uploaded_csv))
                    st.session_state.eval_df = loaded_df
                    st.session_state.eval_version += 1
                    st.session_state.last_eval_upload_id = upload_token
                    st.session_state.eval_source_label = f"Uploaded: {uploaded_csv.name}"
                    st.toast("Evaluation CSV loaded.", icon=":material/check_circle:")
                except Exception as exc:
                    st.error(f"Invalid CSV format: {exc}")

    with top_b:
        run_batch = st.button(
            "Generate All 10 Held-Out Tips",
            type="primary",
            icon=":material/play_arrow:",
            width="stretch",
            disabled=(model_folder is None),
            help="Runs deterministic greedy decoding on all 10 held-out topics using the loaded fine-tuned model.",
        )
    with top_c:
        if st.button("Reset to 10 Held-Out Template", icon=":material/restart_alt:", width="stretch"):
            st.session_state.eval_df = build_default_eval_df()
            st.session_state.eval_version += 1
            st.session_state.eval_source_label = "Held-out template (10 topics)"
            st.rerun()

    if run_batch and model_folder is not None:
        tok, net, _ = load_local_model(str(model_folder))
        rows = []
        progress = st.progress(0.0, text="Evaluating held-out topics...")
        total_items = len(HELD_OUT_TOPICS)
        for idx, topic in enumerate(HELD_OUT_TOPICS, start=1):
            res = generate_tip(
                tok,
                net,
                topic,
                do_sample=False,
                max_new_tokens=int(cfg["max_new_tokens"]),
                temperature=float(cfg["temperature"]),
                top_p=float(cfg["top_p"]),
            )
            rows.append(
                {
                    "Topic": topic,
                    "Model": "Adapted",
                    "Output": res["tip"],
                    "Relevance": None,
                    "Readability": None,
                    "Usefulness": None,
                    "Notes": "",
                }
            )
            progress.progress(idx / total_items, text=f"Generated {idx}/{total_items}: {topic}")
        progress.empty()
        st.session_state.eval_df = pd.DataFrame(rows)
        st.session_state.eval_version += 1
        st.session_state.eval_source_label = "Live batch run (Adapted GPT-2 · Greedy)"
        st.toast("Completed held-out evaluation batch.", icon=":material/check_circle:")

    st.caption(f"Active dataset: **{st.session_state.eval_source_label}**")

    edited_df = st.data_editor(
        st.session_state.eval_df,
        width="stretch",
        hide_index=True,
        num_rows="dynamic",
        column_config={
            "Topic": st.column_config.TextColumn("Topic", width="medium", required=True),
            "Model": st.column_config.SelectboxColumn("Model", options=["Adapted", "Base"], width="small"),
            "Output": st.column_config.TextColumn("Generated Study Tip", width="large"),
            "Relevance": st.column_config.NumberColumn("Relevance (0–2)", min_value=0, max_value=2, step=1),
            "Readability": st.column_config.NumberColumn("Readability (0–2)", min_value=0, max_value=2, step=1),
            "Usefulness": st.column_config.NumberColumn("Usefulness (0–2)", min_value=0, max_value=2, step=1),
            "Notes": st.column_config.TextColumn("Reviewer Notes", width="medium"),
        },
        key=f"rubric_editor_{st.session_state.eval_version}",
    )
    st.session_state.eval_df = edited_df

    scored = edited_df.copy()
    for col in ("Relevance", "Readability", "Usefulness"):
        scored[col] = pd.to_numeric(scored[col], errors="coerce")
    scored["Total"] = scored[["Relevance", "Readability", "Usefulness"]].sum(axis=1, min_count=3)
    fully_scored = scored.dropna(subset=["Total"])

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Rows", len(scored))
    m2.metric("Scored Rows", len(fully_scored))
    m3.metric(
        "Mean Total (/6)",
        f"{fully_scored['Total'].mean():.2f}" if not fully_scored.empty else "—",
    )
    weak_count = int((fully_scored["Total"] <= 2).sum()) if not fully_scored.empty else 0
    m4.metric("Needs Failure Analysis (<=2)", weak_count)

    if not fully_scored.empty and fully_scored["Model"].nunique() >= 1:
        summary = (
            fully_scored.groupby("Model", as_index=False)[["Relevance", "Readability", "Usefulness", "Total"]]
            .mean()
            .melt(id_vars="Model", var_name="Criterion", value_name="Mean Score")
        )
        chart = (
            alt.Chart(summary)
            .mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5)
            .encode(
                x=alt.X("Criterion:N", sort=["Relevance", "Readability", "Usefulness", "Total"], title=None),
                y=alt.Y("Mean Score:Q", title="Mean Rubric Score"),
                color=alt.Color(
                    "Model:N",
                    scale=alt.Scale(domain=["Adapted", "Base"], range=["#4F46E5", "#94A3B8"]),
                ),
                xOffset="Model:N",
                tooltip=["Model:N", "Criterion:N", alt.Tooltip("Mean Score:Q", format=".2f")],
            )
            .properties(height=250, title="Mean Rubric Breakdown by Model")
        )
        st.altair_chart(chart, width="stretch")

    st.download_button(
        "Export Scored Rubric (.csv)",
        data=scored.to_csv(index=False).encode("utf-8"),
        file_name="evaluation_scored.csv",
        mime="text/csv",
        icon=":material/download:",
    )


def render_overview_tab() -> None:
    """Render training telemetry, model architecture specs, and dataset split audit."""
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Training Pairs", len(TRAIN_PAIRS))
    k2.metric("Held-Out Topics", len(HELD_OUT_TOPICS))
    k3.metric("Epoch 5 Mean Loss", "3.774", delta="-1.173 vs Epoch 1", delta_color="inverse")
    k4.metric("Tuned Block", "h[-1] only", help="All other GPT-2 weights remained frozen during training.")

    c_chart, c_spec = st.columns([3, 2], gap="large")
    with c_chart:
        with st.container(border=True):
            st.markdown("#### Training Loss Progression (Notebook Run)")
            loss_chart = (
                alt.Chart(TRAINING_LOSS_HISTORY)
                .mark_line(point=alt.OverlayMarkDef(size=85, filled=True, color="#4F46E5"), color="#4F46E5", strokeWidth=3)
                .encode(
                    x=alt.X("Epoch:O", axis=alt.Axis(labelAngle=0)),
                    y=alt.Y("Mean Loss:Q", scale=alt.Scale(domain=[3.4, 5.2])),
                    tooltip=["Epoch:O", alt.Tooltip("Mean Loss:Q", format=".3f")],
                )
                .properties(height=260)
            )
            labels = (
                alt.Chart(TRAINING_LOSS_HISTORY)
                .mark_text(align="center", dy=-14, fontSize=12, fontWeight=600)
                .encode(
                    x="Epoch:O",
                    y="Mean Loss:Q",
                    text=alt.Text("Mean Loss:Q", format=".3f"),
                )
            )
            st.altair_chart(loss_chart + labels, width="stretch")

    with c_spec:
        with st.container(border=True):
            st.markdown("#### Adaptation Specification")
            specs = [
                ("Base Checkpoint", BASE_MODEL_ID),
                ("Trainable Scope", PROJECT_META["trainable_scope"]),
                ("Optimizer / LR", f"AdamW · {PROJECT_META['learning_rate']}"),
                ("Epochs / Seed", f"{PROJECT_META['epochs']} epochs · Seed {PROJECT_META['seed']}"),
                ("Loss Masking", "Prompt masked (-100), tip only"),
                ("Prompt Format", "Topic: {topic}\\nStudy tip:"),
                ("Default Decode", "Greedy (max_new_tokens=45)"),
            ]
            rows_html = "".join(
                f'<div class="spec-row"><span class="spec-key">{html.escape(k)}</span>'
                f'<span class="spec-val">{html.escape(v)}</span></div>'
                for k, v in specs
            )
            st.markdown(rows_html, unsafe_allow_html=True)

    st.markdown("#### Dataset & Split Integrity")
    train_topics_lower = {t.lower() for t, _ in TRAIN_PAIRS}
    held_topics_lower = {t.lower() for t in HELD_OUT_TOPICS}
    exact_overlap = sorted(train_topics_lower & held_topics_lower)

    if not exact_overlap:
        st.success(
            "Zero exact topic overlap verified between the 16 training pairs and 10 held-out topics.",
            icon=":material/verified:",
        )
    else:
        st.warning(f"Overlap detected: {', '.join(exact_overlap)}")

    d1, d2 = st.columns([3, 2], gap="large")
    with d1:
        st.caption("Training Pairs (16 examples)")
        train_df = pd.DataFrame(TRAIN_PAIRS, columns=["Topic", "Target Study Tip"])
        st.dataframe(train_df, width="stretch", hide_index=True, height=340)
    with d2:
        st.caption("Held-Out Topics (10 unseen test topics)")
        held_df = pd.DataFrame(
            [{"#": idx, "Held-Out Topic": topic} for idx, topic in enumerate(HELD_OUT_TOPICS, start=1)]
        )
        st.dataframe(held_df, width="stretch", hide_index=True, height=340)


def main() -> None:
    """Configure page, resolve state, and render the Study Tip Studio interface."""
    st.set_page_config(
        page_title="Study Tip Studio · GPT-2 Capstone",
        page_icon=":material/school:",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_styles()
    init_session_state()

    cfg = render_sidebar()
    device_label = str(get_compute_device()).upper()
    decoding_label = f"{cfg['decoding_mode']} · {cfg['max_new_tokens']} tok"
    render_header(cfg["model_folder"], device_label, decoding_label)  # type: ignore[arg-type]

    tab_gen, tab_review, tab_overview = st.tabs(
        [
            ":material/auto_awesome: Tip Generator",
            ":material/fact_check: Instructor Review & Rubric",
            ":material/insights: Training & Model Overview",
        ]
    )

    with tab_gen:
        render_generator_tab(cfg)
    with tab_review:
        render_review_tab(cfg)
    with tab_overview:
        render_overview_tab()


if __name__ == "__main__":
    main()
