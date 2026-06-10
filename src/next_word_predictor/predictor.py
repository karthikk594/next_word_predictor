from __future__ import annotations

import os
import pickle
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

# Keep TensorFlow/Matplotlib cache noise out of the user's home folder when the
# app runs from a sandboxed editor or terminal.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("MPLCONFIGDIR", str(Path.cwd() / ".cache" / "matplotlib"))

import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences


MODEL_FILE = "lstm_model.h5"
TOKENIZER_FILE = "tokenizer.pkl"
MAX_LEN_FILE = "max_len.pkl"
_TOKEN_RE = re.compile(r"[\w']+|[^\w\s]")


@dataclass(frozen=True)
class PredictionCandidate:
    word: str
    probability: float
    rank: int


@dataclass(frozen=True)
class Prediction:
    prompt: str
    cleaned_prompt: str
    token_count: int
    known_token_count: int
    unknown_tokens: tuple[str, ...]
    candidates: tuple[PredictionCandidate, ...]


@dataclass(frozen=True)
class ModelBundle:
    model: object
    tokenizer: object
    sequence_length: int
    vocabulary_size: int
    project_dir: Path


def clean_text(text: str) -> str:
    """Normalize spacing while keeping punctuation the tokenizer can understand."""
    return " ".join(text.strip().split())


def tokenize_for_display(text: str) -> list[str]:
    return _TOKEN_RE.findall(clean_text(text).lower())


def load_pickle(path: Path):
    with path.open("rb") as file:
        return pickle.load(file)


def resolve_sequence_length(model: object, saved_max_len: int) -> int:
    input_shape = getattr(model, "input_shape", None)
    if isinstance(input_shape, list):
        input_shape = input_shape[0]
    if input_shape and len(input_shape) >= 2 and input_shape[1]:
        return int(input_shape[1])
    return int(saved_max_len)


def load_bundle(project_dir: str | Path | None = None) -> ModelBundle:
    base_path = Path(project_dir or Path(__file__).resolve().parents[2])
    model = load_model(base_path / MODEL_FILE, compile=False)
    tokenizer = load_pickle(base_path / TOKENIZER_FILE)
    saved_max_len = int(load_pickle(base_path / MAX_LEN_FILE))
    sequence_length = resolve_sequence_length(model, saved_max_len)
    vocabulary_size = len(getattr(tokenizer, "word_index", {}) or {})

    return ModelBundle(
        model=model,
        tokenizer=tokenizer,
        sequence_length=sequence_length,
        vocabulary_size=vocabulary_size,
        project_dir=base_path,
    )


def encode_prompt(bundle: ModelBundle, prompt: str) -> tuple[np.ndarray, list[int], list[str], list[str]]:
    cleaned_prompt = clean_text(prompt)
    sequence = bundle.tokenizer.texts_to_sequences([cleaned_prompt])[0]
    sequence = sequence[-bundle.sequence_length :]
    padded = pad_sequences([sequence], maxlen=bundle.sequence_length, padding="pre", truncating="pre")

    display_tokens = tokenize_for_display(cleaned_prompt)
    word_index = getattr(bundle.tokenizer, "word_index", {}) or {}
    unknown_tokens = [token for token in display_tokens if token.isalpha() and token not in word_index]
    known_tokens = [token for token in display_tokens if token in word_index]
    return padded, sequence, known_tokens, unknown_tokens


def apply_temperature(probabilities: np.ndarray, temperature: float) -> np.ndarray:
    temperature = max(float(temperature), 0.05)
    adjusted = np.asarray(probabilities, dtype=np.float64).copy()
    adjusted[~np.isfinite(adjusted)] = 0.0
    adjusted = np.maximum(adjusted, 0.0)
    if adjusted.size:
        adjusted[0] = 0.0
    total = adjusted.sum()
    if total <= 0:
        return adjusted

    adjusted = adjusted / total
    if abs(temperature - 1.0) < 1e-9:
        return adjusted

    log_probs = np.log(np.maximum(adjusted, 1e-12)) / temperature
    log_probs -= np.max(log_probs)
    adjusted = np.exp(log_probs)
    adjusted[0] = 0.0
    adjusted_sum = adjusted.sum()
    return adjusted / adjusted_sum if adjusted_sum > 0 else adjusted


def top_candidates(bundle: ModelBundle, probabilities: np.ndarray, top_k: int) -> tuple[PredictionCandidate, ...]:
    index_word = getattr(bundle.tokenizer, "index_word", {}) or {}
    top_k = max(1, min(int(top_k), 25))
    probabilities = np.asarray(probabilities).reshape(-1)
    probabilities = probabilities.copy()
    if probabilities.size:
        probabilities[0] = 0.0

    sorted_indices = np.argsort(probabilities)[::-1]
    candidates: list[PredictionCandidate] = []
    for index in sorted_indices:
        word = index_word.get(int(index))
        if not word:
            continue
        candidates.append(
            PredictionCandidate(
                word=word,
                probability=float(probabilities[index]),
                rank=len(candidates) + 1,
            )
        )
        if len(candidates) >= top_k:
            break
    return tuple(candidates)


def predict_next_words(
    bundle: ModelBundle,
    prompt: str,
    top_k: int = 5,
    temperature: float = 1.0,
) -> Prediction:
    cleaned_prompt = clean_text(prompt)
    if not cleaned_prompt:
        raise ValueError("Enter a few words before predicting the next word.")

    padded, sequence, known_tokens, unknown_tokens = encode_prompt(bundle, cleaned_prompt)
    raw_probabilities = bundle.model.predict(padded, verbose=0)[0]
    probabilities = apply_temperature(raw_probabilities, temperature)
    candidates = top_candidates(bundle, probabilities, top_k)

    if not candidates:
        raise ValueError("The model did not return any vocabulary candidates for this prompt.")

    return Prediction(
        prompt=prompt,
        cleaned_prompt=cleaned_prompt,
        token_count=len(sequence),
        known_token_count=len(known_tokens),
        unknown_tokens=tuple(dict.fromkeys(unknown_tokens)),
        candidates=candidates,
    )


def choose_next_word(candidates: Iterable[PredictionCandidate], strategy: str = "Best match") -> str:
    candidate_list = list(candidates)
    if not candidate_list:
        return ""
    if strategy == "Second option" and len(candidate_list) > 1:
        return candidate_list[1].word
    if strategy == "Third option" and len(candidate_list) > 2:
        return candidate_list[2].word
    return candidate_list[0].word


def generate_text(
    bundle: ModelBundle,
    prompt: str,
    steps: int = 12,
    top_k: int = 5,
    temperature: float = 0.85,
    strategy: str = "Best match",
) -> tuple[str, tuple[PredictionCandidate, ...]]:
    generated = clean_text(prompt)
    first_candidates: tuple[PredictionCandidate, ...] = ()
    for step in range(max(1, int(steps))):
        prediction = predict_next_words(bundle, generated, top_k=top_k, temperature=temperature)
        if step == 0:
            first_candidates = prediction.candidates
        next_word = choose_next_word(prediction.candidates, strategy=strategy)
        if not next_word:
            break
        generated = f"{generated} {next_word}".strip()
    return generated, first_candidates
