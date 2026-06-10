# Next Word Predictor UI

A Streamlit interface for your trained LSTM next-word prediction model. The app loads `lstm_model.h5`, `tokenizer.pkl`, and `max_len.pkl`, then provides a clean workspace for trying prompts, ranking next-word suggestions, and generating short continuations.

## Features

- Prompt editor with ranked next-word predictions
- Confidence chart for the top suggestions
- Multi-word continuation generator
- Controls for suggestion count, creativity, and continuation length
- Prompt diagnostics for known and unknown vocabulary tokens
- Batch comparison tab for testing multiple prompts
- VS Code task and debug configuration

## Project Structure

```text
.
|-- app.py
|-- lstm_model.h5
|-- max_len.pkl
|-- tokenizer.pkl
|-- requirements.txt
|-- src
|   `-- next_word_predictor
|       |-- __init__.py
|       `-- predictor.py
|-- tests
|   `-- test_predictor.py
|-- .streamlit
|   `-- config.toml
`-- .vscode
    |-- launch.json
    |-- settings.json
    `-- tasks.json
```

## Run in VS Code

1. Open this folder in VS Code:

```bash
code "/Users/akkanpallykarthik/Documents/next_word_predictor"
```

2. Create and activate a virtual environment if you want an isolated setup:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Run the Streamlit app:

```bash
python3 -m streamlit run app.py
```

You can also use the VS Code task named **Run Next Word Predictor**.

## Model Notes

The app reads the model input shape directly from `lstm_model.h5`. If that is unavailable, it falls back to `max_len.pkl`. Padding uses Keras `pad_sequences(..., padding="pre", truncating="pre")`, which is the standard setup for next-word LSTM models trained on prefix sequences.

## Test

```bash
python3 -m unittest discover -s tests
```
