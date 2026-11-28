# Study Tip Generator

Capstone project for ETMMGA304, Generative AI and Its Applications. The project
fine-tunes GPT-2 to generate one actionable study tip for a topic and provides
a Streamlit interface for generation and instructor-led evaluation.

## Project files

- `Capstone_Assignment_2501940072.ipynb` — reproducible training and evaluation
  notebook for Google Colab.
- `Capstone_Report.pdf` — project method, results, failure analysis, and
  limitations.
- `app.py` — Streamlit generation and held-out evaluation app.
- `.streamlit/config.toml` — app theme and browser settings.
- `lab_outputs/` — dataset split, training log, raw and scored held-out outputs,
  evaluation summary, and plots from the recorded notebook run.

## Reproduce the experiment

Use Python 3.10 or later. Install the project dependencies from this folder:

```bash
python -m pip install -r requirements.txt
```

In Google Colab, select a GPU runtime, open the notebook, and run its cells in
order. It uses GPT-2 (`openai-community/gpt2`), seed 42, 16 author-written
training pairs, and 10 separate held-out topics. Training updates only GPT-2's
last Transformer block for 5 epochs with AdamW at a learning rate of `5e-5`;
prompt tokens are excluded from the loss. Transformers is constrained to
`>=4.51,<5` to match the lab manual and notebook.

The notebook exports the fine-tuned model to `lab_outputs/study_tip_gpt2` and
generates `evaluation_raw.csv`. Its Colab download cell also exports a model
archive and the raw evaluation CSV.

## Evaluation

Base and adapted GPT-2 outputs use the same prompts and greedy decoding on all
10 held-out topics. The report's rubric scores each output from 0 to 2 for
relevance, readability, and usefulness (maximum 6). The recorded mean totals
are 1.8/6 for the base model and 2.2/6 for the adapted model. This small
evaluation is indicative, not conclusive; the report documents weak outputs
and recommends instructor review before use.

The `lab_outputs/` evidence includes:

- `dataset_split.json` — the training examples and held-out topics.
- `training_log.csv` and `training_loss.png` — recorded loss by epoch.
- `evaluation_raw.csv` — unscored outputs exported by the notebook.
- `heldout_outputs.csv` — the same outputs with the report's rubric scores.
- `evaluation_summary.json` and `evaluation_comparison.png` — reported scores
  and model comparison.

The approximately 498 MB trained checkpoint is kept out of GitHub and ignored
by Git. In this workspace, it was regenerated on CPU from the notebook with
the same training examples and settings. Its losses (4.858, 4.486, 4.208,
4.132, 4.008) differ from the recorded Colab run. The report, tracked training
log, and scored evaluation CSV describe that recorded Colab run—not this
locally regenerated checkpoint. Re-run and score the held-out evaluation
before attributing those report metrics to a regenerated checkpoint. When
cloning the repository, run the notebook to create the model, or use the app's
model upload/path controls to provide an exported `study_tip_gpt2` model.

## Run the app

From this directory:

```bash
streamlit run app.py
```

The app loads the scored `lab_outputs/heldout_outputs.csv` evaluation by
default, falling back to `lab_outputs/evaluation_raw.csv`. Review or edit the
rubric in the app and export the scored table when finished. To generate tips
with the adapted model, place its folder at `lab_outputs/study_tip_gpt2`,
provide a model path, or upload its ZIP archive. The base model may be
downloaded from Hugging Face when needed.

Generated tips can be incorrect or irrelevant. The app labels them as
AI-generated for instructor review; do not present them as verified guidance
without human review.
