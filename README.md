# NER Model Pipelines

Training and evaluation pipelines for the neural sequence-labelling models behind
[**MedAI**](https://github.com/Herreran903/medai-backend) — clinical named entity recognition
in Spanish, built as an undergraduate thesis at Universidad del Valle.

[![Python](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-FF6F00.svg?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Thesis](https://img.shields.io/badge/thesis-MedAI-E10600.svg)](https://github.com/Herreran903/medai-backend)

## Overview

This repository holds the **BiLSTM + CRF** branch of the thesis: the code that turns a BIO-tagged
Spanish clinical corpus into a trained sequence tagger, and the utilities used to evaluate it.

The thesis compared four modelling approaches — CRF, BiLSTM, BiLSTM+CRF and a fine-tuned
transformer — under both strict and partial matching. The winning transformer and the serving
layer live in [`medai-backend`](https://github.com/Herreran903/medai-backend). **This repository is
the neural baseline that the transformer had to beat**, kept separate so the comparison stays
reproducible.

## Architecture

The tagger is a Keras model built on top of `tensorflow_addons`:

```
Input (max_len=100)
  └─ Embedding          300-dim, optionally initialised from pretrained Spanish Word2Vec
      └─ SpatialDropout1D
          └─ Bidirectional LSTM      128 units
              └─ CRF layer           transition scores over the BIO tag set
```

Training is wrapped in a custom `tf.keras.Model` subclass (`ModelWithCRFLoss`) so the CRF
log-likelihood becomes the training objective instead of per-token cross-entropy. That matters for
NER: it lets the model learn that `I-DIAGNOSIS` cannot follow `O`, which token-level losses have no
way to express.

The wrapper also ships a **Dice loss** implementation (`compute_dsc_loss`), an alternative
objective for the heavy class imbalance typical of clinical NER — most tokens carry the `O` tag, so
accuracy-shaped losses are dominated by the negative class.

## Modules

| Module | What it does |
|---|---|
| `config.py` | Special tokens and indices, default hyperparameters, dataset and embedding paths, and the hyperparameter grid used for experiments |
| `data_utils.py` | Reading BIO files, building the word and tag vocabularies, encoding and padding sequences |
| `embedding_utils.py` | Loading pretrained Spanish Word2Vec vectors and assembling the embedding matrix aligned to the vocabulary |
| `model_utils.py` | `build_bilstm_crf_model()` — assembles the network, with optional masking and frozen or trainable embeddings |
| `model_wrapper.py` | `ModelWithCRFLoss` — custom training and evaluation steps over the CRF objective, plus the Dice loss |
| `train_eval_utils.py` | Training loops, early stopping and evaluation over the held-out split |
| `plot_utils.py` | Learning curves and error visualisation |
| `notebooks/` | Experiment notebooks driving the pipeline end to end |

## Default configuration

Taken from `config.py`. Every value is overridable per experiment.

| Parameter | Value |
|---|---|
| Max sequence length | 100 tokens |
| Embedding dimension | 300 |
| BiLSTM units | 128 |
| Spatial dropout | 0.25 |
| Batch size | 32 |
| Epochs | 30 |
| Early stopping patience | 3 |
| Validation split | 0.1 |

Hyperparameter search is a declared grid (`EXPERIMENT_GRID`) over batch size and epoch count, run
exhaustively rather than sampled.

## Data format

Standard **BIO** tagging, one token per line and a blank line between sentences:

```
Paciente	O
en	O
ventilación	B-PROCEDURE
mecánica	I-PROCEDURE
con	O
FiO2	B-PARAMETER
60%	B-VALUE
```

The corpus itself is not published here — it comes from clinical records and is covered by the
thesis' data handling agreement. `config.py` expects `training.bio`, `validation.bio` and
`testing.bio` under `data/`, and the pretrained vectors under `embeddings/`.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

`tensorflow_addons` pins the usable TensorFlow range, so install from `requirements.txt` rather
than upgrading TensorFlow independently.

## Related repositories

| Repository | What it is |
|---|---|
| [`medai-backend`](https://github.com/Herreran903/medai-backend) | FastAPI microservices serving all five trained models, one container each |
| [`medai-frontend`](https://github.com/Herreran903/medai-frontend) | Next.js interface — entity highlighting, batch processing, Excel export |
| [`docs-medai`](https://github.com/Herreran903/docs-medai) | Project documentation |

## Scope

This is research code, not a library. It was written to run a controlled comparison between
modelling approaches and to make that comparison reproducible — not to be installed as a
dependency. Paths and dataset assumptions are configured in `config.py` for a local or Colab
environment.
