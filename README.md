# Neutrino Engine

[![Build and tests](https://github.com/hymandot/neutrino-engine/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/hymandot/neutrino-engine/actions/workflows/ci.yml)

Neutrino Engine is a CPU deep learning framework for Python 3.11+. Its NumPy-backed tensors build a reverse-mode autodiff graph as operations run. The repository includes the layers, optimizers, and training loop used by its image classifiers and character-level Transformer.

[Architecture](docs/architecture.md) · [Autodiff and layer math](docs/mathematics.md) · [Recorded verification](docs/verification.md)

## Install and check gradients

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements/dev.txt
python -m pip install --no-build-isolation --no-deps -e .
neutrino gradcheck
```

For runtime only, install `requirements/runtime.txt` and then run
`python -m pip install .`. For a predictable small CPU run, set
`OPENBLAS_NUM_THREADS=1` before launching Python. The development lock targets
Python 3.11–3.14. The optional CPU PyTorch lock targets Linux x86-64 with
Python 3.11–3.13.

## Train a model

### Image classification

```sh
export OPENBLAS_NUM_THREADS=1
neutrino train image --dataset mnist --download --width 8 --epochs 2 --run-dir runs/mnist
neutrino evaluate runs/mnist/checkpoint.npz
neutrino train image --dataset cifar10 --download --width 8 --epochs 2 --run-dir runs/cifar10
neutrino evaluate runs/cifar10/checkpoint.npz
```

Use `--train-limit` and `--evaluation-limit` for a quick subset run. The image
loader normalizes pixels to `float32` in `[0, 1]` and returns NCHW batches.
Downloads verify the SHA-256 checksum and try a secondary mirror if the
first source fails. The files are the [MNIST IDX archives](https://github.com/cvdfoundation/mnist)
and the [official CIFAR-10 binary archive](https://cave.cs.toronto.edu/kriz/cifar.html).
The CLI reads cached archives from `data/mnist` or `data/cifar10` under the
chosen `--data-dir`. During image training the CLI reports accuracy on the
official test split after each epoch. Use a separate holdout when tuning models
for a formal comparison.

```sh
neutrino infer runs/mnist/checkpoint.npz --input digit.npy --top-k 3
neutrino train image --resume runs/mnist/checkpoint.npz --run-dir runs/mnist --epochs 1
```

Image inference accepts a grayscale HW image, a CHW image, or an NCHW batch in
a NumPy `.npy` file. Use uint8 pixels or floating point values in `[0, 1]`.
The checkpoint restores the saved architecture, optimizer, batch settings, and
random state. `--epochs` on resume counts additional epochs. Keep cached data
available or pass `--download` again.

### Character-level text generation

```sh
neutrino train text --text examples/tiny_corpus.txt --context 24 --dimensions 32 \
  --layers 1 --heads 4 --batch-size 16 --epochs 5 --run-dir runs/text
neutrino evaluate runs/text/checkpoint.npz --text examples/tiny_corpus.txt
neutrino infer runs/text/checkpoint.npz --prompt "The " --tokens 80 --seed 42
```

The text model uses a sorted Unicode character vocabulary, learned position
embeddings, and causal self-attention. Training reserves a contiguous suffix
for validation. Evaluating against the original corpus uses that suffix.
Evaluating against a different corpus uses the entire file and requires
characters in the saved vocabulary. Generation supports `--top-k` and
`--temperature 0` for greedy decoding. A short corpus verifies the workflow.
Text quality depends on the corpus, model size, and training time.

## Inspect a training run

Start the dashboard in a second shell during training, or point it at a completed run.

```sh
neutrino dashboard runs/mnist/metrics.jsonl
```

Open [localhost:8765](http://127.0.0.1:8765) to follow loss, accuracy, gradient norm before clipping, and batch progress. The JSON Lines log remains readable after training ends.

![Loss, accuracy, and gradient norms from an MNIST subset run](docs/dashboard.png)

## Python API

```python
import numpy as np

from neutrino import Tensor, manual_seed, nn, optim
from neutrino.data import ArrayDataset, DataLoader
from neutrino.training import Trainer

manual_seed(42)
features = np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]], dtype=np.float32)
labels = np.array([0, 1, 1, 0])
batches = DataLoader(ArrayDataset(features, labels), batch_size=4, shuffle=True, seed=42)
model = nn.Sequential(nn.Linear(2, 8), nn.Tanh(), nn.Linear(8, 2))
trainer = Trainer(model, optim.Adam(model.parameters(), lr=0.05))
trainer.fit(batches, epochs=100)
print(model(Tensor(features)).data.argmax(axis=-1))
```

- Tensors support broadcasting, matrix multiplication, reductions, indexing,
  shape operations, conditional selection, and elementwise functions.
- `nn` includes parameter registration, sequential composition, convolution,
  pooling, embedding, dropout, BatchNorm, LayerNorm, multi-head attention,
  and common activations. `nn.functional` also exposes stable classification
  and regression losses.
- `Trainer` supports weighted gradient accumulation, gradient clipping,
  evaluation, JSONL logging, and atomic checkpoint replacement.
- `gradcheck` compares an analytic gradient against central finite differences.
  PyTorch is imported only by optional verification and benchmark code.

## Architecture

[`src/neutrino/tensor.py`](src/neutrino/tensor.py) combines NumPy kernels with the dynamic differentiation graph. [`src/neutrino/nn/`](src/neutrino/nn) provides layers, and [`src/neutrino/models.py`](src/neutrino/models.py) assembles the image and text models. [`src/neutrino/training.py`](src/neutrino/training.py) implements the training loop and records metrics. The dashboard reads the JSONL log from the selected run directory.

## Verification and Docker

```sh
ruff check .
ruff format --check .
pytest
python -m pip install -r requirements/benchmark.txt
pytest -m torch
neutrino benchmark --warmup 5 --repeats 20 --threads 1 --output runs/benchmark.json
```

The benchmark checks loss and gradient parity before timing. It records
measured CPU results for three fixed workloads along with versions, BLAS
thread information, the seed, and input shapes. See the
[measurement protocol and recorded runs](docs/verification.md).

```sh
docker build --tag neutrino-engine .
docker run --rm neutrino-engine gradcheck
docker run --rm -p 127.0.0.1:8765:8765 -v "$PWD/runs:/workspace/runs:ro" \
  neutrino-engine dashboard runs/mnist/metrics.jsonl --host 0.0.0.0
```

[MIT license](LICENSE)
