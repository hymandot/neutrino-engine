# Verification and reproducibility

## Test and build commands

```sh
python -m pip install -r requirements/dev.txt
python -m pip install --no-deps --no-build-isolation -e .
ruff check .
ruff format --check .
OPENBLAS_NUM_THREADS=1 pytest -m "not torch"
neutrino gradcheck
node --check src/neutrino/static/dashboard.js
python -m pip wheel --no-build-isolation --no-deps -w dist .
```

The core test suite covers tensor shape and dtype handling, shared graphs,
broadcasting, repeated indices, numerical gradients, spatial layers,
attention masks, normalization, optimizers, checkpoint restore, CLI
workflows, and dashboard HTTP behavior. Dataset integration tests build small
IDX and CIFAR-10 binary archives locally, so the tests run without downloading
training data. Optional PyTorch tests compare convolution, attention, dense
layers, BatchNorm, cross-entropy, and all four optimizers.

The core suite passed 45 tests on Python 3.11.14, 3.12.16, 3.13.5, and
3.14.0. On Python 3.13.5, the suite passed 51 tests with optional CPU
PyTorch verification enabled. The CLI finite-difference check compared
20 gradient entries and reported a maximum absolute error of `2.05e-11`
and a maximum relative error of `8.12e-9`.

The wheel and source distribution built successfully. The CLI gradient
check also passed from an isolated wheel installation. The Docker and
hosted GitHub Actions runs remain to be verified.

The dashboard was exercised in headless Chrome at desktop and mobile widths.
The browser read real MNIST step metrics and epoch history. Pause, resume,
step range, and smoothing controls were exercised. See the
[dashboard capture](dashboard.png).

## Training measurements

The recorded runs used a CPU, Python 3.13.5, NumPy 2.3.5, a BLAS thread limit
of one, and seed 42. The runs below use AdamW at its default learning rate
of 0.001 and a gradient clipping threshold of 1.0. Image batch size was 64
and CNN width was 8. The text model used a batch size of 16, context of 24,
width of 32, and one block with four heads.

```sh
export OPENBLAS_NUM_THREADS=1
neutrino train image --dataset mnist --download --width 8 --batch-size 64 --epochs 2 --run-dir runs/mnist-full
neutrino evaluate runs/mnist-full/checkpoint.npz --batch-size 64
neutrino train image --dataset cifar10 --download --width 8 --batch-size 64 --epochs 2 --run-dir runs/cifar10-full
neutrino evaluate runs/cifar10-full/checkpoint.npz --batch-size 64
neutrino train image --dataset mnist --download --width 8 --batch-size 64 --epochs 2 \
  --train-limit 2048 --evaluation-limit 1000 --run-dir runs/mnist-subset
neutrino train image --dataset cifar10 --download --width 8 --batch-size 64 --epochs 2 \
  --train-limit 2048 --evaluation-limit 1000 --run-dir runs/cifar10-subset
neutrino train text --text examples/tiny_corpus.txt --context 24 --dimensions 32 \
  --layers 1 --heads 4 --batch-size 16 --epochs 5 --run-dir runs/text
neutrino evaluate runs/text/checkpoint.npz --text examples/tiny_corpus.txt
```

| Dataset | Training examples | Official test examples evaluated | Epochs | Test loss | Test accuracy |
| --- | ---: | ---: | ---: | ---: | ---: |
| MNIST full dataset | 60,000 | 10,000 | 2 | 0.10767 | 96.53% |
| CIFAR-10 full dataset | 50,000 | 10,000 | 2 | 1.41762 | 49.45% |
| MNIST subset | 2,048 | 1,000 | 2 | 0.68077 | 77.7% |
| CIFAR-10 subset | 2,048 | 1,000 | 2 | 1.91924 | 34.1% |

The character Transformer reached validation cross-entropy of **2.87148**,
token accuracy of **22.92%**, and perplexity of **17.6631** after five epochs.
Evaluation covered 144 target positions in the held-out corpus suffix.
The run demonstrates the text pipeline on the bundled short corpus.

## CPU benchmark protocol

```sh
python -m pip install -r requirements/benchmark.txt
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 pytest -m torch
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 neutrino benchmark \
  --seed 42 --warmup 5 --repeats 20 --threads 1 --output runs/benchmark.json
```

The benchmark uses identical float64 inputs and scalar objectives for both
engines. Each measured iteration constructs fresh gradient-tracking inputs
and executes a forward and backward pass. Loss and gradient comparisons run
before timing. The benchmark warms up each implementation and reports the
median, minimum, and maximum of the measured samples. It sets BLAS and
PyTorch thread limits and disables PyTorch's optional NNPACK backend.

The recorded run used an Intel Core i5-2410M CPU on x86-64 Linux, Python
3.13.5, NumPy 2.3.5, OpenBLAS 0.3.30, and PyTorch 2.7.1+cpu. Both engines
used one thread, five warmup iterations, and 20 timed iterations. Scalar
losses matched for all three workloads. The raw report includes input
shapes, timing ranges, and thread settings. [Benchmark JSON](benchmark-cpu.json)

| Workload | Neutrino median (ms) | PyTorch median (ms) | Max absolute gradient error |
| --- | ---: | ---: | ---: |
| Dense GELU | 2.689 | 2.952 | 6.94e-18 |
| Convolution and ReLU | 2.929 | 2.093 | 9.02e-17 |
| Causal attention | 1.963 | 1.704 | 1.03e-18 |
