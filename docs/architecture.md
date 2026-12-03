# Architecture

The package separates tensor differentiation, neural network composition, data
loading, training, persistence, and the command line. NumPy supplies array
storage and kernels. The framework owns graph construction, gradient rules,
and parameter updates.

```mermaid
flowchart TD
    CLI["CLI and Python examples"] --> Models["ImageCNN and DecoderTransformer"]
    CLI --> Data["Dataset and DataLoader"]
    CLI --> Train["Trainer and evaluation"]
    Models --> Layers["Module, Parameter, and layers"]
    Layers --> Functions["Differentiable operations"]
    Functions --> Tensor["Tensor and reverse-mode graph"]
    Tensor --> NumPy["NumPy arrays and CPU kernels"]
    Data --> Train
    Models --> Train
    Train --> Optimizer["Optimizers and gradient clipping"]
    Optimizer --> Tensor
    Train --> Checkpoint["Versioned NPZ checkpoint"]
    Train --> Log["Append-only JSONL metrics"]
    Log --> Dashboard["HTTP dashboard and browser charts"]
    Tensor --> Check["Finite differences and CPU benchmark"]
    Check -. optional reference .-> Torch["PyTorch"]
```

## Tensor graph

Every differentiable operation attaches its parents and local pullbacks to its
result during the forward pass. A pullback transforms an output cotangent
into a cotangent of one parent. Operands with no requested gradient can still
supply captured values to a pullback. Backward iterates over a topological
ordering and sums contributions from shared paths before visiting a parent.
It writes gradients to leaves and tensors marked with `retain_grad()`.
`backward(inputs=...)` collects gradients only for the supplied tensors.
Each invocation computes fresh intermediate gradients and accumulates them
into the selected tensors' existing gradients. `zero_grad()` clears them.

`Tensor.data` exposes a read-only NumPy view and `Tensor.numpy()` returns a
copy. Leaf updates replace their value and increment a version counter.
Differentiating a graph that used an earlier version of a trainable tensor
raises an error. Run evaluation under `no_grad()` to avoid building graphs.
Integer and Boolean arrays work as tensors and index data. Gradient tracking
requires a real floating-point dtype.

## Modules and models

`Module` discovers parameters and child modules through attributes.
`Sequential` registers layers in call order. Shared parameters are yielded
once. Layers can register persistent buffers, which participate in state
serialization without being passed to optimizers. `train()` and `eval()`
propagate through the module tree.

```mermaid
flowchart LR
    pixels["Normalized NCHW pixels"] --> conv1["Conv → ReLU → max pool"]
    conv1 --> conv2["Conv → ReLU → average pool"]
    conv2 --> cnn["Flatten → dropout → linear"] --> classes["Image class logits"]
    tokens["Character IDs"] --> emb["Token and position embeddings"]
    emb --> blocks["Causal pre-norm decoder blocks"]
    blocks --> norm["Layer norm → linear"] --> logits["Vocabulary logits per position"]
```

A decoder block applies pre-normalized multi-head attention and a GELU
feed-forward network, each with a residual connection. The causal mask
prevents a position from attending to later positions. Generation repeatedly
runs the most recent context window and samples the next token. Context,
width, head count, block count, expansion, and dropout are configurable.

## Training lifecycle

```mermaid
sequenceDiagram
    participant L as DataLoader
    participant T as Trainer
    participant M as Model and autograd
    participant O as Optimizer
    participant F as Checkpoint and metrics file
    L->>T: Deterministically shuffled minibatch
    T->>M: Forward and scalar mean loss
    T->>M: Backward with target count as upstream gradient
    T->>O: Average and optionally clip at the accumulation boundary
    O->>M: Update parameters and clear gradients
    T->>F: Append optimizer step metrics
    T->>M: Evaluate in inference mode after the epoch
    T->>F: Atomically replace checkpoint and append epoch metrics
```

The loader derives each epoch's shuffle from its seed and epoch number.
Checkpoints store tensor values, optimizer moments and counters, model
configuration, epoch and optimizer step, and the engine's random generator
state. The CLI resumes at an epoch boundary. Exact resumption assumes the
same data, batch configuration, software, and numerical environment.
Checkpoints use compressed NumPy arrays and a versioned JSON manifest.
Loading disables pickle.

During evaluation, the trainer restores each module's previous mode.
Classification accuracy is the fraction of labels predicted correctly.
Language model accuracy and cross-entropy are weighted by the number of
target tokens. Custom regression loops can pass a mean regression loss and
`metric=None`.

The dashboard serves static assets and a byte-offset JSON endpoint for one
training log. The browser polls that endpoint and plots optimizer-step
statistics alongside epoch-level validation metrics. It retains the most
recent 10,000 optimizer steps and 2,000 epochs in memory.
