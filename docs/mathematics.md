# Mathematical reference

## Reverse-mode autodiff

For a scalar objective $L$ and an operation $y=f(x_1,\ldots,x_k)$, each local
pullback receives $\bar y=\partial L/\partial y$ and contributes
$J_{f,x_i}^{\mathsf T}\bar y$ to $\bar x_i$. Contributions from multiple
paths are added. For example, if $u=x^2$ and $L=u+xu$, then
$\partial L/\partial x=2x+3x^2$. The same propagation supports a
vector-valued output when the caller supplies its upstream cotangent.

A broadcasting pullback sums the output gradient along axes introduced by
broadcasting and along original singleton axes, then restores the operand's
shape. For matrix multiplication $Y=AB$, the pullbacks are
$\bar A=\bar YB^{\mathsf T}$ and $\bar B=A^{\mathsf T}\bar Y$ with broadcast
batch axes reduced after multiplication. NumPy's vector promotion rules
extend this to one-dimensional operands. Indexed reads scatter-add their
gradients back to source positions. Repeated indices therefore accumulate.

## Spatial operators and normalization

Convolution uses cross-correlation on NCHW arrays. For output location $(i,j)$,

$$
y_{n,o,i,j}=b_o+\sum_{c,u,v}x_{n,c,is_h+u-p_h,js_w+v-p_w}w_{o,c,u,v}.
$$

The forward pass flattens the input windows and kernels into a matrix
multiplication. Its input pullback folds patch gradients into the original
input, summing overlapping contributions. Max pooling splits a gradient evenly
among tied maxima. Average pooling divides by the entire window area,
including zero padding.

BatchNorm computes channel statistics over the batch and spatial or sequence
axes. LayerNorm computes its statistics over the configured trailing axes.
Both use the affine transform

$$
y=\gamma\frac{x-\mu}{\sqrt{\sigma^2+\epsilon}}+\beta.
$$

Training uses population variance for normalization. BatchNorm updates its
running variance with the unbiased batch estimate and uses running statistics
during evaluation. Dropout keeps each element with probability $1-p$ and
scales surviving values by $1/(1-p)$ during training. During evaluation it
passes values through.

## Activations and losses

ReLU uses $\max(0,x)$ with derivative zero at zero. GELU uses the tanh
approximation $\tfrac{x}{2}[1+\tanh(\sqrt{2/\pi}(x+0.044715x^3))]$.
Sigmoid is computed through a stable log-add-exp form. Tanh uses the
derivative $1-\tanh^2(x)$.

Softmax subtracts the row maximum before exponentiating, so
$p_i=e^{z_i-m}/\sum_j e^{z_j-m}$. Its pullback is
$\bar z_i=p_i(\bar p_i-\sum_j p_j\bar p_j)$. Cross-entropy indexes the
log-softmax value of each integer target along the final axis. The log
form keeps large-magnitude logits numerically stable.

Mean squared error averages $(\hat y-y)^2$. Binary cross-entropy accepts
probabilities or logits. With logits it uses the weighted sum of the positive
and negative softplus terms. With probabilities it clips the input at machine
epsilon to keep logarithms finite. All losses expose mean, sum, and
elementwise reductions.

## Attention

For each head, attention computes

$$
A=\operatorname{softmax}\left(\frac{QK^\mathsf{T}}{\sqrt{d_h}}+M\right)V.
$$

The additive representation of the Boolean mask $M$ is zero at permitted
positions and negative infinity at blocked positions. The causal mask permits
only positions at or before the query. A fully masked row contributes zero
attention, and the module emits zero for queries with every head masked.
The implementation uses dense attention and its score memory grows
quadratically with context length.

## Optimizers and training

SGD applies $\theta\leftarrow\theta-\eta g$. Momentum computes
$v_t=\mu v_{t-1}+g_t$ and steps in the direction of $v_t$. Adam tracks the
first and second exponential moments $m_t,v_t$ and uses

$$
\theta_t=\theta_{t-1}-
\eta\frac{m_t/(1-\beta_1^t)}{\sqrt{v_t/(1-\beta_2^t)}+\epsilon}.
$$

SGD, Momentum, and Adam add coupled weight decay to the gradient. AdamW
uses the same moment update with the original gradient and separately
multiplies the weights by $1-\eta\lambda$. An optimizer skips parameters
with absent gradients. The trainer weights mean-loss gradients by target
count over accumulated minibatches before dividing by the total number of
targets. Optional clipping scales all gradients together when the global
Euclidean norm exceeds the configured bound.

## Finite differences

The checker perturbs each selected coordinate by $\pm h$ and compares its
analytic gradient against $[f(x+h)-f(x-h)]/(2h)$. Inputs to this check are
float64 and use $h=10^{-6}$ by default. Choose smooth inputs and a deterministic
function for a meaningful check. Evaluate stateful modules first if repeated
calls would update the state being measured.
