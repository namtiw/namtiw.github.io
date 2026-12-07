---
layout: post
title: Implementing Attention in JAX
subtitle: How language models learn to look back
thumbnail-img: /assets/img/attention_thumbnail.jpeg
mathjax: true
mermaid: true
published: false
tags: [Machine-Learning, RNN, Attention, Self-attention, JAX]
---
Most neural networks are built largely from the same primitive we saw in the [multilayer perceptron]({% post_url 2026-04-07-MachineLearningBeginning %}), a linear map followed by an activation. The architectures vary primarily in how these primitives are interconnected to achieve desired results. Convolutional neural networks[^lecun] wire it into filters that slide across an image, learning relationships between neighboring pixels, and reach human-level accuracy at image classification[^he]. This post develops the next building block of modern language models, Attention. True to the pedagogical bent of this series, it is developed here the way it emerged historically: as a fix for the limits of the architectures first applied to the sequence to sequence generation problem.

<figure>
<pre class="mermaid">
flowchart TB
  subgraph PRIM["Perceptron"]
    direction LR
    X1["x₁"] -- "w₁" --> SUM["Σ<br/>x₁w₁ + x₂w₂ + b"]
    X2["x₂"] -- "w₂" --> SUM
    SUM --> ACT["y = f(Σ)"]
  end
  subgraph NET["Multilayer perceptron"]
    direction LR
    I1["x₁"] & I2["x₂"] --> H1(("f")) & H2(("f")) & H3(("f"))
    H1 & H2 & H3 --> O1(("f")) --> O2["y′"]
  end
  PRIM -. "each f is one perceptron" .-> NET
  classDef input fill:#384953,stroke:#94e2d5,stroke-width:1.5px,color:#cdd6f4
  classDef math fill:#313244,stroke:#7f849c,stroke-width:1.5px,color:#cdd6f4
  classDef act fill:#363f5b,stroke:#89b4fa,stroke-width:2px,color:#cdd6f4
  classDef out fill:#4d3649,stroke:#f38ba8,stroke-width:1.5px,color:#cdd6f4
  class X1,X2,I1,I2 input
  class SUM math
  class ACT,H1,H2,H3,O1 act
  class O2 out
</pre>
<figcaption>A perceptron computes f(xW + b); a multilayer perceptron wires many of them together in layers.</figcaption>
</figure>

## Sequence to sequence generation

Given an input sequence, the task is to generate another sequence satisfying pre-determined requirements. This spans an amazingly vast range of real world problems: text generation such as autocomplete or summarization, and video game frame generation, where a renderer predicts frames it hasn't actually computed from the ones that came before. For the purposes of this post, consider language translation: for a sentence in one language, generate the sequence of words that is its translation in another.

Neural networks are graphs of weight matrices, and they work best on numerical representations of their inputs[^bengio]. The text sequence is therefore translated into numerical vectors in a high-dimensional space, namely embeddings. The process of generating these embeddings is discussed in a later post. In a nutshell, for each word in the vocabulary there is a corresponding $d_{model}$-dimensional vector representation of it, the same idea as the two features, a wedding ending or a character's death, that separated comedies from tragedies in the first post, albeit scaled up: instead of two hand-picked features, a word is represented typically using hundreds of features, each capturing some aspect of its meaning or usage. These weights assigned to each feature are parameters of the network and are learnt during the training process. Embeddings typically represent tokens, a unique ID for each atom of the text (characters, words or a set of words) instead of the words directly, this nuance can be overlooked to keep things simple here. Thus, although not entirely accurate, _word_ and _token_ are used interchangeably for the rest of this post.

<figure markdown="1">

$$
\begin{array}{r}
{\color{#FAB387}\text{all}} \\
{\color{#FAB387}\text{attention}} \\
\vdots \\
{\color{#FAB387}\text{is}} \\
\vdots \\
{\color{#FAB387}\text{need}} \\
\text{river} \\
\vdots \\
{\color{#FAB387}\text{you}} \\
\text{zebra}
\end{array}
\left[
\overbrace{
\begin{array}{ccccc}
{\color{#FAB387}0.77} & {\color{#FAB387}0.35} & {\color{#FAB387}-0.28} & {\color{#FAB387}\cdots} & {\color{#FAB387}0.60} \\
{\color{#FAB387}0.21} & {\color{#FAB387}-1.04} & {\color{#FAB387}0.66} & {\color{#FAB387}\cdots} & {\color{#FAB387}0.87} \\
\vdots & \vdots & \vdots & & \vdots \\
{\color{#FAB387}-0.53} & {\color{#FAB387}0.12} & {\color{#FAB387}1.41} & {\color{#FAB387}\cdots} & {\color{#FAB387}-0.09} \\
\vdots & \vdots & \vdots & & \vdots \\
{\color{#FAB387}0.31} & {\color{#FAB387}-0.45} & {\color{#FAB387}0.08} & {\color{#FAB387}\cdots} & {\color{#FAB387}1.12} \\
0.44 & 0.19 & -0.87 & \cdots & 0.05 \\
\vdots & \vdots & \vdots & & \vdots \\
{\color{#FAB387}-0.72} & {\color{#FAB387}0.63} & {\color{#FAB387}0.24} & {\color{#FAB387}\cdots} & {\color{#FAB387}-0.31} \\
-0.16 & 0.92 & 0.33 & \cdots & -0.41
\end{array}
}^{d_{model}\ \text{columns}}
\right]
$$

<figcaption>Embedding matrix, one row per vocabulary word. Highlighted rows are the five input words.</figcaption>
</figure>

### Recurrent Neural Networks
A toy five word phrase surfaces the complexity of the translation problem, since it isn't a word by word lookup: consider `Attention is all you need` and its Spanish translation, `La atención es todo lo que necesitas`. The output is seven words long, and "all you need" has no single counterpart to line up against, it is spread across "todo lo que necesitas". The model must learn to accumulate context over the whole input and use it to predict the output. Recurrent neural network architecture encodes this context using hidden states: the network reads in one word's embedding at a time and folds it into a hidden state that summarizes everything seen so far. A distinction to note here: an embedding is a vector representation of a word in isolation, while a hidden state is what that word means (to the network) once combined with everything the network has read before it.

#### The Encoder-Decoder architecture

The sequence generation problem is solved in two steps, encoding the input sequence to gather context and then decoding the encoder's representation to construct the output sequence. Architecturally, tying this back to the [perceptrons]({% post_url 2026-04-07-MachineLearningBeginning %}), the Encoder and Decoder are each computational graphs of neurons, each with learnable weights, biases, and activations, with an additional feedback loop. A hidden state is the intermediate value in the neural network that is used to calculate the output. A layer's own hidden state at one time step becomes part of its input at the next. Therefore, for the encoder layer it is a projection of its inputs, current input token and previous hidden state. Mathematically, the encoder's recurrence is:

$$
h_i^{enc} = f_{enc}\left(x_i, h_{i-1}^{enc}\right) \tag{1}
$$

where, $h_i^{enc}$ is encoder output for the $i^{th}$ token in the input sequence, $x_i$. $f_{enc}$ represents a linear transformation of the inputs, similar to a single layer Perceptron ($y = xW + b$ operations), followed by a nonlinear activation such as $\tanh$[^elman]. Once the entire input sequence has been read, the final hidden state is given as input context to the decoder. The decoder, 

$$
h_i^{dec} = f_{dec}\left(h_{i-1}^{dec}, y_{i-1}, c \right) \tag{2}
$$

uses its previous output $y_{i-1}$, its previous hidden state and the context from the encoder $c$ to predict its next hidden state. $h_i^{dec}$ is in turn, used to predict the next output token $y_i$. For instance consider the encoder has finished reading all five English words and produced hidden states $h_1^{enc}, \dots, h_5^{enc}$; the final one, $h_5^{enc}$, becomes the context $c$ handed off to the decoder. Generating the fourth Spanish word, "todo", is decoder step $i = 4$:

<figure>
<pre class="mermaid">{% raw %}
flowchart TB
  subgraph ENC["Encoder"]
    direction LR
    E1(("h₁ᵉⁿᶜ")) --> E2(("h₂ᵉⁿᶜ")) --> ED["⋯"] --> E5(("h₅ᵉⁿᶜ"))
  end
  ENC ==>|"final state"| C{{"context c = h₅ᵉⁿᶜ"}}
  H3(("h₃ᵈᵉᶜ")) --> F["f_dec"]
  Y3["y₃ = es"] --> F
  C ==> F
  F --> H4(("h₄ᵈᵉᶜ")) --> Y4["y₄ = todo"]
  classDef input fill:#384953,stroke:#94e2d5,stroke-width:1.5px,color:#cdd6f4
  classDef enc fill:#314358,stroke:#74c7ec,stroke-width:1.5px,color:#cdd6f4
  classDef dec fill:#3f415c,stroke:#b4befe,stroke-width:1.5px,color:#cdd6f4
  classDef ctx fill:#4e3f42,stroke:#fab387,stroke-width:2px,color:#cdd6f4
  classDef out fill:#4d3649,stroke:#f38ba8,stroke-width:1.5px,color:#cdd6f4
  classDef math fill:#313244,stroke:#7f849c,stroke-width:1.5px,color:#cdd6f4
  classDef act fill:#363f5b,stroke:#89b4fa,stroke-width:2px,color:#cdd6f4
  classDef q fill:#443c5a,stroke:#cba6f7,stroke-width:2px,color:#cdd6f4
  classDef k fill:#3c4947,stroke:#a6e3a1,stroke-width:2px,color:#cdd6f4
  classDef v fill:#4b3b4a,stroke:#eba0ac,stroke-width:2px,color:#cdd6f4
  class E1,E2,E5,ED enc
  class C ctx
  class H3,H4 dec
  class Y3 input
  class F math
  class Y4 out
{% endraw %}</pre>
<figcaption>Decoder step 4, equation (2): the previous state, the previous word and the fixed context give the next state.</figcaption>
</figure>

The encoder-decoder architecture performs reasonably well on the machine translation task[^sutskever] [^cho] due to two main reasons; the order in which words appear matters for any language task, and because the network reads them one at a time in sequence, that order is naturally preserved. And, processing input tokens in a loop allows one fixed set of weights to process a variable-length sequence one token at a time, instead of needing a separate set of weights per position.

#### The bottleneck

This architecture has three noteworthy limitations.

**Everything funnels through one vector.** Every input, however long, is compressed into one fixed-size context vector $c$. As the input grows, that vector has to represent more and more of it in the same amount of space, so semantic detail from early tokens gets diluted or lost. Cho et al. measured this dilution, and the BLEU score of a fixed-context encoder-decoder falls off steeply as source sentences get longer[^chodegrade].

**It is sequential by construction.** Although this allows the network to encode positional relationships well, each hidden state depends on the one before it. Therefore, the network can only process an input sequence one token at a time, which does not scale well.

**Gradients are unstable over long sequences.**
When training neural networks using backpropagation, we use the chain rule to calculate how much a small change in an early layer's weights affects the final loss. For deep feedforward networks (networks with many hidden layers) or recurrent neural networks (RNNs), this means the gradients of earlier weights are calculated using increasingly many multiplications by the layer's weight matrix for every layer or time step. If the matrix operation inherently "stretches" the gradient vectors, this repeated multiplication causes the weight gradients at earlier layers to grow exponentially. The result is that the optimization algorithm takes massive, unstable steps that can introduce instability in the training process, slow it down, or halt it entirely. If the matrix instead "shrinks" the gradient vectors, the gradients vanish exponentially and the earliest tokens stop contributing to the weight updates[^pascanu].


Chronologically, gradient clipping for exploding gradients and gated architectures like the LSTM[^lstm] for vanishing gradients were the first real fixes for the third limitation. For our purposes, we jump straight to attention, which targets the context dilution problem.

## Attention

Bahdanau et al.[^bahdanau], modified the encoder-decoder architecture above to give the decoder direct access to every encoder hidden state, so it can learn which parts of the input matter most for the word it's generating during the current time step, instead of relying on everything being routed through one fixed context vector. 

A hidden state $h_i$ is calculated for each input token $x_i$. Comparing the decoder's previous state, $h_{i-1}^{dec}$, against each encoder state $h_j^{enc}$ gives a measure of relevance. Hence, these alignment scores are given by:

$$
e_{ij} = f_{alignment}\left(h_{i-1}^{dec}, h_j^{enc}\right)\tag{3}
$$

$f_{alignment}$ is a scoring function that outputs how well the vectors are aligned. The paper describes a complex scoring function, assume a dot product between the vectors for our purposes. The dot product is large when the two vectors point in a similar direction, i.e. when encoder position $j$ is relevant to what the decoder is about to generate at step $i$. Normalizing these scores with softmax turns them into weights that sum to 1:

$$
\alpha_{ij} = \text{softmax}(e_{i1}, \dots, e_{i5})_j \tag{4}
$$

and the new context is a weighted sum of the encoder states, weighted by how relevant each one is to the $i^{th}$ output token:

$$
c_i = \sum_{j=1}^5 \alpha_{ij} h_j^{enc} \tag{5}
$$

$c_i$ replaces the static $c$ in equation (2), $h_i^{dec} = f_{dec}\left(h_{i-1}^{dec}, y_{i-1}, c_i\right)$, hence at each step the output of the Recurrent network relies on a distilled representation of the entire input. 

<figure>
<pre class="mermaid">
flowchart TB
  H3("decoder state h₃ᵈᵉᶜ") --> S
  E("encoder states<br/>h₁ᵉⁿᶜ … h₅ᵉⁿᶜ") --> S
  S["scores e₄₁ … e₄₅<br/>equation (3)"] -->|"softmax, equation (4)"| A["weights α₄₁ … α₄₅<br/>sum to 1"]
  A --> C4["context c₄ = Σⱼ α₄ⱼ hⱼᵉⁿᶜ<br/>equation (5)"]
  E -. "weighted" .-> C4
  C4 --> H4("h₄ᵈᵉᶜ → todo")
  classDef input fill:#384953,stroke:#94e2d5,stroke-width:1.5px,color:#cdd6f4
  classDef enc fill:#314358,stroke:#74c7ec,stroke-width:1.5px,color:#cdd6f4
  classDef dec fill:#3f415c,stroke:#b4befe,stroke-width:1.5px,color:#cdd6f4
  classDef ctx fill:#4e3f42,stroke:#fab387,stroke-width:2px,color:#cdd6f4
  classDef out fill:#4d3649,stroke:#f38ba8,stroke-width:1.5px,color:#cdd6f4
  classDef math fill:#313244,stroke:#7f849c,stroke-width:1.5px,color:#cdd6f4
  classDef act fill:#363f5b,stroke:#89b4fa,stroke-width:2px,color:#cdd6f4
  classDef q fill:#443c5a,stroke:#cba6f7,stroke-width:2px,color:#cdd6f4
  classDef k fill:#3c4947,stroke:#a6e3a1,stroke-width:2px,color:#cdd6f4
  classDef v fill:#4b3b4a,stroke:#eba0ac,stroke-width:2px,color:#cdd6f4
  class H3 dec
  class E enc
  class S,A math
  class C4 ctx
  class H4 out
</pre>
<figcaption>Attention at decoder step 4, equations (3) to (5).</figcaption>
</figure>

The interesting object here is the intermediate matrix $\alpha$: one row per output word, one column per input word. When represented as a grid, it shows which source words the model looked at to produce each target word. Bahdanau et al. demonstrated that a network trained only on sentence pairs learns something recognisable as word alignment, without ever being told what alignment is.

<aside class="aside-box" markdown="1">
<p class="aside-label">Softmax</p>

Softmax is a function that converts a vector of arbitrary real-valued scores into a probability distribution. For a vector $z$ of length $n$:

$$\text{softmax}(z)_i = \frac{e^{z_i}}{\sum_{j=1}^n e^{z_j}}$$

Two notable properties: every output is strictly positive, and all outputs sum to exactly 1. Together these make the output a valid probability distribution over the $n$ inputs, and with more than one input each individual weight is strictly less than 1. Therefore, softmax is useful here: given a set of scores, it turns them into weights that can be used to compute a weighted average, as done in equation (5) above. In this distribution, an outlier maximum value will have its probability close to 1, while values in a small range get similar probabilities. Hence it is called a "soft"max.
</aside>

### Carving attention out
The alignment check, then blend mechanism that generated the $\alpha$ matrix above is useful as a standalone primitive, independent of the RNN. 

#### Queries, Keys and Values

Queries, Keys and Values are core vector components of the Attention mechanism. They act like a fuzzy lookup system that allows each query to assign a weight, an Attention weight, to every token in the input sequence. Queries are projections of the decoder hidden states. Keys and Values are projections of the encoder hidden states $h_j^{enc}$. Similar to the above architecture, the softmax of the alignment scores between Queries and Keys gives the Attention weights, and the Values weighted by them give the context. The projections are calculated using learnable weights, thus enabling the model at each generation step to be able to extract relevant information from the input sequence. Equations (3), (4) and (5) then collapse into two matrix multiplications with a softmax between them, computing the context at each step:

$$Q = H^{dec} W_Q, \qquad K = H^{enc} W_K, \qquad V = H^{enc} W_V$$

where the rows of $H^{enc}$ are the encoder states and the rows of $H^{dec}$ the decoder states.

$$\text{Attention}(Q, K, V) = \text{softmax}\left(QK^\top\right)V \tag{6}$$

<figure>
<pre class="mermaid">
flowchart TB
  HD["decoder states Hᵈᵉᶜ<br/>(n rows)"] -->|"× W_Q"| Q["Q<br/>(n × dₖ)"]
  HE["encoder states Hᵉⁿᶜ<br/>(m rows)"] -->|"× W_K"| K["K<br/>(m × dₖ)"]
  HE -->|"× W_V"| V["V<br/>(m × dᵥ)"]
  Q & K --> S["Q Kᵀ: scores<br/>(n × m)"]
  S -->|"softmax over each row"| W["weights<br/>(n × m)"]
  W & V --> O["weights × V: context<br/>(n × dᵥ)"]
  classDef input fill:#384953,stroke:#94e2d5,stroke-width:1.5px,color:#cdd6f4
  classDef enc fill:#314358,stroke:#74c7ec,stroke-width:1.5px,color:#cdd6f4
  classDef dec fill:#3f415c,stroke:#b4befe,stroke-width:1.5px,color:#cdd6f4
  classDef ctx fill:#4e3f42,stroke:#fab387,stroke-width:2px,color:#cdd6f4
  classDef out fill:#4d3649,stroke:#f38ba8,stroke-width:1.5px,color:#cdd6f4
  classDef math fill:#313244,stroke:#7f849c,stroke-width:1.5px,color:#cdd6f4
  classDef act fill:#363f5b,stroke:#89b4fa,stroke-width:2px,color:#cdd6f4
  classDef q fill:#443c5a,stroke:#cba6f7,stroke-width:2px,color:#cdd6f4
  classDef k fill:#3c4947,stroke:#a6e3a1,stroke-width:2px,color:#cdd6f4
  classDef v fill:#4b3b4a,stroke:#eba0ac,stroke-width:2px,color:#cdd6f4
  class HD dec
  class HE enc
  class Q q
  class K k
  class V v
  class S,W math
  class O ctx
</pre>
<figcaption>Attention, equation (6): queries from the decoder, keys and values from the encoder.</figcaption>
</figure>

One historical note on equation (3). Bahdanau's original alignment function, $f_{alignment}$ above was not a dot product but a small learned network, $e_{ij} = v_a^\top \tanh(W_a h_{i-1}^{dec} + U_a h_j^{enc})$, trained jointly with everything else. Luong et al. later compared several scoring functions and found the plain dot product to work about as well while being considerably cheaper[^luong].

### Self-attention

In the Attention mechanism in equation (6), Queries are derived from the decoder states, while Keys and Values are derived from the encoder states of the input sequence. This is called Cross Attention, since alignment is checked between two different sequences. In Self Attention, Queries, Keys and Values are all generated as projections of the same input sequence, so a sequence attends to itself.

$$q_i = x_i W_Q, \qquad k_i = x_i W_K, \qquad v_i = x_i W_V \tag{7}$$

There's no encoder feeding a separate decoder anymore, one sequence generates all three roles from itself, then attends across its own positions to build a representation that accounts for the rest of the sentence. This is a powerful primitive as without relying on recurrence it accumulates context from the entire sequence[^vaswani].

<figure>
<pre class="mermaid">
flowchart TB
  X["input sequence X<br/>(n × d_model)"] -->|"× W_Q"| Q["Q<br/>(n × dₖ)"]
  X -->|"× W_K"| K["K<br/>(n × dₖ)"]
  X -->|"× W_V"| V["V<br/>(n × dᵥ)"]
  Q & K & V ==> ATT["Attention(Q, K, V), equation (6)<br/>(n × dᵥ)"]
  classDef input fill:#384953,stroke:#94e2d5,stroke-width:1.5px,color:#cdd6f4
  classDef enc fill:#314358,stroke:#74c7ec,stroke-width:1.5px,color:#cdd6f4
  classDef dec fill:#3f415c,stroke:#b4befe,stroke-width:1.5px,color:#cdd6f4
  classDef ctx fill:#4e3f42,stroke:#fab387,stroke-width:2px,color:#cdd6f4
  classDef out fill:#4d3649,stroke:#f38ba8,stroke-width:1.5px,color:#cdd6f4
  classDef math fill:#313244,stroke:#7f849c,stroke-width:1.5px,color:#cdd6f4
  classDef act fill:#363f5b,stroke:#89b4fa,stroke-width:2px,color:#cdd6f4
  classDef q fill:#443c5a,stroke:#cba6f7,stroke-width:2px,color:#cdd6f4
  classDef k fill:#3c4947,stroke:#a6e3a1,stroke-width:2px,color:#cdd6f4
  classDef v fill:#4b3b4a,stroke:#eba0ac,stroke-width:2px,color:#cdd6f4
  class X input
  class Q q
  class K k
  class V v
  class ATT ctx
</pre>
<figcaption>Self-attention: Q, K and V are all projections of the same sequence X, equation (7).</figcaption>
</figure>

### Implementing attention in JAX

JAX enables high performance mathematical computations across devices, CPU, GPU and TPU using the same code. Functions with no side effects can be "jitted", annotated with `@jax.jit`, to enable [Just-In-Time compilation](https://docs.jax.dev/en/latest/jit-compilation.html) of the function, which compiles its operations together so they run efficiently on the device. The following implementation uses Flax[^flax], a library with handy abstractions for commonly used primitives in machine learning built for JAX.

As seen above, attention is simply a series of matrix multiplications and a softmax. The linear layers used here are single layer perceptrons without an activation, hence essentially a matrix multiplication operation: [`nnx.Linear`](https://flax.readthedocs.io/en/stable/api_reference/flax.nnx/nn/linear.html) computes $y = xW + b$, and constructing it with `use_bias=False` drops the offset and leaves $y = xW$, a single learned weight matrix used to calculate projections. Notably, Flax also provides an implementation of [Attention](https://flax.readthedocs.io/en/stable/api_reference/flax.nnx/nn/attention.html). The implementation below is simply a learning exercise. 

```python
import jax
import jax.numpy as jnp
from flax import nnx


class Attention(nnx.Module):
    """Single-head attention."""

    def __init__(self, d_model: int, d_k: int, d_v: int, *, rngs: nnx.Rngs):
        # use_bias=False makes each projection exactly x @ W, with no bias term 
        self.w_q = nnx.Linear(d_model, d_k, use_bias=False, rngs=rngs)
        self.w_k = nnx.Linear(d_model, d_k, use_bias=False, rngs=rngs)
        self.w_v = nnx.Linear(d_model, d_v, use_bias=False, rngs=rngs)

    def __call__(self, x_query, x_context):
        queries = self.w_q(x_query)      # (n, d_k)
        keys = self.w_k(x_context)       # (m, d_k)
        values = self.w_v(x_context)     # (m, d_v)

        scores = queries @ keys.T                    # (n, m), one score per pair
        weights = jax.nn.softmax(scores, axis=-1)    # each row sums to 1
        return weights @ values                      # (n, d_v)


model = Attention(d_model=16, d_k=8, d_v=12, rngs=nnx.Rngs(0))
context = jnp.ones((7, 16))
sequence = jnp.ones((5, 16))

cross = model(sequence, context)   # (5, 12), cross-attention
self_attended = model(sequence, sequence)   # (5, 12), self-attention
```

## Key Takeaways

- Attention enables the model to capture semantic relationships between far away tokens in the sequence.
- Self-attention uses input projections: Queries, Keys and Values to generate attention scores. This helps overcome the sequential recurrence limitation of RNN and allows parallel processing of input tokens.

## References

[^lecun]: LeCun, Y., Boser, B., Denker, J. S., Henderson, D., Howard, R. E., Hubbard, W., & Jackel, L. D. (1989). [*Backpropagation Applied to Handwritten Zip Code Recognition.*](https://direct.mit.edu/neco/article/1/4/541/5515/Backpropagation-Applied-to-Handwritten-Zip-Code) Neural Computation, 1(4), 541-551.
[^he]: He, K., Zhang, X., Ren, S., & Sun, J. (2015). [*Delving Deep into Rectifiers: Surpassing Human-Level Performance on ImageNet Classification.*](https://arxiv.org/abs/1502.01852) IEEE International Conference on Computer Vision (ICCV).
[^bengio]: Bengio, Y., Ducharme, R., Vincent, P., & Jauvin, C. (2003). [*A Neural Probabilistic Language Model.*](https://www.jmlr.org/papers/v3/bengio03a.html) Journal of Machine Learning Research, 3, 1137-1155. The paper that introduced learning distributed word representations jointly with the model that uses them.
[^elman]: Elman, J. L. (1990). [*Finding Structure in Time.*](https://onlinelibrary.wiley.com/doi/10.1207/s15516709cog1402_1) Cognitive Science, 14(2), 179-211. The recurrent network with a hidden state fed back as input, in the form used here.
[^sutskever]: Sutskever, I., Vinyals, O., & Le, Q. V. (2014). [*Sequence to Sequence Learning with Neural Networks.*](https://arxiv.org/abs/1409.3215) Advances in Neural Information Processing Systems (NeurIPS).
[^cho]: Cho, K., van Merriënboer, B., Gulcehre, C., Bahdanau, D., Bougares, F., Schwenk, H., & Bengio, Y. (2014). [*Learning Phrase Representations using RNN Encoder-Decoder for Statistical Machine Translation.*](https://arxiv.org/abs/1406.1078) Conference on Empirical Methods in Natural Language Processing (EMNLP).
[^chodegrade]: Cho, K., van Merriënboer, B., Bahdanau, D., & Bengio, Y. (2014). [*On the Properties of Neural Machine Translation: Encoder-Decoder Approaches.*](https://arxiv.org/abs/1409.1259) Eighth Workshop on Syntax, Semantics and Structure in Statistical Translation (SSST-8). Figure 4, in section 5.1, plots BLEU against source sentence length.
[^pascanu]: Pascanu, R., Mikolov, T., & Bengio, Y. (2013). [*On the Difficulty of Training Recurrent Neural Networks.*](https://arxiv.org/abs/1211.5063) Proceedings of the 30th International Conference on Machine Learning (ICML). Section 2.1 gives the conditions on $\lambda_1$; section 3.2 introduces gradient clipping.
[^lstm]: Hochreiter, S., & Schmidhuber, J. (1997). [*Long Short-Term Memory.*](https://direct.mit.edu/neco/article/9/8/1735/6109/Long-Short-Term-Memory) Neural Computation, 9(8), 1735-1780. For a gentler walkthrough, see [Christopher Olah's *Understanding LSTM Networks*](https://colah.github.io/posts/2015-08-Understanding-LSTMs/).
[^bahdanau]: Bahdanau, D., Cho, K., & Bengio, Y. (2015). [*Neural Machine Translation by Jointly Learning to Align and Translate.*](https://arxiv.org/abs/1409.0473) International Conference on Learning Representations (ICLR). The paper that introduced attention, and the alignment plots in section 5.2.1 (Figure 3) are worth looking at.
[^luong]: Luong, M.-T., Pham, H., & Manning, C. D. (2015). [*Effective Approaches to Attention-based Neural Machine Translation.*](https://arxiv.org/abs/1508.04025) Conference on Empirical Methods in Natural Language Processing (EMNLP). Compares dot product, bilinear and additive scoring functions.
[^vaswani]: Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). [*Attention Is All You Need.*](https://arxiv.org/abs/1706.03762) Advances in Neural Information Processing Systems (NeurIPS). For a highly visual walkthrough of the resulting architecture, see [Jay Alammar's *The Illustrated Transformer*](https://jalammar.github.io/illustrated-transformer/).
[^flax]: [Flax documentation](https://flax.readthedocs.io/en/stable/key_concepts.html)
Generated the thumbnail image using Google's Gemini.
