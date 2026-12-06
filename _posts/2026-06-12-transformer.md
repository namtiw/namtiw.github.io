---
layout: post
title: Assembling the Transformer
subtitle: 
thumbnail-img: /assets/img/ml.jpg
mathjax: true
mermaid: true
published: false
tags: [Machine-Learning, Transformer, Self-attention, JAX]
---

<!-- TODO: fix the captions -->

The [previous post]({% post_url 2026-05-02-attention %}) introduced self-attention: Queries, Keys, Values and a softmax. Self-attention enables the model to capture semantic correlation between far apart words, allowing longer inputs. That in turn makes a rich context available to predict the output tokens. Transformers, as introduced in "Attention is all you need"[^vaswani], followed an encoder-decoder architecture with residual connections.

## Transformer encoder-decoder 

Both encoder and decoder are built from the same two sublayers, self-attention followed by a multilayer perceptron. The decoder has an additional cross-attention sublayer which attends over the encoder's output. Modern networks stack several such encoder and decoder layers (6 in the paper). Around the self-attention layer, the paper combines techniques from earlier work, residual connections and layer normalization, with its own additions: scaled dot-product attention, multiple attention heads, masking in the decoder and sinusoidal positional encoding.

<figure>
<pre class="mermaid">
flowchart TB
  SRC["Source tokens<br/>+ positional encoding"]
  TGT["Target tokens so far<br/>+ positional encoding"]
  subgraph ENC["Encoder layer × 6"]
    direction TB
    ESA["Self-attention<br/>every position sees every other"] --> EFF["Feed-forward network"]
  end
  subgraph DEC["Decoder layer × 6"]
    direction TB
    DSA["Masked self-attention<br/>each position sees only its prefix"] --> DCA["Cross-attention<br/>queries from the decoder,<br/>keys and values from the encoder"] --> DFF["Feed-forward network"]
  end
  SRC ==> ENC
  TGT ==> DEC
  EFF ==>|"encoder output"| DCA
  DFF ==> OUT["Linear to vocabulary<br/>→ next target token"]
  classDef input fill:#0f172a,stroke:#38bdf8,stroke-width:1.5px,color:#f8fafc
  classDef attn fill:#4c1d95,stroke:#a855f7,stroke-width:1.5px,color:#f8fafc
  classDef norm fill:#1e293b,stroke:#94a3b8,stroke-width:1.5px,color:#f8fafc
  classDef ff fill:#065f46,stroke:#34d399,stroke-width:1.5px,color:#f8fafc
  classDef out fill:#7c2d12,stroke:#f97316,stroke-width:2px,color:#ffffff
  class SRC,TGT input
  class ESA,DSA attn
  class DCA norm
  class EFF,DFF ff
  class OUT out
</pre>
<figcaption>Encoder-decoder architecture from the paper, 6 layers per stack. Residual connections and layer normalization around each sublayer are omitted.</figcaption>
</figure>

### 1. Residual connections, layer normalization and Scaled dot product attention

Deep neural networks (a high number of hidden layers) are prone to the exploding/vanishing gradient problem.

$$\text{output} = \text{LayerNorm}\left(x + \text{Sublayer}(x)\right)$$

Residual connections, the $x  + $ term, add a sublayer's input back to its output (concept popularised by the ResNet paper[^resnet]). This gives gradients a direct path from the loss back to the early layers, so they do not vanish on the way through many sublayers. Layer normalization[^layernorm] rescales each token's vector to have mean 0 and variance 1 across its features, then applies a learned scale and shift. Keeping activations at a consistent scale from layer to layer stabilizes training and speeds up convergence.


<aside class="aside-box" markdown="1">
<p class="aside-label">Post-norm and pre-norm</p>

The formula above applies the normalization after the residual addition, referred to as post-norm. Pre-norm, $x + \text{Sublayer}(\text{LayerNorm}(x))$, normalizes the sublayer's input instead and adds the sublayer's output back onto the unnormalized residual stream. With post-norm, the gradients of the parameters near the output layer are large at initialization[^xiong], so the Transformer paper uses a learning rate warmup schedule to keep early updates small. Pre-norm trains stably without the warmup in Xiong et al.'s experiments, and the implementation later in this post uses it.
</aside>


Attention scores are scaled by $\sqrt{d_k}$ before the softmax for a related reason: the dot product of two $d_k$-dimensional vectors grows with $d_k$, and large scores push the softmax into saturation, where almost all of the weight lands on one position and the gradients become tiny:

$$\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$


### 2. Multi-head attention

Multi-head attention runs $h$ copies of the mechanism in parallel, each with its own query, key and value projection, and concatenates their outputs. This gives the model more independent representation spaces to allow capturing more context from the input. Intuitively, a sentence consists of multiple relevant contexts to convey full meaning. For instance, resolving a pronoun, tracking which noun a verb agrees with, and finding the object of a preposition are separate lookups.

<figure>
<pre class="mermaid">
flowchart TB
  H["input sequence<br/>(n × d_model)"] ==> A1["head₁<br/>(n × dₖ)"] & A2["head₂<br/>(n × dₖ)"] & A3["…"] & A4["headₕ<br/>(n × dₖ)"]
  A1 & A2 & A3 & A4 ==> CAT["concatenate<br/>(n × d_model)"]
  CAT ==> WO["× W_O"] ==> OUT["output<br/>(n × d_model)"]
  classDef input fill:#0f172a,stroke:#38bdf8,stroke-width:1.5px,color:#f8fafc
  classDef attn fill:#4c1d95,stroke:#a855f7,stroke-width:1.5px,color:#f8fafc
  classDef norm fill:#1e293b,stroke:#94a3b8,stroke-width:1.5px,color:#f8fafc
  classDef ff fill:#065f46,stroke:#34d399,stroke-width:1.5px,color:#f8fafc
  classDef out fill:#7c2d12,stroke:#f97316,stroke-width:2px,color:#ffffff
  class H input
  class A1,A2,A3,A4 attn
  class CAT,WO norm
  class OUT out
</pre>
<figcaption>Multi-head attention with h heads, each with its own W_Q, W_K and W_V at width dₖ = d_model / h.</figcaption>
</figure>

### 3. Masked self-attention

In the Self-attention primitive, as built so far, tokens at every position attend to every other position. This is wrong for the sentence generation use case. A language model generates one token at a time, each conditioned on the tokens before it. If during training position $i$ attends to position $i+1$, the model learns to read the answer off its own input, which will be unavailable when generating using unseen input contexts. In the grid representation of the Attention scores, the upper triangle (key position $j > i$, the query position) is masked, so the $i^{th}$ token's representation is built only from tokens $1$ to $i$ and no later token has any influence on it. The mask is applied before the softmax, with the masked entries set to $-\infty$, which the softmax turns into weights of exactly $0$.

<figure markdown="1">

$$
\underbrace{
\begin{bmatrix}
s_{11} & {\color{#F59E0B}-\infty} & {\color{#F59E0B}-\infty} & {\color{#F59E0B}-\infty} \\
s_{21} & s_{22} & {\color{#F59E0B}-\infty} & {\color{#F59E0B}-\infty} \\
s_{31} & s_{32} & s_{33} & {\color{#F59E0B}-\infty} \\
s_{41} & s_{42} & s_{43} & s_{44}
\end{bmatrix}
}_{\text{masked scores}}
\;\xrightarrow{\;\text{softmax by row}\;}\;
\underbrace{
\begin{bmatrix}
1 & {\color{#F59E0B}0} & {\color{#F59E0B}0} & {\color{#F59E0B}0} \\
\alpha_{21} & \alpha_{22} & {\color{#F59E0B}0} & {\color{#F59E0B}0} \\
\alpha_{31} & \alpha_{32} & \alpha_{33} & {\color{#F59E0B}0} \\
\alpha_{41} & \alpha_{42} & \alpha_{43} & \alpha_{44}
\end{bmatrix}
}_{\text{attention weights, rows sum to 1}}
$$

<figcaption>Causal mask applied to the attention scores before the softmax.</figcaption>
</figure>

### 4. Positional encoding

Sequentially processing input tokens allowed RNNs to capture ordered nature of language syntax. Attention on the other hand reads everything at once, and without a causal mask the mechanism is permutation equivariant: shuffling the rows of the input shuffles the rows of the output in the same way, and each row keeps exactly the same values, so `dog bites man` and `man bites dog` produce the same set of representations, only in a different order.

The paper adds positional embeddings to the input of the network. Using sinusoids allows the model to capture relative distances between tokens alongside the semantic relationships. The paper also tried learned position embeddings, a trainable vector for each position, and found they performed nearly identically.

$$PE_{(pos, 2i)} = \sin\!\left(\frac{pos}{10000^{2i/d_{model}}}\right), \qquad PE_{(pos, 2i+1)} = \cos\!\left(\frac{pos}{10000^{2i/d_{model}}}\right)$$

#### Rotary Position Embeddings

Adding a position signal to the embedding passes on the task of learning the semantics of a token and its position in the sentence up to the network. RoPE[^rope] avoids that. Instead of adding anything to the input, it rotates each query and key vector, in two-dimensional slices, by an angle proportional to its position. Because a dot product between two rotated vectors depends only on the difference of their angles, the score between positions $m$ and $n$ comes out as a function of $m - n$ automatically, so relative position is built into the attention computation rather than something the network has to learn to extract. Most current open models use it. EleutherAI's [write-up](https://blog.eleuther.ai/rotary-embeddings/) is a good resource for further reading.

## The feed-forward network

Also known as a multilayer perceptron [^first]: two linear layers with a non-linearity between them.

$$\text{FFN}(x) = \max(0, xW_1 + b_1)W_2 + b_2$$

The inner width $d_{ff}$ is conventionally four times $d_{model}$, so the vector is projected up, passed through a ReLU, and projected back down. The division of labour is noteworthy: attention is the part of the architecture that moves information between tokens at different positions, and the feed-forward network is the part that does non-linear processing on what a position has collected. Attention is not linear, since its weights come from a softmax of the input, but its output at each position is still a weighted average of value vectors: it mixes information across positions, while the non-linear transformation of each position's features comes from the feed-forward network.

It is also where most of the parameters are. In one layer, four attention projections of $d_{model} \times d_{model}$ come to $4d_{model}^2$, while the feed-forward network's two matrices come to $8d_{model}^2$, roughly two thirds of the layer.

## Decoder-only transformers

The encoder-decoder split makes sense for translation, where there are two distinct sequences: a source sentence to read and a target sentence to write. For autoregressive generation, continuing a sequence one token at a time, there is only one sequence, so the encoder and the cross-attention in the decoder that reads from it are redundant. Dropping both leaves a stack of blocks containing masked self-attention and a feed-forward network. This architecture is the decoder-only transformer network. It is used in GPT[^radford2018] [^radford2019] and essentially every large language model since.

<figure>
<pre class="mermaid">
flowchart TB
  TOK["Token ids"] --> EMB["Token embedding<br/>+ positional encoding"]
  EMB ==> BLK
  subgraph BLK["Block, repeated N times"]
    direction TB
    XB(("x")) --> N1["LayerNorm"] --> SA["Masked multi-head<br/>self-attention"] --> R1(("#43;"))
    XB -. residual .-> R1
    R1 --> N2["LayerNorm"] --> FF["Feed-forward network"] --> R2(("#43;"))
    R1 -. residual .-> R2
  end
  BLK ==> FN["Final LayerNorm"] ==> UNEMB["Linear to vocabulary"] ==> LOG["Logits: one score per<br/>vocabulary token, per position"]
  classDef input fill:#0f172a,stroke:#38bdf8,stroke-width:1.5px,color:#f8fafc
  classDef attn fill:#4c1d95,stroke:#a855f7,stroke-width:1.5px,color:#f8fafc
  classDef norm fill:#1e293b,stroke:#94a3b8,stroke-width:1.5px,color:#f8fafc
  classDef ff fill:#065f46,stroke:#34d399,stroke-width:1.5px,color:#f8fafc
  classDef out fill:#7c2d12,stroke:#f97316,stroke-width:2px,color:#ffffff
  class TOK,EMB,XB input
  class SA attn
  class N1,N2,R1,R2,FN norm
  class FF ff
  class UNEMB,LOG out
</pre>
<figcaption>Decoder-only transformer, as used in GPT. Dotted lines are residual connections.</figcaption>
</figure>


As alluded to above, for the autoregressive task the **training** objective is next-token prediction: given a sequence, predict the token that follows at every position at once. The causal mask allows training on every position of a sequence in one forward pass. The next-token prediction objective generalizes across code generation, language translation and arithmetic given enough training examples for each type of task. Predicting the next token well enough, over a large enough corpus, requires learning whatever structure the corpus contains. To use such a model as a chatbot or assistant, the trained base model goes through **post-training**: supervised fine-tuning on curated examples, then reinforcement learning from feedback. At use time, a system prompt, which is simply tokens prepended to the context, nudges it towards the desired behaviour. ChatGPT and Gemini are products built this way: post-trained models with system prompts and surrounding tooling.

<aside class="aside-box" markdown="1">
<p class="aside-label">Reasoning models, and what a "high effort" setting on a chatbot (likely) does?</p>

A base model trained only on next-token prediction imitates its training corpus. In order to improve a model's reasoning capabilities and getting it to solve complex problems reliably takes a second training stage, reinforcement learning[^deepseekr1]. The model is given a problem, allowed to sample a complete response from its own output distribution, the response is scored and model weights updated such that desired behaviour lead to higher scores and become more likely. The score comes either from a reward model trained on human preference comparisons between pairs of responses[^ouyang], or, for domains where correctness can be checked mechanically, from the check itself, unit tests passing or a math answer matching. Thus, modern language models perform well at tasks whose output correctness can be verified objectively.

From the reinforcement learning, a reasoning model learns to spend tokens before committing to an answer. It spends tokens to: restate the problem, break it into parts, work through them, notice a contradiction and backtrack. These intermediate tokens are ordinary generated tokens, produced by the model. An "effort" or "thinking budget" control is a dial on how many of the tokens the model may spend before it has to answer. When set to high, the model explores more of that intermediate work and usually does better on problems that decompose into steps; turned down, it answers sooner and costs less. Most modern harnesses around base models are not open-sourced hence, in lieu of implementation details this is an educated guess as to how the effort dial actually works.
</aside>

## Implementing it in JAX

The pieces above amount to little code. As in the previous post the implementation uses Flax[^flax], and again it reimplements something the library already provides, [`nnx.MultiHeadAttention`](https://flax.readthedocs.io/en/stable/api_reference/flax.nnx/nn/attention.html), for learning purposes.

### Efficient Multi-Head Attention implementation

By definition, multi-head attention is a set of independent self-attention heads, each with its own query, key and value projections of width $d_k = d_{model} / h$. A direct implementation keeps a list of heads and calls them one after another in `__call__`. The same computation can be done in one pass: a single $d_{model} \times d_{model}$ projection each for queries, keys and values, whose output is split into $h$ slices of width $d_k$, one per head. The reshape and transpose to `(B, H, L, H_dim)` in the code below give each head its own slice, so the heads stay independent while running as one batched matrix multiplication, which is much faster on accelerators. 

```python
class MultiHeadAttention(nnx.Module):
  def __init__(self, n_heads, embed_dim, rngs: nnx.Rngs):
    self.n_heads = n_heads
    self.head_dim = embed_dim // n_heads

    # input: Batch(B), Context Len(L), Embedding dim(E)
    # MultiHead Attention
    #   so each head takes slice of the embeddings
    #   for each token in context as input
    #   therefore, for each head dimensions will be
    #   input: B, L, E // n_heads


    self.q_proj = nnx.Linear(embed_dim, embed_dim, use_bias=False, rngs=rngs)
    self.k_proj = nnx.Linear(embed_dim, embed_dim, use_bias=False, rngs=rngs)
    self.v_proj = nnx.Linear(embed_dim, embed_dim, use_bias=False, rngs=rngs)

    self.out_proj = nnx.Linear(embed_dim, embed_dim, use_bias=False, rngs=rngs)

  def __call__(self, input_ids):
    x = input_ids

    B, L, E = x.shape

    queries = self.q_proj(x)
    keys = self.k_proj(x)
    values = self.v_proj(x)

    # Distributing the embedding across heads
    queries = queries.reshape(B, L, self.n_heads, self.head_dim)
    keys = keys.reshape(B, L, self.n_heads, self.head_dim)
    values = values.reshape(B, L, self.n_heads, self.head_dim)

    # Reshaping so the operations are carried over each token embedding
    # dimension(3), for each token in the sequence (1), for each attention
    # head (2), for each batch input token sequences (0)
    # could use swapaxes here as well; the following reads better to me
    queries = queries.transpose(0, 2, 1, 3)
    keys = keys.transpose(0, 2, 1, 3)
    values = values.transpose(0, 2, 1, 3)

    # scaled
    alignment_scores = queries @ keys.transpose(0, 1, 3, 2)
    alignment_scores = alignment_scores / math.sqrt(queries.shape[-1])

    # causal mask: keep key j <= query i, set future keys to -inf
    causal = jnp.tril(jnp.ones((L, L), dtype=bool))
    alignment_scores = jnp.where(causal, alignment_scores, -jnp.inf)

    alignment_scores = jax.nn.softmax(alignment_scores)

    attention_values = alignment_scores @ values
    attention_values = attention_values.transpose(0, 2, 1, 3)

    attention_values = attention_values.reshape(B, L, E)

    attention_values = self.out_proj(attention_values)

    return attention_values
```

<figure>
<pre class="mermaid">
flowchart TB
  X["x (B, L, E)"] --> P["q_proj, k_proj, v_proj<br/>three E × E linear layers"]
  P -->|"Q, K: split into H heads,<br/>(B, H, L, H_dim) each"| S["Q @ Kᵀ / √H_dim<br/>scores (B, H, L, L)"]
  S --> M["causal mask, then softmax"]
  M -->|"weights (B, H, L, L)"| W["weights @ V"]
  P -->|"V, split the same way"| W
  W -->|"(B, H, L, H_dim), heads merged back to (B, L, E)"| O["out_proj"]
  classDef input fill:#0f172a,stroke:#38bdf8,stroke-width:1.5px,color:#f8fafc
  classDef attn fill:#4c1d95,stroke:#a855f7,stroke-width:1.5px,color:#f8fafc
  classDef norm fill:#1e293b,stroke:#94a3b8,stroke-width:1.5px,color:#f8fafc
  classDef ff fill:#065f46,stroke:#34d399,stroke-width:1.5px,color:#f8fafc
  classDef out fill:#7c2d12,stroke:#f97316,stroke-width:2px,color:#ffffff
  class X input
  class P,S,M,W attn
  class O out
</pre>
<figcaption>Tensor shapes through <code>MultiHeadAttention</code>, with H heads of width H_dim = E / H.</figcaption>
</figure>

Hence, the Transformer takes the above Multi-Head Attention and combines it with Multilayer Perceptrons via layer normalizations and residual connections.

```python
class MLP(nnx.Module):
  def __init__(self, in_features, hidden_features, out_features, rngs: nnx.Rngs):
    self.w1 = nnx.Linear(in_features, hidden_features, rngs=rngs)
    self.w2 = nnx.Linear(hidden_features, out_features, rngs=rngs)

  def __call__(self, x):
    x = jax.nn.relu(self.w1(x))
    x = self.w2(x)
    return x

class Transformer(nnx.Module):
  def __init__(self, embed_dim, n_heads, mlp_hidden_dim, rngs: nnx.Rngs):
    self.attention = MultiHeadAttention(n_heads, embed_dim, rngs)
    self.mlp = MLP(embed_dim, mlp_hidden_dim, embed_dim, rngs)

    self.ln1 = nnx.LayerNorm(embed_dim, rngs=rngs)
    self.ln2 = nnx.LayerNorm(embed_dim, rngs=rngs)

  def __call__(self, input_ids):
    x = input_ids
    norm_x = self.ln1(x)
    attention = self.attention(norm_x)

    x = x + attention
    norm_x = self.ln2(x)

    mlp_output = self.mlp(norm_x)

    return mlp_output + x
```

<figure>
<pre class="mermaid">
flowchart TB
  XIN["x (B, L, E)"] --> LN1["ln1: LayerNorm"] --> ATT["MultiHeadAttention"] --> ADD1(("#43;"))
  XIN -. residual .-> ADD1
  ADD1 --> LN2["ln2: LayerNorm"] --> MLP
  subgraph MLP["MLP"]
    direction TB
    W1["w1: Linear, E → d_ff"] --> RELU["ReLU"] --> W2["w2: Linear, d_ff → E"]
  end
  MLP --> ADD2(("#43;"))
  ADD1 -. residual .-> ADD2
  ADD2 --> XOUT["output (B, L, E)"]
  classDef input fill:#0f172a,stroke:#38bdf8,stroke-width:1.5px,color:#f8fafc
  classDef attn fill:#4c1d95,stroke:#a855f7,stroke-width:1.5px,color:#f8fafc
  classDef norm fill:#1e293b,stroke:#94a3b8,stroke-width:1.5px,color:#f8fafc
  classDef ff fill:#065f46,stroke:#34d399,stroke-width:1.5px,color:#f8fafc
  classDef out fill:#7c2d12,stroke:#f97316,stroke-width:2px,color:#ffffff
  class XIN,XOUT input
  class ATT attn
  class LN1,LN2,ADD1,ADD2 norm
  class W1,RELU,W2 ff
</pre>
<figcaption>The <code>Transformer</code> layer from the code above. Dotted lines are residual connections.</figcaption>
</figure>


A `Transformer` layer maps a `(B, L, E)` input to a `(B, L, E)` output. After the last layer, a final LayerNorm and a linear output head map each position's `E`-dimensional vector to `V` logits, where `V` is the vocabulary size: one score per token in the vocabulary, representing how likely that token is to come next.

## Key Takeaways

- Most of the architecture is scaffolding around the Attention primitive: residual connections so gradients survive the network depth, normalization so activations stay in range, several heads so a layer can attend to more than one thing, and a feed-forward sublayer to supply the non-linearity.
- Two adjustments to the Attention primitive itself, first, scaling by $\sqrt{d_k}$ in order to keep softmax out of its flat region so gradients do not vanish and second, a causal mask, which ensures future tokens do not influence past ones in any way during training. 
- Decoder only for autoregressive generation.

<figure>
<img src="/assets/img/three-transformers.png" alt="Three technical drawings side by side in the same line-art style: William Stanley's 1886 induction coil patent figure, the patent drawing of the Optimus Prime toy in robot form, and the decoder-only stack from this post drawn as a numbered patent figure">
<figcaption markdown="1">Transformer is a loaded term now. <br/>Left, W. Stanley Jr., *Induction Coil*, [US 349,611](https://commons.wikimedia.org/wiki/File:StanleyTransformer2.png) (1886). Centre, H. Obara, reconfigurable toy assembly, [US 4,516,948](https://commons.wikimedia.org/wiki/File:Optimus_Prime_patent.png) (filed 1984). Right, "Attention is all you need", 2017
</figcaption>
</figure>

## References

Inspired by, Andrej Karpathy's [Let's build GPT: from scratch, in code, spelled out](https://youtu.be/kCc8FmEb1nY) builds an equivalent model in PyTorch, Harvard NLP's [The Annotated Transformer](http://nlp.seas.harvard.edu/annotated-transformer/) annotates the original paper with running code, and the [Transformer Explainer](https://poloclub.github.io/transformer-explainer/) runs a real GPT-2 in the browser.

[^vaswani]: Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). [*Attention Is All You Need.*](https://arxiv.org/abs/1706.03762) Advances in Neural Information Processing Systems (NeurIPS). For a highly visual walkthrough of the architecture, see [Jay Alammar's *The Illustrated Transformer*](https://jalammar.github.io/illustrated-transformer/).
[^resnet]: He, K., Zhang, X., Ren, S., & Sun, J. (2015). [*Deep Residual Learning for Image Recognition.*](https://arxiv.org/abs/1512.03385) IEEE Conference on Computer Vision and Pattern Recognition (CVPR).
[^layernorm]: Ba, J. L., Kiros, J. R., & Hinton, G. E. (2016). [*Layer Normalization.*](https://arxiv.org/abs/1607.06450)
[^xiong]: Xiong, R., Yang, Y., He, D., Zheng, K., Zheng, S., Xing, C., Zhang, H., Lan, Y., Wang, L., & Liu, T.-Y. (2020). [*On Layer Normalization in the Transformer Architecture.*](https://proceedings.mlr.press/v119/xiong20b/xiong20b.pdf) Proceedings of the 37th International Conference on Machine Learning (ICML).
[^rope]: Su, J., Lu, Y., Pan, S., Murtadha, A., Wen, B., & Liu, Y. (2021). [*RoFormer: Enhanced Transformer with Rotary Position Embedding.*](https://arxiv.org/abs/2104.09864)
[^radford2018]: Radford, A., Narasimhan, K., Salimans, T., & Sutskever, I. (2018). [*Improving Language Understanding by Generative Pre-Training.*](https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf) OpenAI.
[^radford2019]: Radford, A., Wu, J., Child, R., Luan, D., Amodei, D., & Sutskever, I. (2019). [*Language Models are Unsupervised Multitask Learners.*](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) OpenAI. For a visual walkthrough, see [Jay Alammar's *The Illustrated GPT-2*](https://jalammar.github.io/illustrated-gpt2/).
[^flax]: [Flax documentation](https://flax.readthedocs.io/en/stable/key_concepts.html)
[^ouyang]: Ouyang, L., Wu, J., Jiang, X., Almeida, D., Wainwright, C., Mishkin, P., Zhang, C., Agarwal, S., Slama, K., Ray, A., et al. (2022). [*Training Language Models to Follow Instructions with Human Feedback.*](https://arxiv.org/abs/2203.02155) Advances in Neural Information Processing Systems (NeurIPS).
[^deepseekr1]: DeepSeek-AI (2025). [*DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning.*](https://arxiv.org/abs/2501.12948)
[^first]: The multilayer perceptron was built in [the first post in this series]({% post_url 2026-04-07-MachineLearningBeginning %}).

