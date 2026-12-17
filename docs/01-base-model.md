# 1. Base model: mmBERT-small

The brief fixes the base model: `jhu-clsp/mmBERT-small`. Everything we change is *how it is fine-tuned*; the architecture and the
way the grader loads it (`AutoModelForTokenClassification`, eager attention) stay fixed.

## 1.1 What it is
- **Encoder-only transformer** (BERT family): reads the whole text at once, every token can attend to tokens on both sides.
  Produces one vector per token; good for tagging tasks like NER. (Decoder models like GPT only look left.)
- **Multilingual**: pretrained on text in many languages, so one model handles all 32 languages in our data.
  Cited from memory (mmBERT paper, Marone et al. 2025): ~3T tokens, 1,800+ languages, low-resource languages added late in training ("annealed language learning"). Not re-checked.
- **Pretraining objective**: masked language modelling (MLM) — hide ~30% of tokens, predict them from context. Shipped as `ModernBertForMaskedLM` (**config**).
- Built on the **ModernBERT** architecture (Warner et al. 2024, cited from memory): a 2024 redesign of BERT with rotary positions,
  alternating local/global attention, GeGLU feed-forward layers, no bias terms, long context.

## 1.2 Size and shape (**config**)
| setting | value | meaning |
|---|---|---|
| `num_hidden_layers` | 22 | transformer blocks stacked |
| `hidden_size` | 384 | width of each token vector |
| `num_attention_heads` | 6 | 6 heads × 64 dims each |
| `intermediate_size` | 1152 | feed-forward width (GeGLU) |
| `vocab_size` | 256,000 | token vocabulary (very large: multilingual) |
| `max_position_embeddings` | 8,192 | longest input it supports |
| `local_attention` | 128 | window of local-attention layers |
| `global_attn_every_n_layers` | 3 | every 3rd layer is global |
| `global_rope_theta` / `local_rope_theta` | 160,000 / 160,000 | rotary position frequency base |
| `norm_bias`, `mlp_bias`, `attention_bias` | false | no bias vectors (ModernBERT style) |
| `tie_word_embeddings` | true | MLM output layer reuses the input embedding matrix |
| dropout (all) | 0.0 | no dropout by default |

**Parameter count** (derived from the config, assuming ModernBERT's fused QKV and GeGLU layouts):
- Token embeddings: 256,000 × 384 ≈ **98.3 M** (70% of the model).
- Per layer: QKV 384×1152 + output 384×384 + GeGLU in 384×2304 + out 1152×384 ≈ 1.92 M → × 22 ≈ **42.2 M**.
- Total ≈ **140 M**. The "small" encoder itself is ~42 M; most weights are the vocabulary.
- Practical consequence: the embedding matrix dominates memory and the per-step cost of methods that touch it (FGM, EMA copies ~0.56 GB fp32).

## 1.3 One transformer block
Each of the 22 blocks does, for every token vector `x`:
1. `x = x + Attention(LayerNorm(x))` — mix information across tokens.
2. `x = x + MLP(LayerNorm(x))` — transform each token on its own (GeGLU: two projections, one gated by GELU of the other).

"Pre-norm" (LayerNorm before each sub-layer) keeps training stable. The `x + …` residual connections let information skip layers.

## 1.4 Attention, local vs global
**Attention** (per head): each token builds a *query*; every other token offers a *key* and a *value*. The token's output is the
values averaged with weights = softmax(query·key / √64). That is how "Merkel" can pick up evidence from "Chancellor" three words earlier.

Full attention cost grows with length². ModernBERT alternates:
- **Local layers** (14 of 22): each token sees only a 128-token window (±64) around itself. Cheap, captures nearby context.
- **Global layers** (8 of 22: every 3rd): every token sees the whole document. Carries long-range information (e.g. an entity's first mention).

For our inputs (≤ 256 tokens at eval) the global layers see everything; local layers still limit each step to ±64 tokens.

## 1.5 Positions: RoPE
Transformers have no built-in sense of order. **Rotary position embeddings (RoPE)** rotate each query/key vector by an angle that
depends on its position, so the attention score depends on the *relative* distance between two tokens. `position_embedding_type: sans_pos`
(**config**) = no learned position table; positions come only from RoPE. This is why the model can accept up to 8,192 tokens.

## 1.6 Tokenizer
- Subword tokenizer with a 256k vocabulary (Gemma-2 style, cited from memory). Splits rare words into pieces.
- Pieces per word in our data (**measured**, EDA): en 1.13, es 1.21, de 1.43, ru 1.65, tr 1.87, ko 2.52, **zh 4.70**.
- Median document = 297 tokens; only 17% of docs fit in 256 tokens (**measured**). See page 2 for what truncation does to scoring.

## 1.7 The token-classification head
`AutoModelForTokenClassification` adds a small head on top of the encoder (ModernBERT's prediction head: dense 384→384, GELU,
LayerNorm, then a linear layer 384 → 7 labels). Initialized randomly; trained together with the encoder during fine-tuning.
The grader loads exactly this class (eval condition F2), so we cannot add a CRF or custom head — all improvements must live in the weights.

## 1.8 Attention implementations: eager, sdpa, flash
Same maths, different code:
| implementation | what it is | used for |
|---|---|---|
| `eager` | plain PyTorch matrix multiplies | **required at eval** (`eval_minimal.py` loads with `attn_implementation="eager"`) |
| `sdpa` | PyTorch's fused `scaled_dot_product_attention` kernel | our training default: less memory (5.1 vs 7.8 GB), faster |
| `flash_attention_2` | separate fused library; enables ModernBERT's "unpadding" | not available on our ROCm setup |

Weights are identical whichever implementation trained them; we always reload with `eager` for scoring, exactly like the grader.
Measured (L=512 benchmark): sdpa + length-grouped batches ≈ **1.74×** faster than eager with random batches, quality-neutral.
