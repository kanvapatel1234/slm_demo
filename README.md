# NanoMind

NanoMind is a **5.31-million-parameter language model** built from scratch with TensorFlow and Keras. We trained a decoder-only Transformer on short English stories, then used the same base model for two experiments. One teaches the model to continue a story. The other tests whether it can answer familiar questions when the wording changes.

We trained our own tokenizer and initialized the network with random weights. The model generates answers locally without an external inference API.

## How we approached the problem

```mermaid
flowchart TD
    A[500 TinyStories documents] --> B[Clean, deduplicate and split]
    B --> C[Train a BPE tokenizer on the training split]
    C --> D[Build next-token examples]
    D --> E[Pretrain the Transformer for six epochs]
    E --> F[Fine-tune on sentence pairs]
    E --> G[Fine-tune on question-answer pairs]
    F --> H[Story continuation]
    G --> I[Question answering]
```

### 1. Prepare the data

We chose [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) because its short stories use simple language. That made it easier to inspect what a small model learned about sentence structure and narrative patterns.

The [preprocessing pipeline](src/nanomind/prepare.py) normalizes Unicode and whitespace, filters damaged or very short documents, and removes duplicates. We split whole stories by a hash of their normalized text so the same document stays in the same split across runs.

| Split | Stories | Purpose |
| --- | ---: | --- |
| Training | 458 | Learn the vocabulary and model weights |
| Validation | 18 | Compare checkpoints during development |
| Test | 24 | Evaluate the selected base model |

### 2. Turn text into prediction tasks

We trained an [8,192-token SentencePiece vocabulary](src/nanomind/tokenizer.py) using byte pair encoding (BPE). BPE repeatedly merges frequent neighboring pieces. Common words can become single tokens, while unfamiliar words can be represented by smaller pieces. Byte fallback handles unseen characters.

The [TensorFlow pipeline](src/nanomind/dataset.py) packs stories into 256-token sequences. Each target is the token immediately after its input. A simplified example using words illustrates the shift.

```text
Input     <bos>  Lily   found  a    key
Target    Lily   found  a      key  <eos>
```

Adjacent sequences share one boundary token so no prediction pair is lost at the cut. We exclude padding and transitions between stories from the loss. Each training epoch contains 84,077 scored predictions.

### 3. Build the Transformer

The [model implementation](src/nanomind/model.py) maps each token to a vector of 256 numbers and passes it through four decoder blocks. Each block uses four attention heads.

| Component | Role in NanoMind |
| --- | --- |
| Causal self-attention | Lets each position use earlier tokens while hiding future answers |
| Rotary positional embeddings (RoPE) | Encode relative position by rotating queries and keys |
| RMSNorm | Keeps the scale of activations stable |
| SwiGLU | Uses a learned gate to control which features pass through the feed-forward layer |
| Residual connections | Carry information and gradients across layers |
| Weight tying | Reuses the input embedding table to score the next token, reducing the parameter count |

The final layer produces one score for each vocabulary entry. During generation, the model selects a token, appends it to the context and repeats. A [key/value cache](src/nanomind/generate.py) reuses previous attention calculations.

### 4. Pretrain and evaluate

The [training loop](src/nanomind/train.py) uses cross-entropy to measure how much probability the model assigns to the correct next token. TensorFlow computes gradients through the network, and AdamW updates the weights. Gradient clipping limits unusually large updates.

Validation loss fell from **9.073 before training to 4.722 after six epochs**. We selected epoch 6 using validation loss, then evaluated it on the held-out stories.

| Checkpoint and split | Loss | Perplexity | Next-token accuracy |
| --- | ---: | ---: | ---: |
| Epoch 5 validation | 4.810 | 122.69 | 23.62% |
| Epoch 6 validation | 4.722 | 112.40 | 24.39% |
| Epoch 6 test | 4.548 | 94.46 | 25.61% |

Perplexity is the exponential of average token loss. Lower values indicate better predictions on comparable data. Next-token accuracy counts exact matches between the highest-scoring token and the actual next token. A story can have many plausible continuations, so we also [reviewed generated samples](src/nanomind/evaluate.py) for grammar, repetition and consistency.

## Two fine-tuning experiments

Both experiments started independently from the epoch-6 base checkpoint. We used supervised fine-tuning with **response-only loss**. The model sees the full prompt, but only the answer tokens and the end-of-sequence token contribute to the loss.

### Story continuation

We used the first sentence of each story as an opening and the second sentence as the expected response. The [fine-tuning pipeline](src/nanomind/finetune.py) produced 458 training pairs and 18 validation pairs. After one epoch, response validation loss fell from 5.441 to 4.593. The model learned the response format but still produced grammatical errors and abrupt changes of subject.

### Question answering

We created a [starter dataset](qa/facts.jsonl) with 36 answers covering programming, science, geography, mathematics and everyday topics. Each answer has three question phrasings. We trained on two and reserved the third for validation.

For example, the model learned to answer “What is Python?” and “Explain Python programming.” We then asked “What does Python mean in computing?” to test whether it could recall the same fact from different wording.

After 40 epochs, the [Q&A evaluation](src/nanomind/qa_eval.py) generated complete answers directly from the model using greedy decoding. It compared each answer with the reference text, without the interface's question matcher.

| Evaluation | Exact matches |
| --- | ---: |
| One familiar question per answer | 36 of 36 |
| One held-out phrasing per answer | 24 of 36 |

The model recalled every tested training example, but a change in wording caused 12 exact-match failures. **These results measure recall of known facts.** The experiment did not test knowledge of new topics, and exact matching can reject valid alternative wording.

## How the application answers a question

The [React and TypeScript interface](frontend/src/Assistant.tsx) sends each question to [FastAPI](src/nanomind/api.py). The API compares the wording and keywords with training questions. When it finds a match, it passes the corresponding standard question to NanoMind. The network generates the answer from its learned weights and streams it to the browser.

Unrecognized questions receive a fixed fallback message. This limits unsupported guesses, but it can also reject valid paraphrases. The browser saves chat history for review. Each question is processed independently.

## What remains to be learned

The current Q&A model covers a small set of facts. A broader assistant would need diverse pretraining text, more varied instruction examples and conversations that teach it to use earlier turns. A stronger evaluation would hold out entire topics, test questions with no known answer and check factual correctness alongside wording.
