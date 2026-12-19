# NanoMind · a small language model from scratch

**Open the local Q&A bot** using the [Phase 12 server instructions](#phase-12--story-studio).
If the local server is already running, visit [NanoMind](http://127.0.0.1:8000/).
The original [story studio](http://127.0.0.1:8000/#stories) is still available.

## Training NanoMind to answer questions

The default UI uses the same 5,310,720-parameter TensorFlow network trained
from random weights in this project. The Q&A run starts from TinyStories
epoch 6, skips the next-sentence fine-tune and updates all weights using
only answer and EOS targets. No third-party model is called.

The starter file [qa/facts.jsonl](qa/facts.jsonl) contains 36 short answers
and multiple ways to ask each question. Each line is a JSON object.
The final question on each line is held out for validation. All earlier
questions on that line are training examples. Example for a new topic:

```json
{"questions":["What is a byte?","Define a byte","How many bits are in a byte?"],"answer":"A byte contains eight bits."}
```

Use accurate answers and distinct phrasings. Keep question plus answer
within the 256-token context including role markers. This training path
holds all padded examples in RAM and is intended for small datasets.
No TinyStories preprocessing or tokenizer retraining is needed.

**Add your own questions.** From slm_demo, copy the starter file once
and edit the copy in your editor. Append new records, keeping the originals
if you want to retain those topics.

```powershell
Copy-Item qa/facts.jsonl qa/mine.jsonl
```

After editing, train a separate model and measure generated answers:

```powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m nanomind.qa --data qa/mine.jsonl --output checkpoints/mine --epochs 40
.\.venv\Scripts\python.exe -m nanomind.qa_eval --data qa/mine.jsonl --directory checkpoints/mine
```

Stop the previous server before starting your new run on the same port.
Set the following variables in the terminal used to launch Uvicorn:

```powershell
$env:NANOMIND_QA_RUN = "mine"
$env:NANOMIND_QA_DATA = "qa/mine.jsonl"
.\.venv\Scripts\python.exe -m uvicorn nanomind.api:app --app-dir src --host 127.0.0.1 --port 8000
```

To continue the **unchanged starter run**, use
`python -m nanomind.qa --resume --epochs 2` in the project environment
with PYTHONPATH set to src. For the original 40-epoch run from scratch
use `python -m nanomind.qa --epochs 40` only when checkpoints/qa is absent.
When data changes, choose a fresh output and optionally pass
`--base checkpoints/qa` to initialize from the previous Q&A weights.

**What the scores mean.** At epoch 40 greedy decoding exactly matched
36/36 first training questions and 24/36 held-out alternate phrasings.
Run `python -m nanomind.qa_eval` to reproduce the raw test and inspect
checkpoints/qa/answers.json. These questions cover the same facts as the
training set. The scores measure recall and sensitivity to wording.

GET /qa/info lists the supported questions. POST /qa/stream accepts
`{"question":"What is Python?"}`. The UI matches training questions
by normalized wording or matching keywords, then sends the canonical
question to the network for greedy generation. Unknown inputs receive a
fixed message. Matching can miss valid questions. The model does not read
the answer field during generation. Chats are stored in the browser,
and each turn is processed independently. The model has no live search
or general question-answering guarantee. Test with `node frontend/check-qa.mjs`
using Edge and the running starter service.

## Original base model

This project trains a 5,310,720-parameter English story completion model
from random weights on a Windows CPU. It learns to predict the next token.
The current checkpoint has seen stories, so start with a story opening.
Answering questions and following instructions would require further training.

## Returning to the project

Open PowerShell in `slm_demo`. Set the import path once per new terminal.
With the existing files, go straight to generation. Running phases 2–4
again replaces local artifacts.

```powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m nanomind.generate --prompt "Once upon a time"
```

To train **one more epoch** whenever you choose, run this separately:

```powershell
.\.venv\Scripts\python.exe -m nanomind.train --resume --epochs 1
```

The default run is `checkpoints/tinystories-pilot`. Only completed epochs
are saved. Stopping halfway loses that epoch's progress. Wait for the
metrics line before closing PowerShell. Avoid two trainers writing to the
same directory. See phases 6–7 for backups and how to interpret loss.

## Phase 1 · environment and tools

On this laptop we used the Intel i5 CPU and 8 GB RAM. No NVIDIA GPU was
detected. From a fresh checkout with uv and Python 3.11 installed:

```powershell
uv sync --locked --python 3.11
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m pytest tests/test_training.py -q -s
```

| Tool | What it does here |
| --- | --- |
| Python, uv, Git | Python runs the code. uv creates an isolated .venv from pyproject.toml and uv.lock. Git tracks code and documentation. |
| TensorFlow 2.21 | Runs tensor operations on the CPU, streams batches and computes derivatives with GradientTape. |
| Keras 3 | Defines trainable layers and manages AdamW updates. |
| SentencePiece | Learns the BPE vocabulary and converts between text and token IDs. |
| NumPy | Packs integer records and samples the next token from probabilities. |
| TensorBoard | Plots per-epoch measurements saved as event files. |
| pytest | Checks preprocessing, tokenization, batching, attention, gradients and decoding. |

`runtime.py` sets random seeds and requests deterministic operations.
The first test teaches a tiny network a repeating four-token pattern in
20 updates. It verifies that gradients can lower loss. It creates no
story checkpoint. The full suite needs the tokenizer from phase 3.

## Phase 2 dataset preparation

Run in PowerShell inside slm_demo. Use `uv sync --locked --python 3.11`
to recreate the environment if needed.

```powershell
.\.venv\Scripts\python.exe src/nanomind/prepare.py
.\.venv\Scripts\python.exe -m pytest tests/test_prepare.py -q
```

The first run caches the first 500 training rows from
[TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories)
in data/raw. Use --limit 1000 for a larger sample or --input path.jsonl
for local UTF-8 rows with a text field. Use --output to choose a new
directory. Each run replaces the split files and stats.json there.

The script normalizes Unicode and whitespace, rejects damaged text and
stories under 20 words, then removes case-insensitive duplicates.
Content hashes assign roughly 90/5/5 percent to train, validation and test.
These are local development splits. Train the tokenizer only on
data/processed/train.jsonl. The terminal histogram groups lengths by
hundreds of words, with bin 5 covering 500 words and above.

## Phase 3 tokenizer

Run from slm_demo after Phase 2. The training command replaces the tokenizer
artifacts. Keep the same model file with any future tokenized data and
checkpoints because retraining can change token IDs.

```powershell
uv sync --locked --python 3.11
.\.venv\Scripts\python.exe src/nanomind/tokenizer.py
.\.venv\Scripts\python.exe -m pytest -q
```

SentencePiece learns 8,192 BPE entries from train.jsonl only. Byte fallback handles unseen characters. The script verifies exact decoding on each split and writes tokenizer/tokenizer.json with counts excluding boundary tokens.
The .model file is used for inference and .vocab lists the pieces and scores.

From Python with src on the import path and slm_demo as the working directory:

```python
from nanomind.tokenizer import Tokenizer

tok = Tokenizer()
ids = tok.encode("Once upon a time", bos=True, eos=True)
print(ids, tok.decode(ids))
```

IDs 0 through 3 represent padding, unknown, beginning and end respectively.
The literal role markers <user>, <assistant> and <system> map to IDs 4–6.

## Phase 4 TensorFlow batches

From slm_demo in PowerShell, rebuild after changing the source splits or
tokenizer. The loader checks the tokenizer hash before reading records.

```powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m nanomind.dataset
.\.venv\Scripts\python.exe -m pytest -q
```

Each split has its own TFRecord file under data/tokenized. Stories are
wrapped in BOS and EOS. Adjacent records overlap by one token to preserve
every prediction pair. The final record is padded and partial batches are kept.

```python
from nanomind.dataset import dataset

train = dataset("train", batch_size=8)
inputs, targets, weights = next(iter(train))
```

All three tensors have shape [batch, 256]. Inputs and next-token targets
are int32. Multiply per-token loss by the float32 weights and divide the
sum by the sum of weights. Padding and EOS-to-BOS transitions have zero
weight. Stories packed together can share attention context.

Each iteration is one epoch. Only training records shuffle, with seed 42
and a buffer of at most 1,024 records. Each split prefetches one batch.

## Phase 5 · constructing the Transformer

In [model.py](src/nanomind/model.py), an embedding table turns each integer
into a trainable vector of 256 numbers. A batch of four 256-token examples
becomes a tensor of shape [4, 256, 256]. Each of four decoder blocks does
the following:

1. RMSNorm scales each vector by its root mean square to stabilize the inputs.
2. Linear projections create queries, keys and values. Each of four heads
   compares a 64-dimensional query with keys to decide how to mix values.
3. RoPE rotates queries and keys according to token position. The causal
   mask blocks future positions before softmax turns scores into weights.
4. A residual connection adds the attention result to the original input.
5. After another RMSNorm, SwiGLU uses one activated projection to gate
   another, then projects 704 features back to 256. A second residual adds
   this result. Dropout randomly drops 10% of branch outputs during training.

The final normalization feeds a projection using the same embedding table
in reverse. This weight tying saves a second large matrix. Each position
produces 8,192 raw scores called logits. During training all positions can
be scored together because the causal mask prevents looking ahead.

## Phase 6 · training and saving progress

[train.py](src/nanomind/train.py) compares each prediction with its true
next token using cross-entropy. Assigning a higher probability to the
correct token lowers the loss. GradientTape traces how the loss depends
on each weight. Backpropagation computes the gradient, then AdamW uses
running gradient statistics to update the weights and applies weight
decay. Clipping limits large gradients. One batch gives one update.

NanoMind uses four pre-normalized decoder blocks with RMSNorm, rotary
positions, four causal attention heads, SwiGLU and tied token embeddings.
The default network has 5,310,720 parameters and a 256-token context.

From slm_demo in PowerShell, use a new directory for a fresh run:

```powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m nanomind.train --output checkpoints/experiment-01
```

To continue the existing TinyStories pilot for one additional epoch:

```powershell
.\.venv\Scripts\python.exe -m nanomind.train --resume --epochs 1
```

The CPU pilot uses float32, batches of four, AdamW at a constant 0.0003
and global gradient clipping at 1.0. Each epoch ends with validation and
a checkpoint of the model, optimizer and epoch. The last two are kept.
Inspect metrics.jsonl or run TensorBoard with --logdir checkpoints.
Use the same tokenizer and data when resuming. The manifest checks
tokenizer identity, sequence length and record counts, not story content.
For your own corpus, rebuild the splits, tokenizer and records, and start
a fresh run with a separate output directory. Preserve the original
tokenizer alongside its checkpoint before retraining it.

## Phase 7 · what the first six epochs taught us

An epoch is one pass over the training split. In this pilot, 458 stories
yielded 84,077 scored targets per epoch, including one EOS per story.
The 331 sequences formed 83 batches at batch size four. We evaluated
18 separate stories after each pass. The 24 test stories remain reserved
for final model evaluation. Repeating the same stories adds no new data.

| Epoch | Mean training loss | Validation loss | Training seconds |
| ---: | ---: | ---: | ---: |
| 0 (random weights) | — | 9.073 | — |
| 1 | 6.620 | 6.073 | 77.1 |
| 2 | 5.388 | 5.457 | 85.4 |
| 3 | 4.792 | 5.097 | 62.3 |
| 4 | 4.422 | 4.899 | 61.2 |
| 5 | 4.163 | 4.810 | 55.8 |
| 6 | 3.958 | 4.722 | 63.2 |

These measurements come from the pilot's metrics.jsonl. Training loss
averages predictions as weights change. Validation uses the final weights
with dropout disabled. The first run completed one epoch and the second
added five. Validation improved each time, with smaller gains toward the
end. If validation loss repeatedly rises while training loss falls, the
model may be memorizing training stories. Compare checkpoints before
continuing. Loss measures prediction quality, not factual accuracy.

```powershell
Get-Content checkpoints/tinystories-pilot/metrics.jsonl -Tail 1
.\.venv\Scripts\tensorboard.exe --logdir checkpoints
```

Open http://localhost:6006 to see the curves. Stop TensorBoard with Ctrl+C.
Data, checkpoints and logs are ignored by Git. To preserve epoch six
before older checkpoints rotate out, use a new backup folder while the
trainer is stopped:

```powershell
New-Item -ItemType Directory -Path checkpoints/archive-epoch6 -ErrorAction Stop
Copy-Item checkpoints/tinystories-pilot,tokenizer,data -Destination checkpoints/archive-epoch6 -Recurse
```

For your own data, work in a separate project copy so the original paths
stay intact. Place UTF-8 JSONL in data/raw/my_dataset.jsonl with one
`{"text": "..."}` object per line. Include at least 20 words per document.
Run phase 2 with `--input data/raw/my_dataset.jsonl`, check stats.json for
three nonempty splits, repeat phases 3 and 4 and train with a new --output.
Changing vocabulary changes what embedding rows mean.

## Phase 8 · generating a continuation

[generate.py](src/nanomind/generate.py) checks the tokenizer fingerprint,
restores the latest checkpoint and encodes the prompt with BOS. It scores
the next token, selects one, appends it and repeats until EOS or the token
limit. It prints the prompt and continuation together. No weights change.

```powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m nanomind.generate --prompt "A little fox found a key" --max-new-tokens 80 --seed 7
.\.venv\Scripts\python.exe -m nanomind.generate --prompt "A little fox found a key" --temperature 0 --penalty 1
.\.venv\Scripts\python.exe -m pytest -q
```

| Option | Default | How it changes generation |
| --- | ---: | --- |
| --temperature | 0.8 | Zero selects the highest score. Higher values spread probability across more choices. |
| --top-k | 40 | Keep the highest scoring K tokens. Zero disables this filter. |
| --top-p | 0.9 | After top-K, keep the smallest leading group reaching this probability mass. One disables it. |
| --penalty | 1.1 | Downweight tokens already in context. One disables the penalty. |
| --seed | 42 | Repeat a sampling experiment with the same settings and checkpoint. |
| --max-new-tokens | 64 | Cap the continuation length, measured in pieces rather than words. |

Use --checkpoint-dir for another run and --tokenizer for its matching
.model file. A key/value cache reuses earlier attention calculations.
When the 256-token window fills, the generator recomputes the latest
window. Earlier words remain visible in the output but no longer guide
the next prediction.

With the default seed and prompt, epoch six began “Once upon a time there
was a girl named Jane.” Later it repeated “were were” and switched
characters. Compare the same prompts across epochs to see how grammar,
repetition and story consistency change.

## Phase 9 · evaluating the model

Run from slm_demo after training finishes. The default command compares
retained checkpoints using validation data and three fixed story prompts.

```powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m nanomind.evaluate
Get-Content checkpoints/tinystories-pilot/evaluation.json
```

[evaluate.py](src/nanomind/evaluate.py) reads the active TFRecords and
matching tokenizer. Use --checkpoint-dir for a different training run.
The lowest validation loss wins. Add --test only for a final check. This
scores that winner alone on the test split and writes evaluation-test.json
instead. Each command replaces its own report. The first test result is
recorded below. Use validation for further tuning so the test stories
do not influence checkpoint selection.

| Checkpoint and split | Scored tokens | Loss | Perplexity | Top-1 accuracy |
| --- | ---: | ---: | ---: | ---: |
| Epoch 5 validation | 3,739 | 4.810 | 122.69 | 23.62% |
| Epoch 6 validation | 3,739 | 4.722 | 112.40 | 24.39% |
| Epoch 6 test | 4,737 | 4.548 | 94.46 | 25.61% |

The evaluator sums cross-entropy across valid positions and divides by
their count. Perplexity is the exponential of this mean loss. Lower is
better when comparing on the same data with the same tokenizer. Accuracy
counts how often the most probable token exactly matched the next token.
Many continuations can be reasonable, so inspect the saved samples too.

The validation minus training loss gap grew from 0.647 to 0.764. Training
is improving faster than validation. Validation still improved, so this
alone does not establish overfitting. The two splits are small and differ
in difficulty. A lower test loss does not imply additional learning.

After a short warm-up, the CPU produced 4.64 and 5.04 new tokens per second
for epochs 5 and 6 respectively. Timing includes prompt processing and
sampling, excludes checkpoint loading and varies with CPU load. Both
models repeated 1.45% of three-token sequences within continuations across
three prompts (seed 42, up to 48 new tokens each). Short repeats such as
“were were” and abrupt character changes can escape this measure.
The float32 model weights occupy 20.26 MiB. Total RAM also includes
optimizer state, activations, caches and TensorFlow overhead.

## Phase 10 · supervised fine-tuning for story continuations

Pretraining predicts every eligible token in a story. Supervised fine-tuning
(SFT) teaches a narrower task using an instruction and an example answer.
[finetune.py](src/nanomind/finetune.py) uses the same TinyStories splits.
It takes the first sentence as the opening and the second as the answer.
The test split stays untouched. This simple sentence splitter looks for
whitespace after . ! or ? and can misread abbreviations and quoted dialogue.
Incomplete pairs and pairs longer than 257 tokens are skipped.

An illustrative training example looks like this:

```text
<bos><user>Write the next sentence: A bird sang.<assistant>Lily smiled!<eos>
```

The prompt provides context. Only the tokens in “Lily smiled!” and EOS
count toward the loss. Batches of four are padded to the longest example
in that batch. Padding carries zero weight. The initial run loaded base
epoch 6, started a fresh AdamW optimizer at 0.00005 and updated all model
weights for one epoch. Its separate checkpoint starts at SFT epoch 1.

| First run | Result |
| --- | ---: |
| Training / validation pairs | 458 / 18 |
| Updates | 115 |
| Mean training loss | 3.9466 |
| Answer validation loss before / after | 5.4405 / 4.5926 |
| Training time on this CPU | 48.6 s |

Compare these losses within this task. Phase 9 scored full stories.
With only 18 validation pairs, check several outputs before drawing
conclusions about quality. The model has learned one instruction format.
It can still generate fragments or multiple sentences.

### Try the saved model

Run from slm_demo. The terminal loop treats each opening independently
and uses the same prompt format as training. Type /quit to exit.

```powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m nanomind.finetune --opening "Lily found a little dog."
.\.venv\Scripts\python.exe -m nanomind.finetune --chat
```

### Choose how to continue

**Continue the current fine-tune** with the same examples and optimizer.
This ignores any newer base weights. The manifest checks the tokenizer
and encoded training and validation examples before restoring.

```powershell
.\.venv\Scripts\python.exe -m nanomind.finetune --resume --epochs 1
```

**Train the base further and fine-tune again** with the following sequence.
Use a new directory for each fresh fine-tune. The first command adds one
base epoch. The second reads the latest base weights and starts SFT from
those weights. The third opens the new model.

```powershell
.\.venv\Scripts\python.exe -m nanomind.train --resume --epochs 1
.\.venv\Scripts\python.exe -m nanomind.finetune --output checkpoints/story-sft-v2 --epochs 1
.\.venv\Scripts\python.exe -m nanomind.finetune --output checkpoints/story-sft-v2 --chat
```

On a fresh installation with a trained base and no existing SFT folder,
run `python -m nanomind.finetune` using the project interpreter to create
the default checkpoints/story-sft run. Use --base to select another
compatible base directory. Each run keeps its own metrics.jsonl and
two latest checkpoints. Keep the matching tokenizer and processed splits.

## Phase 11 · running the local REST API

[api.py](src/nanomind/api.py) exposes the trained models over HTTP. FastAPI
routes requests, Pydantic checks JSON fields, and Uvicorn runs the server.
HTTPX is the client used by the integration check. The API reads checkpoints
without training or changing them.

From slm_demo in PowerShell, install the locked dependencies if needed
and start the server. Keep this window open. Ctrl+C stops the server.

```powershell
uv sync --locked --python 3.11
.\.venv\Scripts\python.exe -m uvicorn nanomind.api:app --app-dir src --host 127.0.0.1 --port 8000
```

Open [interactive docs](http://127.0.0.1:8000/docs), expand a route,
choose **Try it out**, edit the JSON and select **Execute**. This is a
local development service without authentication. Keep it on loopback.
TensorFlow startup and the first request for each model may take time.

| Method and route | Purpose |
| --- | --- |
| GET /health | Check that the server responds. Model loading is deferred. |
| GET /models | List run names, latest checkpoints and tasks. |
| GET /model/info?model=story-sft | Load a model and show its dimensions. Defaults to tinystories-pilot. |
| POST /tokenize | Return the token IDs, pieces and count for a text field. |
| POST /generate | Continue a prompt using tinystories-pilot. Returns only the new text. |
| POST /chat | Wrap an opening in the Phase 10 template and use story-sft by default. |
| POST /chat/stream | Send the same response incrementally as server-sent events. |

In a second PowerShell window:

```powershell
$api = "http://127.0.0.1:8000"
Invoke-RestMethod "$api/models"
$body = @{prompt="Lily saw a bird."; max_new_tokens=32; seed=42} | ConvertTo-Json
Invoke-RestMethod "$api/chat" -Method Post -ContentType application/json -Body $body
Invoke-RestMethod "$api/generate" -Method Post -ContentType application/json -Body $body
Invoke-RestMethod "$api/tokenize" -Method Post -ContentType application/json -Body '{"text":"Hello world"}'
```

For generation and chat use a nonempty prompt. Optional JSON fields are
model (a run name from /models), max_new_tokens (1–256), temperature,
top_k, top_p, penalty and seed. See Phase 8 for meanings. Each chat
request is an independent next-sentence task. The prompt, BOS and any
chat template must fit 256 tokens. Invalid inputs return 422. Unknown
models return 404. Check the tokenizer and checkpoint if you receive 409.

The server discovers the latest checkpoint per run and caches up to two
loaded models. Restart after replacing a tokenizer or overwriting a run
under the same checkpoint name. Use a single worker to conserve RAM.

### Streaming and verification

Send the same JSON body to POST /chat/stream. Each SSE event has a
`data: ` line containing JSON. Append each delta, including the final
one marked done. The final event also reports model, checkpoint and
generated_tokens. A partial UTF-8 sequence can span multiple token IDs.
The server waits for complete text before sending each piece.

Run these commands in slm_demo to verify the API independently of port 8000.
The script starts a temporary loopback server, exercises both saved models,
compares streamed and regular replies and shuts down the temporary server.

```powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe scripts/check_api.py
.\.venv\Scripts\python.exe -m pytest -q
```

## Phase 12 · Story studio

From PowerShell in slm_demo, start the built app with one server:

```powershell
.\.venv\Scripts\python.exe -m uvicorn nanomind.api:app --app-dir src --host 127.0.0.1 --port 8000
```

Open [the studio](http://127.0.0.1:8000/). The API documentation remains
at [/docs](http://127.0.0.1:8000/docs). Stop the server with Ctrl+C.
For a fresh checkout, restore the matching tokenizer and checkpoints,
run the Python setup in Phase 1 and build the frontend before startup.
The build output is local and ignored by Git.

### Using the studio

1. Select story-sft for the next sentence or tinystories-pilot for a longer
   continuation. The dropdown lists the saved runs at page load. Refresh
   after creating a new run.
2. Type a story opening or choose a starter. Click the token count to see
   SentencePiece pieces and IDs. The count excludes the hidden template.
3. The sliders in the upper right adjust the Phase 8 sampling options.
   Press Enter to send, Shift+Enter for a line break or the square to stop.
4. Open recent stories from the sidebar. Copy a result, reuse its opening
   or delete a saved entry. Each prompt starts an independent prediction.
   The browser stores up to 100 entries and the theme in localStorage.
   Anyone with access to that browser profile can read them.
5. Open Training dashboard to compare training and validation loss by
   epoch for the selected run. Each pair of bars uses the same scale.
   Close and reopen to refresh. Compare losses within the same task.

### Implementation and development

React manages the display and story state. TypeScript checks the request
and component code. Tailwind and CSS style the responsive layout.
Vite bundles the code, icons and fonts into frontend/dist so runtime
requests stay local. FastAPI serves that directory after the API routes.
The browser reads SSE deltas from POST /generate/stream or /chat/stream.
AbortController closes the stream on Stop. GET /metrics?model=story-sft
reads the selected run's metrics.jsonl without starting training.

With Node.js and npm installed, run these from slm_demo when rebuilding:

```powershell
npm.cmd --prefix frontend ci
npm.cmd --prefix frontend run build
```

Restart Uvicorn after the first build. For development, keep Uvicorn
running and use `npm.cmd --prefix frontend run dev` in a second terminal.
Vite proxies API calls to port 8000. For a repeatable UI check with Edge
installed and both pilot models available, run `node frontend/check.mjs`
against the built app on port 8000. Screenshots go to logs/.
