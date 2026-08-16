# med-mm-rag

Multimodal retrieval-augmented generation over medical text and chest
radiographs: ask a clinical question, or upload a chest X-ray, and get an
answer grounded in retrieved literature, radiology reports and visually similar
cases, with every claim tagged back to its source.

```
                  text question                      chest radiograph
                        |                                   |
        PubMedBERT (768-d) + BM25                  BiomedCLIP image (512-d)
                        |                                   |
                 +-------------+                    +---------------+
                 |   med_text  |                    |   med_images  |
                 | 228k docs   |<---- bridge -------| 7,466 X-rays  |
                 | ~350k chunks|   (reports of the  | + reports     |
                 +-------------+    nearest cases)  +---------------+
                        \                                  /
                         +----- weighted RRF fusion ------+
                                        |
                          tagged context [S1]..[Sn]
                                        |
                              gemma-3-4b-it (vLLM)
                                        |
                            answer + citation check
```

Two vector spaces, used for what each is good at:

| Collection | Encoder | Dim | Contents | Query types |
|---|---|---|---|---|
| `med_text` | MedEmbed-base-v0.1 + BM25 | 768 | PubMedQA abstracts, PubMed abstracts, IU-Xray reports | text |
| `med_images` | BiomedCLIP (shared image/text space) | 512 | 7,466 IU-Xray radiographs, document = its report | text **and** image |

The dense encoder was chosen by measurement, not by reputation — see
`scripts/compare_text_encoders.py`. On 5,000 PubMedQA question→abstract pairs:

| encoder | recall@1 | recall@10 | MRR |
|---|---|---|---|
| PubMedBERT (the original choice) | 0.205 | 0.421 | 0.280 |
| NeuML/pubmedbert-base-embeddings | 0.991 | 0.999 | 0.995 |
| **abhinand/MedEmbed-base-v0.1** | **0.996** | **1.000** | **0.998** |
| BAAI/bge-base-en-v1.5 | 0.995 | 1.000 | 0.997 |

Plain PubMedBERT is a masked-LM, never contrastively trained, so mean-pooling
it does not produce a retrieval space. Re-run the comparison after any encoder
change, and re-check `--compare` on the text benchmark: unequal retriever
quality is what `dense_weight` / `sparse_weight` in the config exist to
correct.

## Setup

```bash
uv venv .venv --python 3.12          # or: python -m venv .venv
uv pip install --python .venv/bin/python -r requirements.txt
```

Model weights must be fetched from a machine with network access — compute
nodes here are offline:

```bash
python scripts/fetch_models.py             # the two encoders
python scripts/fetch_models.py --generator # + gemma-3-4b-it (gated: hf auth login)
```

## Data and index

```bash
python scripts/download_and_prepare.py     # Kaggle + HF downloads (once)
python scripts/prepare_iu_meta.py          # join IU-Xray reports to images
python scripts/build_text_corpus.py        # -> data/processed/text_corpus.jsonl
python scripts/build_index.py --all --reset
```

On the cluster, run the build on a compute node instead:

```bash
sbatch slurm/build_index.sbatch --all --reset
```

`build_index.py` upserts under stable ids (`<doc_id>::c<chunk>`), so re-running
is safe and `--resume` continues an interrupted build.

By default the corpus is PubMedQA + PubMed abstracts + IU-Xray reports.
MedMCQA is available but off (`--sources ...,medmcqa`): its 183k multiple-choice
exam items used to dominate the index, so clinical questions were answered with
test trivia.

## Serving the generator

vLLM is deliberately not in this project's environment — its fastapi/pydantic
pins collide with chromadb's. Point it at an environment that has vLLM:

```bash
sbatch slurm/serve_vllm.sbatch                    # cluster
VLLM_PYTHON=~/infer/bin/python bash scripts/launch_vllm.sh   # local
export MEDRAG_VLLM_BASE_URL=http://<node>:8000/v1
```

## Asking questions

```bash
# text
python scripts/run_rag_demo.py --question "key chest x-ray findings in cardiomegaly?"

# image, optionally with a question
python scripts/run_rag_demo.py --image chest.png --question "is there an effusion?"

# retrieval only - no generator needed
python scripts/run_rag_demo.py --question "..." --retrieval-only

# what is in the index, and how does it answer sample queries
python scripts/inspect_index.py --text-query "right lower lobe consolidation"
```

HTTP API:

```bash
uvicorn src.serving.api_server:app --host 0.0.0.0 --port 8080
curl -s localhost:8080/health
curl -s localhost:8080/qa -H 'content-type: application/json' \
     -d '{"question":"what causes Kerley B lines?"}'
curl -s localhost:8080/qa/image -F file=@chest.png -F question="any cardiomegaly?"
```

## Evaluation

```bash
python scripts/eval_retrieval.py --benchmark text --n 500 --compare
python scripts/eval_retrieval.py --benchmark findings
python scripts/eval_retrieval.py --benchmark all --n 300
python scripts/eval_generation.py --n 100 --exclude-self   # needs the generator
python scripts/compare_text_encoders.py --n 5000           # pick the dense encoder

# on the cluster
sbatch slurm/eval.sbatch --benchmark all --n 300 --compare
sbatch slurm/compare_encoders.sbatch --n 5000
```

Benchmarks are derived from the indexed data, so there is no label file to
maintain:

- **text** — PubMedQA questions → the abstract they came from. The question is
  kept out of the indexed text (it lives in metadata), so this measures
  retrieval rather than string overlap.
- **findings** — "chest x-ray showing cardiomegaly" → images whose report
  carries that label. The meaningful cross-modal measure.
- **crossmodal** — a specific report → that exact study's radiograph. Near
  chance for any model on chest films; reported for completeness.
- **findings_text** — a clinical finding, phrased four ways, → *every* report
  carrying that label. Many-to-one relevance, queries not lifted from the
  documents, and the labels live only in metadata so nothing can be answered by
  string-matching them. This is the benchmark to judge a reranker on; the
  `text` one above is saturated and cannot show a difference.
- **image2text** — a radiograph → its report in the text corpus, through the
  bridge.
- `--eval-csv eval.csv` still runs a hand-written query set.

Cross-encoder reranking (`ncbi/MedCPT-Cross-Encoder`, PubMed-trained) is on by
default. `--rerank` re-runs the A/B against fusion alone:

```bash
python scripts/eval_retrieval.py --benchmark findings_text --rerank
MEDRAG_RERANK=false python scripts/run_rag_demo.py --question "..."   # disable
```

### Measured results

Retrieval, 300 queries against the full index (289k→353k chunks, 7,466 images):

| benchmark | recall@1 | recall@10 | MRR |
|---|---|---|---|
| text — dense only | 0.893 | 0.997 | 0.937 |
| text — BM25 only | 0.843 | 0.977 | 0.893 |
| text — hybrid | 0.913 | 1.000 | 0.952 |
| **text — hybrid + rerank** | **0.947** | **1.000** | **0.971** |
| image → report (bridge) | 0.880 | 0.970 | 0.917 |
| crossmodal (report → its exact study) | 0.003 | 0.010 | 0.005 |

Hybrid beats both of its components, which is the property to re-check after
any encoder change — with the original encoder, dense scored 0.130 recall@10
and dragged hybrid's recall@1 down to 0.130 against BM25's 0.843.

The harder `findings_text` benchmark, 30 labels × 4 phrasings, many-to-one
relevance — this is where reranking is actually visible:

| | recall@1 | recall@10 | MRR | nDCG | precision@10 |
|---|---|---|---|---|---|
| hybrid | 0.342 | 0.692 | 0.450 | 0.308 | 0.297 |
| **hybrid + rerank** | **0.408** | **0.767** | **0.525** | **0.391** | **0.380** |

That contrast is the reason the benchmark exists. On the saturated
question→abstract task a reranker looks like a rounding error; on realistic
finding queries it is worth ~28% relative precision@10.

Cross-modal image retrieval remains the weak axis. On held-out studies with
the fine-tuned encoder, finding→image reaches precision@10 = 0.140 and
recall@10 = 0.760 over a 743-image pool, still very uneven by label (opacity
0.5, cardiomegaly 0.4, thoracic vertebrae 0.0). Instance-level cross-modal is
near chance and is reported only for completeness — most chest films look
alike and most reports read "no acute cardiopulmonary abnormality".

Generation, 100 PubMedQA questions through gemma-3-4b-it:

| setting | verdict accuracy | grounded | retrieval hit | token F1 |
|---|---|---|---|---|
| standard (source abstract retrievable) | 0.68 | 1.00 | 0.97 | 0.288 |
| `--exclude-self` (source abstract removed) | 0.14 | 0.99 | 0.98 | 0.244 |

Read these carefully. The sample is 92 yes / 8 no, so a "always answer yes"
baseline scores 0.92 — accuracy on this skew is weak evidence, which is why the
script now prints the majority-class baseline alongside it. The informative
numbers are **grounded = 1.00** (every citation resolves to a retrieved source)
and **retrieval hit = 0.97**. The drop to 0.14 under `--exclude-self` is the
model hedging to "maybe" in 75% of cases once its evidence is removed — which
is what the system prompt asks it to do, not a regression.

## Fine-tuning the image encoder

Zero-shot BiomedCLIP is trained on PMC figure-caption pairs, not chest films
with structured reports. Adapting it to the 7,466 in-domain pairs:

```bash
sbatch slurm/finetune_clip.sbatch --epochs 10
# then rebuild the image collection with the result
MEDRAG_CLIP_CHECKPOINT=outputs/biomedclip_iu/biomedclip_iu.pt \
  sbatch slurm/build_index.sbatch --images --reset
```

On the held-out test split (388 studies never seen in training):

| | recall@1 | recall@5 | recall@10 | MRR |
|---|---|---|---|---|
| zero-shot BiomedCLIP | 0.013 | 0.050 | 0.081 | 0.043 |
| **fine-tuned** | **0.034** | **0.140** | **0.195** | **0.089** |

Three things make these numbers honest, and each was a trap:

- **Splits are by study, not by image** (`src/data/splits.py`). A study's frontal
  and lateral views share one report, so an image-level split puts near-identical
  pairs on both sides.
- **No horizontal flip** in augmentation. Mirroring a chest film turns a left
  effusion into a right one while the report still says "left".
- **Duplicate reports are masked out of the contrastive loss.** Hundreds of IU
  studies read "No acute cardiopulmonary abnormality"; treating those as
  in-batch negatives trains the model to separate identical texts.

Indexed images carry a `split` tag, so `eval_retrieval.py --image-split test`
scores a fine-tuned encoder only on studies it never trained on. Without that
flag, 77% of the collection is its own training data.

## Fine-tuning the generator (optional)

```bash
pip install peft trl accelerate
python scripts/build_sft_dataset.py --n 20000
python -m src.finetune.train_gemma_lora --epochs 1 --merge
MODEL_PATH=outputs/gemma_med_lora_merged bash scripts/launch_vllm.sh
```

Training examples use the same prompt shape as inference, context block
included, so the adapter learns to use retrieved sources rather than to answer
from memory.

### Faithfulness (Ragas)

`citation_check` in every response is **syntactic**: it verifies a `[S3]` tag
resolves to a retrieved source, not that S3 supports the sentence it is
attached to. A model can cite a real passage for a claim that passage never
makes and still score 1.00. Ragas' faithfulness decomposes an answer into
claims and asks a judge whether each is entailed by the retrieved context.

Ragas cannot share this environment — it pulls langchain, whose pins collide
with chromadb's — so it lives in its own venv and evaluation runs in two
stages, exchanging a plain JSONL:

```bash
uv venv .venv-ragas --python 3.12
uv pip install --python .venv-ragas/bin/python -r requirements-ragas.txt

# stage 1 (main venv): run the real pipeline, dump traces
python scripts/build_ragas_dataset.py --n 100

# stage 2 (isolated venv): score them with an independent judge
.venv-ragas/bin/python scripts/eval_ragas.py \
    --judge-url http://<node>:<port>/v1 --judge-model openai/gpt-oss-120b
```

The judge must not be the model being graded, and should not be from its
family — a model scoring its own output inflates faithfulness. These runs used
`openai/gpt-oss-120b` (independent family, ~60 GiB in MXFP4, one 96 GB card).

#### Results, 100 PubMedQA questions

| | faithfulness | context_precision | context_recall | `citation_resolves` |
|---|---|---|---|---|
| standard (source abstract retrievable) | **0.683** | **0.941** | 0.679 | 1.000 |
| `--exclude-self` (source abstract removed) | 0.391 | 0.188 | 0.084 | 1.000 |

The first row is the one that matters, and it is the reason this metric was
worth adding: **every citation resolves (1.000) while a third of the claims
are not actually entailed by the cited context (faithfulness 0.683)**. Our
`citation_check` cannot see that gap by construction — it matches tags, not
meaning. Treat `grounded: true` in an API response as "the tags are
well-formed", never as "the answer is supported".

`context_precision` of 0.941 is independent corroboration of the retrieval
benchmarks: the passages put in front of the generator really are the relevant
ones. The failure is downstream, in how the generator uses them.

The second row is a stress test, not a regression: with the source abstract
deliberately removed, precision collapses because the relevant passage is gone
by construction, and the model speculates more. Read it as a floor.

Two operational notes, both learned the hard way:

- `--max-tokens` must be generous (default 4096). Faithfulness emits a JSON
  claim list per answer; too small a cap truncates it, the parse fails, and the
  metric silently returns `nan` rather than an error.
- Ragas defaults to 16 concurrent workers and a 180 s job timeout, which one
  vLLM instance cannot serve — every job times out. `--max-workers 8` works.
- Ragas posts usage telemetry externally by default; the script sets
  `RAGAS_DO_NOT_TRACK=true` so nothing leaves the cluster.

The pins in `requirements-ragas.txt` are load-bearing: ragas 0.4.x imports a
langchain-community module that no longer exists, so a plain `pip install
ragas` fails at import.

## Configuration

Everything lives in [`src/config.py`](src/config.py) and each field can be
overridden by an environment variable prefixed `MEDRAG_`:

```bash
MEDRAG_TOP_K=8 MEDRAG_HYBRID=false python scripts/run_rag_demo.py --question "..."
```

Useful ones: `MEDRAG_CHROMA_DIR`, `MEDRAG_VLLM_BASE_URL`, `MEDRAG_TOP_K`,
`MEDRAG_HYBRID`, `MEDRAG_DEVICE`, `MEDRAG_SEND_IMAGE_TO_VLM`,
`MEDRAG_TEXT_ENCODER`, `MEDRAG_DENSE_WEIGHT`, `MEDRAG_SPARSE_WEIGHT`,
`MEDRAG_CLIP_CHECKPOINT`, `MEDRAG_RERANK`, `MEDRAG_RERANK_CANDIDATES`.

Changing `MEDRAG_TEXT_ENCODER` requires rebuilding the text index *and* the
BM25 sidecar (`--text --bm25 --reset`): chunk boundaries are measured in the
encoder's tokens, so the chunk ids the two indexes share both change.

## Layout

```
src/config.py                 all paths, model names and knobs
src/embeddings/               text (PubMedBERT) and image/text (BiomedCLIP) encoders
src/data/chunking.py          sentence-aware chunking measured in encoder tokens
src/embeddings/index_builder.py   Chroma upserts, cosine space, stable ids
src/retrieval/retriever.py    dense + BM25 fusion, cross-modal search, image bridge
src/retrieval/bm25_index.py   sparse index built from the Chroma collection
src/inference/rag_pipeline.py context assembly, tagged sources, citation check
src/serving/                  vLLM client (multimodal) and FastAPI app
scripts/                      data prep, index build, demo, evaluation
slurm/                        cluster jobs for indexing and serving
```

## Notes

- `data/processed/chroma/` is the previous index. It is kept only for
  reference: its image vectors came from a MedCLIP model whose projection heads
  were never loaded (so they were random), and its document ids were `uuid4`,
  which made every hit untraceable. The live index is `chroma_v2/`.
- Answers are generated for clinical decision support and are not a diagnosis.
  The prompt requires the model to cite sources and to defer to a clinician,
  and `citation_check` in every response flags claims tagged to sources that
  were not retrieved.
- **`citation_check` is syntactic.** It confirms a `[S3]` tag points at a
  retrieved source, not that the source supports the sentence. Measured against
  an independent judge, citations resolve 100% of the time while faithfulness
  is 0.683 — roughly a third of claims are not entailed by what they cite. Use
  `scripts/eval_ragas.py` for the semantic number, and do not present
  `grounded: true` to a clinician as evidence an answer is supported.
