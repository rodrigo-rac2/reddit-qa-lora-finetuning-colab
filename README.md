# Reddit Q&A fine-tuning with LoRA on a Colab GPU

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/rodrigo-rac2/reddit-qa-lora-finetuning-colab/blob/main/fine_tuning_gpu_colab.ipynb)

External lab ("Fine Tuning w/ GPUs") from Duke University's LLMOps Specialization on Coursera.

The guided lecture fine-tuned `gpt-3.5-turbo` through the OpenAI API on 1,000 top-voted Reddit question/answer pairs
("Marv is a factual chatbot and reddit expert who likes to answer with bullets."). This notebook does the same job
on your own GPU: it fine-tunes the open model [`Qwen/Qwen2.5-1.5B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)
with LoRA, using Hugging Face `transformers`, `peft` and `trl`.

## What the notebook does

1. Checks the GPU and installs the libraries.
2. Loads the Reddit CSVs (upload or Google Drive), or an existing `training_data.jsonl`.
3. Rebuilds the lecture's dataset (top answer per question, top 1,000 by votes) and runs its format checks.
4. Samples the base model on a few questions before training.
5. Fine-tunes with LoRA for 3 epochs (loss only on the answer) and plots train/eval loss.
6. Compares answers before and after, then saves the adapter to Google Drive.

## Run it

1. Open the notebook with the badge above, or upload it at [colab.research.google.com](https://colab.research.google.com/).
2. `Runtime > Change runtime type > GPU`. A free T4 works (about 10 to 15 minutes); Colab Pro's L4 or A100 is faster.
3. Set `DATA_SOURCE` in section 2 and run all cells.

## Data (not included)

The CSVs are too large for this repo and are ignored by `.gitignore`. You need:

| File | Separator | Columns used |
|---|---|---|
| `reddit_questions.csv` | `;` | `id`, `text`, `votes` |
| `reddit_answers_big.csv` | `;` | `q_id`, `text`, `votes` |

They come with the course materials for the LLMOps Specialization fine-tuning lecture. Public Reddit question/answer
dumps with the same idea are on Kaggle and on Hugging Face (for example
[SocialGrep/one-million-reddit-questions](https://huggingface.co/datasets/SocialGrep/one-million-reddit-questions) and
[SocialGrep/ten-million-reddit-answers](https://huggingface.co/datasets/SocialGrep/ten-million-reddit-answers)),
but their column names differ, so you would need to adapt section 3a.

If you already produced `training_data.jsonl` in the previous lab (OpenAI chat format, one `{"messages": [...]}` per line),
set `DATA_SOURCE = "jsonl"` and upload only that file.

## Going further

- Bigger model: `Qwen/Qwen2.5-7B-Instruct` on an A100, or in 4-bit (QLoRA with `bitsandbytes`) on a T4.
- More data: raise `N_EXAMPLES`.
- Reload the saved adapter with `peft.AutoPeftModelForCausalLM` and `merge_and_unload()` for inference.
