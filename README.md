# CS336 Spring 2025 Assignment 1: Basics

## Windows CUDA quick start

With an NVIDIA driver and [uv](https://docs.astral.sh/uv/) installed, run in PowerShell from the cloned repository root. For WSL2 use `.venv/bin/python` in place of `.venv\Scripts\python.exe`.

```powershell
uv sync --python 3.12
uv pip install --reinstall-package torch torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\python.exe -c "import torch; print(torch.cuda.get_device_name(0))"
```

Copy the two pre-encoded TinyStories files from the original machine into `data/encoded/` under the clone. Keep the filenames `tinystories-train.uint16.bin` and `tinystories-valid.uint16.bin`. Datasets and training checkpoints are excluded from Git.

Run a short training and validation check with the environment's Python directly to preserve the CUDA build.

```powershell
.venv\Scripts\python.exe -m cs336_basics.train --device cuda --max-iters 20 --warmup-iters 5 --log-interval 1 --eval-interval 10 --eval-iters 3 --checkpoint-interval 10
```

For a full description of the assignment, see the assignment handout at
[cs336_assignment1_basics.pdf](./cs336_assignment1_basics.pdf)

If you see any issues with the assignment handout or code, please feel free to
raise a GitHub issue or open a pull request with a fix.

## Setup

### Environment
We manage our environments with `uv` to ensure reproducibility, portability, and ease of use.
Install `uv` [here](https://github.com/astral-sh/uv#installation) (recommended), or run `pip install uv`/`brew install uv`.
We recommend reading a bit about managing projects in `uv` [here](https://docs.astral.sh/uv/guides/projects/#managing-dependencies) (you will not regret it!).

You can now run any code in the repo using
```sh
uv run <python_file_path>
```
and the environment will be automatically solved and activated when necessary.

### Run unit tests


```sh
uv run pytest
```

Initially, all tests should fail with `NotImplementedError`s.
To connect your implementation to the tests, complete the
functions in [./tests/adapters.py](./tests/adapters.py).

### Download data
Download the TinyStories data and a subsample of OpenWebText

``` sh
mkdir -p data
cd data

wget https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-train.txt
wget https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt

wget https://huggingface.co/datasets/stanford-cs336/owt-sample/resolve/main/owt_train.txt.gz
gunzip owt_train.txt.gz
wget https://huggingface.co/datasets/stanford-cs336/owt-sample/resolve/main/owt_valid.txt.gz
gunzip owt_valid.txt.gz

cd ..
```

