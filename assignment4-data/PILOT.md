# A4 single-GPU comparison

Both prepared datasets are in this branch. Run from assignment4-data on Ubuntu
with uv and a compatible NVIDIA driver. No Modal credentials, WET files or
fastText models are needed for these training runs.

    uv venv --python 3.12 .venv-pilot
    uv pip install --python .venv-pilot/bin/python -r requirements-pilot.txt
    source .venv-pilot/bin/activate
    python -c 'import torch; print(torch.cuda.get_device_name(0))'
    python -m cs336_data.train_pilot --device cuda --steps 1
    for split in baseline student; do
        python -m cs336_data.train_pilot --device cuda --split "$split" --steps 500 || break
    done

Each 500-step run samples 256,000 training tokens with replacement. Both use
the same seed, 29.1M parameter model, batch size 2 and 256-token context.
Compare validation_loss at matching steps in data/pilot/{baseline,student}/run-500/loss.json.
The final weights and config are saved alongside the loss history. Repeating a run
overwrites that output. One-step runs do not save a checkpoint.

## Data and scope

GPT-2 uint16 token IDs are reversible. Treat decoded content as untrusted web text.
Source: Common Crawl CC-MAIN-2026-12, segment 1772687277079.88, prefix of
CC-MAIN-20260305070756-20260305100756-00000.warc.wet.gz.
The baseline uses English identification, PII masking and exact document hashing.
The student split adds Gopher, quality, NSFW and toxicity filtering. Automated
masking may miss personal information. The validation files are identical;
evaluation samples eight fixed batches from held-out hosts. This is a local
experiment, not the official 430M model or the C4 evaluation.

The full preprocessing pipeline and classifier tests require additional local
assets (WET, fastText models and training archives) excluded from this branch.
