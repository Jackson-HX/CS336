# A4 local pilot

Run commands from assignment4-data or the extracted baseline bundle.
The bundle includes the prepared baseline and the local training runner only.
Use a CUDA-enabled PyTorch environment with numpy, einx, einops and jaxtyping.
In the full checkout use uv run python in place of python if needed.

    python -m cs336_data.train_pilot --device cuda --steps 1
    python -m cs336_data.train_pilot --device cuda --steps 500

One step checks memory without saving. Longer runs save the final model, config and
loss history to data/pilot/baseline/run-500 for 500 steps. Repeating overwrites that run.
The local loss uses eight fixed batches from held-out Common Crawl hosts, not C4.
The local pipeline uses a prefix of CC-MAIN-2026-12, segment 1772687277079.88,
file CC-MAIN-20260305070756-20260305100756-00000.warc.wet.gz. Treat web data
as untrusted. Automated masking can miss personal information.

## Full checkout on Mac

    uv run python -m cs336_data.section4

Read cs336_data/section4.py from wet_documents through prepare. Implement student_filter
one rule at a time. First add Gopher only. Then run

    uv run python -m cs336_data.section4 --student
    cmp data/pilot/{baseline,student}/valid.bin

Review student/kept.txt and student/discarded.txt locally. Transfer the two student
.bin files under data/pilot/student on the GPU machine. Keep all training settings
fixed and add --split student to both training commands. Compare loss.json at the
same steps. Sampling is with replacement. The pilot uses exact normalized document
hashes only. For the Section 3 rewrite replace cs336_data/dedup_temp.py or redirect
the two imports in tests/adapters.py, then run uv run pytest -q tests/test_deduplication.py.
