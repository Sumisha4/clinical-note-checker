# Test runs on Kaggle and Colab (Bram's task 6)

Each system runs **once** on each test set (CLAUDE.md rule 1). These hosts cannot see the private
repository, so they get a bundle with no answer key: `notecheck/test_bundle.py` keeps only the
sentences and transcripts, and replaces every id with a random code. The key stays on your machine.

## 0. Pack (on your machine, once)

    .venv/bin/python -m notecheck.test_bundle pack

This writes `runs/test_inputs.zip` (upload it) and `runs/test_bundle_key.json`. **Never upload the
key, and keep it until every score file has been unpacked.** A new pack makes new codes, so score
files from an earlier bundle need the earlier key.

Upload `runs/test_inputs.zip` as a new Kaggle dataset named `test-inputs`, visibility **private**.
For Colab, upload it to your Google Drive.

## 1. Prompted Qwen3-8B on E1, E2, E3 (Kaggle, GPU T4 x2)

Prompt v1 is pinned in `FINAL_PROMPTS`; `--test-set` uses it. Use one notebook version per test set:
a Kaggle session stops at 12 hours, and E2 and E3 are each about 2.5 times E1.

Cell 1 (setup). Kaggle unzips an uploaded zip itself and mounts it under
`/kaggle/input/datasets/<user>/<dataset>/`, not `/kaggle/input/<dataset>/`, so the cell searches for it:

    !pip install -q -U bitsandbytes accelerate "transformers>=4.51"
    import glob, os, subprocess
    os.makedirs("/kaggle/working/repo", exist_ok=True)
    zips = glob.glob("/kaggle/input/**/test_inputs.zip", recursive=True)
    pkgs = [p for p in glob.glob("/kaggle/input/**/notecheck", recursive=True) if os.path.isdir(p)]
    print("zip:", zips, "\nunzipped:", pkgs)
    if zips:
        subprocess.run(["unzip", "-oq", zips[0], "-d", "/kaggle/working/repo"], check=True)
    elif pkgs:
        subprocess.run(f"cp -r {os.path.dirname(pkgs[0])}/* /kaggle/working/repo/", shell=True, check=True)
    !ls /kaggle/working/repo /kaggle/working/repo/data/eval

Cell 2 (set `S` to e1, then e2, then e3 in later versions):

    S = "e1"
    !cd /kaggle/working/repo && python -m notecheck.baselines.run --system qwen --test-set {S} --out /kaggle/working/qwen_{S}.jsonl --resume
    !wc -l /kaggle/working/qwen_{S}.jsonl

**Save Version → Save & Run All**, so it keeps running with the tab closed. Expected lines: e1 2,072,
e2 4,922, e3 4,497. If a version stops early, add its partial `qwen_{S}.jsonl` as an input, copy it to
`/kaggle/working/`, and run again. `--resume` skips statements already scored.

## 2. MiniCheck-7B on E3 (Colab, L4 or A100)

    !pip install -q "minicheck[llm] @ git+https://github.com/Liyan06/MiniCheck.git@main"
    !python -c "import nltk; nltk.download('punkt_tab')"
    !mkdir -p repo && cd repo && unzip -oq /content/drive/MyDrive/test_inputs.zip
    !cd repo && python -m notecheck.baselines.run --system minicheck --test-set e3 --out /content/drive/MyDrive/minicheck_e3.jsonl --resume

Writing to Drive keeps the partial file if the session dies; rerun the last line to resume.
Expected lines: 4,497.

## 3. Back on your machine

For each downloaded file:

    .venv/bin/python -m notecheck.test_bundle unpack --set e3 --scores ~/Downloads/qwen_e3.jsonl --out results/test/qwen_e3.jsonl
    .venv/bin/python -m notecheck.evaluate_e3 --scores results/test/qwen_e3.jsonl --out results/test/qwen_e3_report.json
    .venv/bin/python -m notecheck.evaluate --set e1 --scores results/test/qwen_e1.jsonl --out results/test/qwen_e1_report.json

`unpack` maps the codes back, checks that every statement is scored exactly once, and refuses to
overwrite a score file of record. Commit the score file with the report `evaluate` writes.
