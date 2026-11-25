# Qwen3-8B notes for E3 on Kaggle

Writes `data/e3/notes_qwen.jsonl`: one note by Qwen3-8B (4-bit, float16, greedy) for each of the
111 E1 and E2 transcripts. About 2 to 4 hours on a T4.

1. On your machine: `bash scripts/bundle_e3_inputs.sh`. Upload `runs/e3_inputs.zip` to Kaggle as a
   new dataset named `e3-inputs`, visibility **private**.
2. New notebook: Settings → Accelerator **GPU T4 x2**, Internet **on** (needs a phone-verified
   account). Add Input → your `e3-inputs` dataset.
3. One cell:

   ```
   !pip install -q -U bitsandbytes accelerate "transformers>=4.51"
   !mkdir -p /kaggle/working/repo && cd /kaggle/working/repo && unzip -oq /kaggle/input/e3-inputs/e3_inputs.zip || cp -r /kaggle/input/e3-inputs/* .
   !cd /kaggle/working/repo && python -m notecheck.write_notes --model hf --hf-model Qwen/Qwen3-8B --limit 2 --out data/e3/notes_qwen.jsonl
   !head -c 2500 /kaggle/working/repo/data/e3/notes_qwen.jsonl
   ```

   Read the two notes: section headers present, no `<think>` text, not cut short. Then a second cell:

   ```
   !cd /kaggle/working/repo && python -m notecheck.write_notes --model hf --hf-model Qwen/Qwen3-8B --out data/e3/notes_qwen.jsonl
   !wc -l /kaggle/working/repo/data/e3/notes_qwen.jsonl
   ```

4. Use **Save Version → Save & Run All** so it keeps running with the tab closed. A rerun skips the
   notes already in the file, so it resumes from partial output (place a partial file at the same path).
5. Download `notes_qwen.jsonl` from the version's Output; it must have 111 lines. Copy it to
   `data/e3/` and commit it.

Kaggle may unzip an uploaded zip itself; the `cp -r` fallback handles that.
