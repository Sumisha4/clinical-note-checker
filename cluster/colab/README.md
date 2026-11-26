# Gemma-3-27B notes for E3 on Colab

Writes `data/e3/notes_gemma.jsonl`: one note by Gemma-3-27B-it for each of the 111 E1 and E2
transcripts. Settings of record: **4-bit (bitsandbytes NF4) with bfloat16 compute, greedy
decoding, at most 2,048 new tokens**, run on a Colab L4 (24 GB). Gemma 3 overflows in float16, so
a T4 cannot run it; a 40 GB A100 cannot hold the bfloat16 weights unquantised. About 3 to 4 hours.

1. Accept the licence at huggingface.co/google/gemma-3-27b-it and create a Read token.
2. `bash scripts/bundle_e3_inputs.sh`; put `runs/e3_inputs.zip` in My Drive.
3. New Colab notebook, Runtime → L4 or A100 GPU. Secrets (key icon): `HF_TOKEN`, notebook access on.
4. Setup cell:

   ```python
   import os
   from google.colab import drive, userdata
   drive.mount('/content/drive')
   os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")
   !pip install -q -U bitsandbytes accelerate
   !mkdir -p /content/repo /content/drive/MyDrive/e3_notes && cd /content/repo && unzip -oq /content/drive/MyDrive/e3_inputs.zip
   ```

5. Run cell (add `--limit 2` first to check two notes):

   ```python
   !cd /content/repo && python -m notecheck.write_notes --model hf --hf-model google/gemma-3-27b-it --dtype bfloat16 --out /content/drive/MyDrive/e3_notes/notes_gemma.jsonl
   ```

The output goes to Google Drive line by line. Colab stops when the tab disconnects; rerun both
cells and the writer skips the notes already written. Done when the file has 111 lines.
