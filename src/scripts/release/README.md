# release

Prepare models for release. Run from the repo root with `export PYTHONPATH=src`.

```bash
python -m scripts.release.export_hf export --checkpoint C --shard-dir D --tokenizer-checkpoint T --vocab-json V --out-dir O
python -m scripts.release.render_model_card --fanta F.json --bpe B.json --values V.json --out README.md
python -m scripts.release.scrub_paths DIR [--dry-run]
python -m scripts.release.strip_checkpoint --checkpoint IN.pt --out OUT.pt [--dtype bf16]
```
