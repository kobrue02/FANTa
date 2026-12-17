# Jobs

SLURM scripts for bwUniCluster 3.0.

| Path | Contents |
|---|---|
| `train_tokenizer/` | tokenizer training and sweeps |
| `prep/` | data preparation (use `pretraining_data_gpu.sh` for neural tokenizers) |
| `pretrain/` | model training |
| `eval/` | evaluation |
| `combine/` | merge results and draw figures |
| `generate/` | sample text from a model |
| `experiments/` | full experiment (start with `run_all.sh`) |
| `cluster_status.sh` | your queue, recent jobs and logs |

Most scripts show how to call them in a comment at the top.

```bash
RESULT_KEY=fanta_control sbatch jobs/train_tokenizer/fanta.sh -c configs/train_tokenizer/fanta_spec_control.yml
```
