# data_prep

Check that test and training data do not share sentences:

```bash
PYTHONPATH=src python -m scripts.data_prep.check_spec_content_overlap --spec configs/data/mix_mid.yml
```
