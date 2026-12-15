# LoRA vs. full fine-tuning on Banking77

Full fine-tuning classified 2,768 of 3,080 banking queries correctly. Rank-16 low-rank adaptation (LoRA) classified 2,753 correctly, a gap of **15 messages**. It used **44.12% less peak GPU memory** and **34.62% less training time** on a Tesla T4.

[Read the paper](output/pdf/banking77-lora.pdf) · [Read in Markdown](paper/report.md) · [Open the notebook](notebooks/experiments.ipynb) · [Final metrics](results/summary.csv) · [Per-epoch metrics](results/epochs.csv)

## Results

| Method | Accuracy | Macro F1 | Trainable parameters | Time (s) | Peak GPU (MiB) |
|---|---:|---:|---:|---:|---:|
| Frozen encoder | 52.53% | 49.84% | 649,805 | 43.50 | 345.96 |
| LoRA rank 4 | 88.44% | 88.50% | 723,533 | 93.22 | 796.87 |
| LoRA rank 8 | 89.29% | 89.31% | 797,261 | 93.58 | 798.09 |
| LoRA rank 16 | 89.38% | 89.44% | 944,717 | 92.40 | 800.53 |
| Full fine-tuning | 89.87% | 89.87% | 67,012,685 | 141.31 | 1,432.67 |

![Measured training time and peak allocated memory by method](results/figures/resources.png)

Adding rank-4 query and value adapters to the head-only baseline increased the number of correct predictions by 1,106. Moving from rank 8 to 16 added just three. One run per configuration cannot establish a reliable ordering between close scores or timings.

## Design

- [Banking77](https://github.com/PolyAI-LDN/task-specific-datasets/tree/master/banking_data) covers 77 intents. The stratified split of the training data contains 9,002 training and 1,001 validation messages. The official test set contains 3,080 messages.
- [DistilBERT](https://huggingface.co/distilbert/distilbert-base-uncased) uses 64-token inputs. The training split had 27 messages longer than the limit.
- Each run started with an identically initialized classification head. LoRA targets query and value projections in all six blocks with dropout 0.05 and alpha equal to twice the rank. The CSV identifier `lora` means rank 8.
- Training used AdamW for three epochs, batch size 32 and seed 42. The learning rate was 0.00003 for full fine-tuning and 0.0003 otherwise. Each test score uses the final epoch.
- Training time excludes validation, testing and model loading. Memory is the peak PyTorch allocation during training. Weight sizes count trainable tensor bytes and exclude the shared frozen encoder.
- Rank comparisons are exploratory. The rank 8 test result was available before the rank 4 and 16 runs. No model checkpoints or per-query predictions were saved.

![Training loss and validation macro F1 across three epochs](results/figures/learning.png)

## Reproduce the benchmark in Colab

1. Upload [experiments.ipynb](notebooks/experiments.ipynb) to [Google Colab](https://colab.research.google.com/) and select a hosted GPU. The notebook fetches the public dataset and checkpoint.
2. Run the cells in order. The default runs one small gradient check. The original environment used PyTorch 2.14.1+cu130, Transformers 4.57.3, PEFT 0.18.0 and Hugging Face Hub 0.36.2. The notebook pins Transformers and PEFT. Runtime versions and GPU availability can vary.
3. Set `RUN_BENCHMARK = True` in section 5 and run that cell and the export cell. Save the ZIP before releasing the runtime. The notebook rebuilds each model and exports ten CSVs plus two copies of the class distribution chart.

## Verify the published results

Run these commands from the repository root with Python 3.10 or later. No GPU or network is needed for the checks.

```bash
python3 scripts/check.py
```

This checks all 15 epoch records, the derived counts, both paper tables, README results, local links and notebook syntax. It does not execute GPU training. To compare the original Colab archive against the published data, pass its path to the same command.

To inspect a new run separately, choose a new output directory. The importer refuses to overwrite an existing folder.

```bash
python3 scripts/consolidate.py banking77_rerun.zip reruns/trial-01
```

## Edit the report

The [English manuscript](paper/report.md) contains the text, tables and references. The rendering script draws the benchmark charts from the recorded CSVs and uses the original class distribution image. Install [ReportLab](https://pypi.org/project/reportlab/) for the PDF. Poppler’s optional `pdftoppm` refreshes the PNG charts.

```bash
python3 -m pip install -r requirements-report.txt
python3 scripts/report.py
python3 scripts/check.py
```

The manuscript and README describe this specific experiment. Update their interpretation and tables if you replace the recorded data. New measurements should be compared under the same software and hardware conditions.
