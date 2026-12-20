# Diabetic foot ulcer screening and Wagner grading

This repository covers **Pipeline II** of the study *How Much Benchmark Accuracy Survives? A Leakage Audit and External Validation of Diabetic Foot Ulcer Classifiers on Indian Clinical Photographs*. Stage A predicts Normal or Abnormal. Stage B assigns Wagner grades 1 to 4 to images that pass screening. You can run the Stage B benchmark independently.

**EfficientNet-B0** is the default model and the backbone selected for both stages of external evaluation. **DFU-MambaKAN** is the architecture proposed by [Nobel et al. in BioMedInformatics (2026)](https://doi.org/10.3390/biomedinformatics6040057). The implementation trains it from scratch and compares it with four ImageNet-pretrained baselines.

> Research use only. The screening labels, grade predictions and attribution maps have no established role in patient care. The four-class grader does not cover grades 0 or 5.

## Main experiment

The primary benchmark follows the reference paper's **random 70/15/15 image split with seed 42**. Removing 12 byte-identical duplicates from 10,062 JPGs leaves 10,050 images. Sorting by filename and MD5 before permutation gives 7,036 training, 1,507 validation and 1,507 test images. The test class counts differ from the reference paper.

| Wagner grade | 1 | 2 | 3 | 4 |
| --- | ---: | ---: | ---: | ---: |
| This implementation | 344 | 380 | 418 | 365 |
| Nobel et al., Section 3.1 | 336 | 376 | 419 | 376 |

### Wagner results

The random results below come from the [saved Stage B metrics](benchmarks/wagner_random.csv) in manuscript Table V. The grouped comparison comes from Table VI. Each score represents one run.

| Model | Random accuracy | Random macro-F1 | Random macro-AUC | Grouped accuracy |
| --- | ---: | ---: | ---: | ---: |
| **EfficientNet-B0** | 97.35% | 0.9730 | **0.9970** | **64.49%** |
| **DFU-MambaKAN** | 84.07% | 0.8409 | 0.9631 | Incomplete |
| ResNet50 | **97.54%** | **0.9753** | 0.9962 | 62.64% |
| ViT-Tiny | 97.35% | 0.9733 | 0.9951 | 60.74% |
| MobileNetV3-Small | 96.95% | 0.9695 | 0.9952 | 59.78% |

**Why the grouped comparison matters.** In the random split, 1,432 of 1,507 test images (95.02%) share the filename prefix before `.rf.` with a training image. Augmented versions can share this prefix even when their bytes differ. The grouped split keeps each prefix together. The random score therefore has limited value for estimating performance on new photographs. Neither protocol establishes patient independence.

External evaluation used the **random-split** EfficientNet-B0. The manuscript reports 140 correct grades among 320 eligible photographs that passed screening (43.75%). Counting the nine screened-out cases as errors gives 140/329 (42.55%). These are separate from the Kaggle benchmark. The private images and labels are excluded.

## Run Wagner grading locally

Run commands from the repository root, the directory containing `wag5/`. The example uses Python 3.11 and PowerShell. A GPU is recommended for training.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r wag5/requirements.txt
python -m wag5.src.train --help
```

Obtain the [four-class Wagner dataset](https://www.kaggle.com/datasets/khalidsiddiqui2003/dfu-dataset-annotated-into-4-classes) separately. Extract the export so the folders look like this. Each split contains all four grade folders.

```text
wag5/data/wagner_10k/dfu/
    train/Grade 1/      ... Grade 4/
    valid/Grade 1/      ... Grade 4/
    test/Grade 1/       ... Grade 4/
```

Build the random manifest. The script pools the export folders, deduplicates the images and creates a fresh split. Check the printed counts against the table above.

```powershell
python -m wag5.src.audit_and_split --task stage2_wagner
python -m wag5.src.train --model efficientnet_b0 --task stage2_wagner --epochs 25 --batch_size 128
```

Run the proposed architecture on the same manifest with the following command.

```powershell
python -m wag5.src.train --model dfu_mambakan --task stage2_wagner --epochs 25 --batch_size 128
```

The other model names are `resnet50`, `mobilenetv3_small` and `vit_tiny`. Baselines download pretrained weights on first use. Each run uses 224×224 inputs, inverse-frequency weighted focal loss, AdamW and cosine annealing. The trainer selects the checkpoint with the highest validation macro-F1. The split seed controls partitioning. Initialization and batch order can vary. Repeating a model and task reuses the same output filenames.

The [Stage B notebook](wag5/colab_dfu_mambakan_pipeline.ipynb) implements the same random split in Colab. Select `efficientnet_b0` or `dfu_mambakan` in Section 9. Use a private runtime with Kaggle access or supply the Wagner archive as `/content/dfu.zip`.

## Optional screening and inference

For Stage A, place labeled JPGs under `wag5/data/screening/Normal/` and `wag5/data/screening/Abnormal/`. The [screening notebook](wag5/colab_stage_a_screening.ipynb) also supports the [screening dataset on Kaggle](https://www.kaggle.com/datasets/laithjj/diabetic-foot-ulcer-dfu). The archived local export had 1,679 images with 251 held out. The manuscript's Stage A results used a larger Colab export with 358 held out.

```powershell
python -m wag5.src.audit_and_split --task stage1_screening
python -m wag5.src.train --model efficientnet_b0 --task stage1_screening --epochs 25 --batch_size 32
```

The trained weights stay local. Single-stage Grad-CAM only requires the specified stage. Two-stage inference uses both checkpoints for the same architecture. Replace `test_images/example.jpg` with an authorized local image.

```powershell
python wag5/gradcam.py --stage b --model efficientnet_b0 --image test_images/example.jpg
python wag5/infer.py --model efficientnet_b0 --image test_images/example.jpg --no_shap --out_dir wag5/results/example
```

For batch inference, use `--folder test_images` in place of `--image test_images/example.jpg`. Omit `--no_shap` to request SHAP explanations. The local evaluation utility `wag5/compare_results.py` accepts a batch summary CSV and a private Excel workbook with filename and Wagner grade columns.

| Stage | Local trainer output under `wag5/checkpoints/` | Colab export location under `wag5/checkpoints/` |
| --- | --- | --- |
| A | `efficientnet_b0_stage1_screening_best.pth` | `stageA/efficientnet_b0_stageA_best.pth` |
| B | `efficientnet_b0_stage2_wagner_best.pth` | `stageB/efficientnet_b0/efficientnet_b0_best.pth` |

Local trainer names take priority. Use trusted weights. Keep predictions private because the output includes image paths, copies of input images and attribution maps.

## Optional source-image audit

```powershell
python wag5/leakage_free/audit/dataset_audit.py
python wag5/leakage_free/manifests/build_grouped_splits.py
```

The grouped audit uses the full export and 1,770 source prefixes. Across 23 prefixes with mixed grades, the majority grade is used only for stratification. Individual labels are retained. The expected split is 6,910 training, 1,578 validation and 1,574 test images with no prefix or exact hash crossing splits.

For the [grouped Colab experiment](wag5/leakage_free/DFU_Leakage_Free_Training.ipynb), put the generated `wag5/leakage_free/manifests/stage2_grouped_manifest.csv` in the private `MyDrive/DFU_Leakage_Free/` folder. The default audit runs the four pretrained backbones. The notebook's expanded DFU-MambaKAN variant ran out of GPU memory in the study. Its architecture differs from the six-center model in the main workflow.

## Repository scope

This release contains code, cleared notebooks and aggregate Wagner results. Pipeline I, private cohorts, labels, trained weights and per-image manifests are outside this release. Regenerate manifests locally. The `.gitignore` allows only the reviewed paths and Python source locations. Review new paths and clear notebook outputs before committing.
