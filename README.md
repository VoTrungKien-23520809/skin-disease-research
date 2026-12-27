# Derma · Skin disease classification research

Research artifacts for the undergraduate thesis of **Võ Trung Kiên (23520809)** at the University of Information Technology, VNU-HCM. This repository follows the experiment IDs in Appendix A. It covers two separate tasks: seven-class classification of dermoscopic images from HAM10000 and 23-class classification of clinical photographs from DermNet.

Start with the [test results](results/comparison.csv), [split audits](results/splits/) and [overlap analysis](results/sensitivity.json). The [FastAPI backend](https://github.com/VoTrungKien-23520809/skin-disease-backend) and [Android client](https://github.com/VoTrungKien-23520809/skin-disease-mobile) are maintained separately. This is a research prototype for studying model behavior. It has no clinical validation.

## Main results

Each pair uses the same test images within its dataset. Accuracy is top-1. Macro-F1 gives each class equal weight. The CSV stores fractions and includes macro precision and recall.

| Dataset | Configuration | Correct / total | Accuracy | Macro-F1 |
| --- | --- | ---: | ---: | ---: |
| HAM10000 | [NB69](results/NB69/) · deployed DINOv2-Base, linear head, horizontal flip | 1,869 / 2,003 | 93.31% | 88.54% |
| HAM10000 | [NB80](results/NB80/ensemble_summary.json) · research ensemble | 1,895 / 2,003 | 94.61% | 90.87% |
| DermNet | [NB72](results/NB72/) · deployed DINOv2-Base features with RBF SVM | 3,105 / 4,000 | 77.63% | 75.02% |
| DermNet | [NB81](results/NB81/ensemble_summary.json) · research ensemble | 3,150 / 4,000 | 78.75% | 76.06% |

The ensembles average neural-head probabilities using validation-selected weights. NB80 weights NB69, NB73, NB74, NB76 and NB77 in the ratio **1:1:2:0:2**. NB81 weights NB70, NB78 and NB79 in the ratio **1.5:0.5:1**. The zero weight excludes NB76 at inference.

The [inference benchmark](results/benchmark/summary.csv) measures server-side execution on an RTX 5060 Laptop GPU over 100 images per dataset. Median classification times for the deployed models were **74.9 ms** on HAM10000 and **33.1 ms** on DermNet. Including Grad-CAM took **133.4 ms** and **75.6 ms** respectively. Ensemble classification took **480.3 ms** and **88.1 ms**. These timings exclude network latency. Redownloaded ISIC files were used for HAM timing only. The scores above use the dataset files, before any phone-side JPEG compression.

## How to interpret the scores

The image-level splits approximate a protocol studied by Mohan et al. We cannot establish that the image IDs match the authors' partitions. The test sets were reused across experiments. Treat comparisons as retrospective, even where a run locked its configuration on validation.

| Partition | Train | Validation | Test |
| --- | ---: | ---: | ---: |
| HAM10000 · candidate split, seed 42 | 7,211 | 801 | 2,003 |
| DermNet · random split, seed 42 | 14,009 | 1,550 | 4,000 |

- **HAM10000 overlap.** The 2,003 test images represent 1,886 lesions. For 725 images the same lesion appears in training, and another 50 share a lesion with validation only. On the remaining 1,228 images, macro-F1 was 82.86% for NB69 and 85.00% for NB80. NB69 correctly classified 54 of 68 melanoma images in this subset, compared with 52 for NB80. The gain in overall macro-F1 did not translate into more correct melanoma predictions here.
- **Split comparison.** A supplementary experiment trained DINOv2-Base at 256 px twice with the same settings. On the image-level split, NB41 scored 91.31% accuracy, 87.78% macro-F1 and 74.48% melanoma recall on 2,003 images. On a lesion-level split with no lesion shared between partitions (7,008 / 1,504 / 1,503 images), the NB39 checkpoint tested in NB44 scored 86.29%, 78.00% and 57.49% on 1,503 images. The two test sets share 296 images and each configuration was trained once, so the 5.02-point gap does not isolate the effect of repeated lesions. The main configurations and ensembles were not retrained on the lesion-level split.
- **DermNet overlap.** The audit flagged 405 test images by exact or perceptual hash. NB81 scored 80.22% accuracy on the other 3,595 images. This is a sensitivity analysis on a subset. NB45 uses the separate source partition with 4,002 test images and should be compared separately.
- **Alert policy.** [NB82](results/NB82/test_before_after.json) changed the melanoma threshold among the top three classes from 0.15 to 0.07 for NB69. It left classification scores unchanged. Melanoma images in the lowest alert category fell from 23 to 14, while alerts on benign images rose from 100 to 138 out of 1,596. Among the 68 melanoma images with unseen lesions, 9 remained in the lowest category under both rules. See the [decision criteria](results/NB82/protocol_locked_before_sweep.json) and [validation sweep](results/NB82/validation_sweep.csv).

## Input gate

The app needs to notice uploads that are not skin photographs or, in dermoscopy mode, not dermoscopic images. A logistic regression per mode uses the pooled features of the deployed backbones, which were not retrained. Negatives come mainly from COCO val2017. The [scripts](scripts/input_gate/) run in numeric order and the [aggregate report](results/input_gate/gate_report.json) includes confidence intervals.

| Test images | Clinical mode rejected | Dermoscopy mode rejected |
| --- | ---: | ---: |
| Valid: DermNet or HAM10000, not linked to validation | 17 / 3,948 (0.43%) | 21 / 1,900 (1.11%) |
| Valid: also not linked to classifier training images | 13 / 3,540 (0.37%) | 9 / 1,202 (0.75%) |
| Unrelated: COCO | 1,225 / 1,254 (97.7%) | 1,253 / 1,254 (99.9%) |

- **Independence.** Images linked by lesion, patient, case, SHA-256 or pHash distance up to 4 stay in one part. The classifier test sets were not used for fitting or for the threshold. Seventeen COCO close-ups of human skin were excluded by eye after viewing about 570 of the most skin-like images.
- **Same features everywhere.** Dermoscopy features are the mean of the original and mirrored views in fitting, evaluation and the app. An earlier version mixed one-view and two-view features. Refitting left the HAM10000 and COCO counts unchanged.
- **Real lesions can be rejected.** On all 2,003 HAM10000 test images the gate rejected 22, including 3 of 239 melanomas and 3 of 106 basal cell carcinomas. The service classified all six correctly and raised its cancer alert, so the app shows that alert beside the rejection notice. The classification and alert rules were not changed.
- **The alert also appears on unrelated photos.** Among the 1,254 held-out COCO images, the cancer alert appeared on 76 of the 1,225 rejected in clinical mode (**6.20%**) and on 345 of the 1,253 rejected in dermoscopy mode (**27.53%**). The classifiers know only skin classes, so they assign one to any photo. See [alert counts](results/input_gate/alerts_on_rejected.json). These runs used the original files without phone-side compression.
- **Service check.** On 120 original HAM10000 files the service matched the archived gate decision 120 times and the NB69 class 119 times. See [service checks](results/input_gate/service_checks.json). Strongly compressed ISIC copies of 100 of these images changed the predicted class in 10 cases, with 93 correct in both versions.
- **Limits.** Healthy skin is accepted on purpose. Screenshots and document scans were too few for a reliable rate.

Steps 1–4 extract features and hashes from the image datasets. The private archive contains their outputs, so step 5 can be replayed without images or a GPU. To rebuild everything, run the scripts from one working folder with `coco_excluded.json` in it and set `DERMA_DATA` to a folder with the image datasets, the NB69–NB72 outputs and the backend repository. Steps 1–3, 6 and 7 use the backend environment. Step 4 also needs OpenCV and SciPy.

## Verify the archived results

Install [uv](https://docs.astral.sh/uv/) and run these commands from the repository root. The lockfile covers the local evaluation scripts on Python 3.12. No GPU, images, cloud account or private files are needed for this check.

```sh
uv sync --locked
uv run --locked python scripts/verify.py
```

The verifier recomputes 20 classification rows from confusion matrices, compares them with the recorded metrics, and checks four-view augmentation totals, alert counts, input gate rates and the NB41/NB44 split comparison.

### Replay evaluation with authorized inputs

The private archive `Derma-Research-Inputs-v2.zip` contains split manifests, prediction tables, saved probabilities, selection metadata and the input gate features. It replaces v1, which lacks the gate files. It contains image-level identifiers. Keep it outside Git and share only with authorized reviewers. Extract it at the repository root so the files are under `inputs/`. Then run:

```sh
uv run --locked python scripts/verify.py --replay
```

The replay verifies all 49 files against [input_hashes.json](input_hashes.json), reruns NB80–82, refits the input gate and compares its weights and rates with the deployed version, and checks the ensemble summaries, confusion matrices, alert selection, before/after counts and overlap analysis against the archive. It writes to `reproduced/` and leaves `results/` intact. The [sensitivity script](scripts/sensitivity.py) also computes an exact paired McNemar test at the image level. Multiple images may come from one lesion, so image-level observations can be dependent.

## Experiment index

The 15 Colab notebooks retain their original Vietnamese explanations and experiment numbers. NB80–82 are Python analyses. Only the full runs relevant to the thesis are archived here. Notebook outputs, exploratory pilots, raw images, checkpoints and per-image predictions are excluded from Git.

| ID | Question or configuration | Evidence |
| --- | --- | --- |
| [39](notebooks/39_mohan_dinov2_base_dermnet23_ham10000_colab.ipynb) | HAM10000 lesion-level split, DINOv2-Base at 256 px (training) | [Validation summary](results/NB39/validation_summary.json) |
| [41](notebooks/41_mohan_ham10000_candidate_split_colab.ipynb) | HAM10000 image-level split, DINOv2-Base at 256 px | [Metrics and split audit](results/NB41/) |
| [44](notebooks/44_ham10000_notebook39_dinov2_base_locked_test_colab.ipynb) | Test the NB39 checkpoint on the lesion-level split | [Test metrics](results/NB44/) |
| [45](notebooks/45_mohan_dermnet23_source_split_colab.ipynb) | DermNet source partition, DINOv2-Base at 256 px | [Source baseline](results/NB45/) |
| [60](notebooks/60_ham10000_mohan_candidate_b2_cbam_svm_colab.ipynb) | HAM10000 EfficientNet-B2 + CBAM with external classifiers | [Head comparison](results/NB60/test_comparison.csv) |
| [69](notebooks/69_ham10000_dinov2b_448_llrd_ema_tta_colab.ipynb) | HAM10000 DINOv2-Base at 448 px, layer-wise learning rates, EMA and test-time augmentation | [Selected model](results/NB69/) |
| [70](notebooks/70_dermnet23_mohan_random_split_dinov2b_392_colab.ipynb) | DermNet random partition, DINOv2-Base at 392 px | [Linear baseline](results/NB70/) |
| [71](notebooks/71_ham10000_nb69_gradcam_svm_colab.ipynb) | Frozen NB69 features, classifier comparison and Grad-CAM | [HAM heads](results/NB71/) |
| [72](notebooks/72_dermnet23_nb70_gradcam_svm_colab.ipynb) | Frozen NB70 features, classifier comparison and Grad-CAM | [DermNet heads](results/NB72/) |
| [73](notebooks/73_ham10000_aug4x_dinov2b_cbam_colab.ipynb) | HAM10000 DINOv2-Base + CBAM, four training views | [Augmentation and metrics](results/NB73/) |
| [74](notebooks/74_ham10000_aug4x_b2_cbam_from_nb60_colab.ipynb) | Fine-tune NB60 with four training views at 260 px | [Augmentation and metrics](results/NB74/) |
| [76](notebooks/76_ham10000_nb69_continue_colab.ipynb) | Continue training NB69 at 448 px | [Training history and metrics](results/NB76/) |
| [77](notebooks/77_ham10000_dinov2b_518_seed43_colab.ipynb) | HAM10000 DINOv2-Base at 518 px, training seed 43 | [Metrics](results/NB77/) |
| [78](notebooks/78_dermnet23_aug4x_b2_cbam_colab.ipynb) | DermNet EfficientNet-B2 + CBAM at 300 px, four training views | [Augmentation and metrics](results/NB78/) |
| [79](notebooks/79_dermnet23_dinov2b_448_seed43_colab.ipynb) | DermNet DINOv2-Base at 448 px, training seed 43 | [Metrics](results/NB79/) |
| [80](scripts/ensemble.py) | HAM10000 weighted ensemble, argument `ham` | [Ensemble](results/NB80/) |
| [81](scripts/ensemble.py) | DermNet weighted ensemble, argument `derm` | [Ensemble](results/NB81/) |
| [82](scripts/mel_alert_rule.py) | Select the HAM alert rule on validation, then evaluate on test | [Alert trade-off](results/NB82/) |

### Reading the original run metadata

- NB74 uses `efficientnet_b2.ra_in1k` with CBAM. A copied configuration field mentions DINOv2. Logistic regression led the three separately fitted classifiers with **90.89% validation** and **91.26% test** accuracy. The network's own head scored **91.01% validation** and **91.51% test**. It was outside that three-way selection.
- NB72 uses the DermNet checkpoint from NB70 despite an inherited NB69 label. Notebook Grad-CAM illustrates the neural head. The deployed DermNet explanation differentiates the continuous SVM score in the backend.

## Retrain in Google Colab

1. Use a GPU runtime and a fresh `MyDrive/KLTN_Skin_Disease/` directory. The notebooks install their own training dependencies and fetch [HAM10000](https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000) and [DermNet](https://www.kaggle.com/datasets/shubhamgoel27/dermnet) through KaggleHub. Ensure dataset access and follow the source terms. Keep credentials in Colab Secrets.
2. Copy the split files listed below from the private `inputs/` folder into the Drive project directory, preserving the relative paths. The lesion-level manifest `ham10000_fixed_split_manifest.csv` is not in the v2 archive and is available from the author. Keep cached prediction folders separate from fresh training outputs. NB60 now reads the same hash-checked split CSV from Drive instead of embedding it.
3. Review the settings cell before running all cells. NB45 and NB60 default to `full`. The other notebooks default to `pilot`. Use `RUN_MODE = "full"` for the reported protocols and `SPLIT = "mohan"` where supported. Keep seed 42 for the partition even when training with seed 43. Check the final cell for runtime disconnection.
4. Run **60 → 74**, **69 → 71 and 76**, and **70 → 72** in dependency order. NB74 needs `selected_ema.pt` from NB60. Keep each full output directory, including the checkpoint and selection files, for the dependent notebooks. NB73 and NB77 train independently. NB78 and NB79 use the fixed NB70 partition. NB45 is a separate baseline. NB41 trains independently. For the lesion-level run, set `DATASET = "ham10000"` in NB39, then run **39 → 44**. NB44 also compares against saved predictions from an earlier EfficientNet-B2 run that is not archived here.
5. In NB73, NB74 and NB78, four views per training image yield 28,844 HAM10000 or 56,036 DermNet training views per epoch. Validation and test counts stay fixed. Newly trained runs may differ with library versions, hardware and random sampling. The replay command checks the original saved inputs only.

```text
experiment41_mohan_ham10000_split_seed42/ham10000_mohan_candidate_split_seed42.csv
data_split_ham10000/ham10000_fixed_split_manifest.csv
experiment45_mohan_dermnet23_source_split_seed42/dermnet23_mohan_source_split_seed42.csv
experiment45_mohan_dermnet23_source_split_seed42/split_audit_seed42.json
70_dermnet23_mohan_random_split_dinov2b_392/dermnet23_mohan_random_split_seed42.csv
```
