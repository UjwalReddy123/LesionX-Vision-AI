# LesionX Vision AI

A modular, Colab-first research framework for patient-centric dermoscopic phenotype modeling and lesion-level analysis.

## Scientific scope

The repository provides implementations for SLICE-3D discovery, patient-disjoint splitting, EfficientNetV2-S visual features, gated multimodal fusion, patient-specific outlier analysis, Set Transformer modeling, calibration, custom image and feature explanations, reporting, and an interactive dashboard.

Patient-level risk, lesion ranking, graph modeling, and longitudinal modeling are executed only when the actual metadata proves that appropriate supervision and identifiers exist. The system does not fabricate labels or patient records.

## Quick start

1. Open `notebooks/00_colab_setup.ipynb` in Google Colab.
2. Mount Google Drive and set `LESIONX_PROJECT_ROOT` to the extracted project directory.
3. Place SLICE-3D files under a dataset directory selected in `config/data_config.yaml` or by environment variables.
4. Run `01_dataset_exploration.ipynb`, then `02_data_preparation.ipynb`, before training.
5. Run the modular training notebooks only after a successful dataset audit.

```bash
pip install -r requirements.txt
pytest -q tests
streamlit run app/streamlit_app.py
```

## Architecture

```mermaid
flowchart LR
  A[Images + Metadata] --> B[Quality / Preprocessing]
  B --> C[EfficientNetV2-S]
  A --> D[Metadata Encoder]
  C --> E[Gated Fusion]
  D --> E
  E --> F[Lesion Embeddings]
  F --> G[Patient k-NN Outlier Analysis]
  F --> H[Set Transformer]
  F --> I[GATv2 Optional]
  H --> J[Supported Patient Outputs]
  F --> K[Lesion Classification]
  K --> L[Custom Explainability]
```

## Dataset integrity

All patient assignments and supervised targets must be discovered from real files. The audit reports unique patients, lesions, images, missing metadata, duplicates, longitudinal candidates, and available patient-level labels. Train, validation, and test assignments are patient-disjoint.

## Limitations

- Actual SLICE-3D files and labels are not included.
- No experimental results are claimed until data has been audited and models have run.
- A morphological outlier is not a malignancy probability.
- Patient risk is enabled only with genuine patient-level ground truth.
- Lesion ranking is enabled only with ranking/relevance supervision; otherwise an explicitly labeled exploratory score may be reported.
- Repeated-lesion longitudinal analysis is enabled only with stable lesion IDs and reliable visit dates.
