# Tests: data pipeline (`src/v1_mnist/tests/p1_model_training_baseline/data_pipeline/`)

Tests for the code in `component/p1_model_training_baseline/data_pipeline/`. Run them with `python -m pytest src/v1_mnist/tests/p1_model_training_baseline/data_pipeline -q` from the code root.

## Files

| File | What it is |
|---|---|
| `test_class_distribution_figure.py` | Environment Setup & Data Pipeline: class-distribution figure is saved as one PDF (no SVG). |
| `test_data_loader.py` | Split sizes, image shape and range, and that every digit is present in every split. |
| `test_sample_images_figure.py` | The sample-image figure works for any number of classes, for grey and for colour images. |
