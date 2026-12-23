# Model 6 dataset

The separate dataset is [Sensor Based Aquaponics Fish Pond Datasets](https://www.kaggle.com/datasets/ogbuokiriblessing/sensor-based-aquaponics-fish-pond-datasets), described in the [Data in Brief paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC9253161/). Consult the source for attribution and terms of use.

Place the downloaded Kaggle ZIP at `raw/kaggle_dataset.zip`. Raw and processed data are ignored by Git. The archive used for this run has SHA-256 `c63d297deb862e9adb7b3cfd1a965e879b040dbc9a4bfac666d56015f81d3575`.

From the project root, run `python src/model_6_aquaponics.py --audit` to inspect raw data and `python src/model_6_aquaponics.py` to prepare, evaluate and refit the research model. The script writes reports to `reports/model_6_aquaponics/` and the model to `models/model_6_aquaponics.joblib`.

See [the abstract and evaluation](../../reports/model_6_aquaponics/abstract.md) for geographic relevance, units and limitations. The model is not validated for live monitoring.
