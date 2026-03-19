## Reproduction of: _Fruit classification using deep feature maps in the presence of deceptive similar classes_

- yoel polanco
- yoel@usf.edu
- U54474683

---

### Project Overview

This project reproduces the experiments from the referenced paper using the Fruit360 dataset. It trains several deep
learning architectures and evaluates:

- End‑to‑end neural network performance
- Random Forest classifiers trained on deep feature maps extracted from each network

Supported architectures include CNN4, VGG16, ResNet50Model, and EfficientNetB0.

The system automatically reports:

- Test accuracy and loss
- Feature shapes for each extraction mode
- Random Forest performance on extracted features
- CSV summaries saved to the output directory

---

### Dataset

Download and place the Fruit360 dataset in the following structure:

```
data/fruits-360_100x100/fruits-360/Training
data/fruits-360_100x100/fruits-360/Test
```

---

### Running an Experiment

#### Full experiment (deep model + feature extraction + Random Forest)

```bash
python scripts/run_experiment_with_ensembling.py --model CNN4 --dataset-paths "data/fruits-360_100x100/fruits-360/Training" --output-dir outputs --batch-size 32 --img-size 100 100 --epochs 10 --rf-estimators 250 --seed 42
```

#### End‑to‑end model only (no Random Forest)

```bash
python scripts/run_experiment_without_ensembling.py --model VGG16Model --dataset-path "data/fruits-360_100x100/fruits-360/Training" --output-dir outputs --seed 42
```

---

### Stratification Report (Optional)

To inspect how samples are distributed across classes in the train/val/test splits:

```bash
python scripts/stratification_report.py
```

This prints a summary and saves a CSV file with class‑level counts and ratios

---

## Output

Output
Each run produces:

- A CSV comparing end‑to‑end and Random Forest performance
- A CSV listing feature shapes for each extraction mode
- Printed metrics for:
- Neural network test performance
- Random Forest performance for each feature mode

All results are saved in the directory specified by --output-dir.
