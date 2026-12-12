# Cat-Dog Classification

Train a classifier and try it on a photo. The original model resizes each image to 100 × 100 and feeds its 30,000 RGB values into logistic regression. The new model uses histograms of oriented gradients (HOG), local textures, and regional color histograms with an RBF support vector machine (SVM). All three models learn from the photos in this repository.

## Results on the same photos

| Method | Validation (1,000 photos) | Test (1,000 photos) |
| --- | ---: | ---: |
| Always predict cat | 50.0% | 50.0% |
| Raw pixels + logistic regression (`pixels`) | 59.7% | 58.4% |
| Edge, texture and color features + the same logistic regression (`hog-logistic`) | 75.6% | 74.9% |
| Same features + RBF SVM (`hog`, default) | 81.6% | **80.3%** |

The **59.5%** in the original code came from a separate 20% holdout inside the training folder. This comparison uses the repository's train, validation, and test folders. Removing five duplicate photos and three placeholders from training leaves 2,996 cats and 2,996 dogs. The validation and test sets each contain 500 cats and 500 dogs. Both logistic regressions use the original settings (`C=0.1`, `saga`, 30 iterations) with the seed fixed at 42. The raw-pixel baseline reached that iteration limit before converging. [Training exclusions](data/train-exclusions.txt)

We compared three SVM settings on validation, using `(C, gamma)` pairs of `(2, 1)`, `(5, 2)`, and `(10, 4)`. We selected `(5, 2)` before evaluating on the test set. It recognized 415 cats and 388 dogs. Changing just the input features let the original logistic regression recognize 165 more test photos.

## Usage

Run these commands from the repository root with Python 3.11 or 3.12. The optional image picker requires Tkinter.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Train the default model, score it on the test set, classify a single photo, or open the image picker.

```sh
python src/index.py
python src/index.py --evaluate
python src/index.py --predict data/validate/cat/cat.1000.jpg
python src/window.py
```

To reproduce either comparison, use the same model name for training and evaluation.

```sh
python src/index.py --model pixels
python src/index.py --model pixels --evaluate
python src/index.py --model hog-logistic
python src/index.py --model hog-logistic --evaluate
```

Training prints validation results and saves each fitted model under `model/`. The image picker uses the new `hog.joblib` when available and supports the original pixel classifier in older checkouts containing only `cat-dog.pkl`.

[中文 README](README.md)
