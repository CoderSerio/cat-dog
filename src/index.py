"""Train, evaluate or run the cat/dog classifier on one photo."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix

from features import extract_features, make_estimator


ROOT = Path(__file__).resolve().parents[1]
CLASSES = ("cat", "dog")


def pixel_features(path):
    with Image.open(path) as image:
        rgb = image.convert("RGB").resize((100, 100), Image.Resampling.LANCZOS)
    return np.asarray(rgb, dtype=np.float64).ravel() / 255.0


def model_file(method):
    return ROOT / "model" / f"{method}.joblib"


def feature_vector(method, photo):
    if method == "pixels":
        return pixel_features(photo)
    return extract_features(photo)


def dataset(split, method):
    directory = ROOT / "data" / split
    excluded = set()
    if split == "train":
        manifest = ROOT / "data" / "train-exclusions.txt"
        excluded = {line for line in manifest.read_text().splitlines() if line and not line.startswith("#")}
    paths = []
    labels = []
    for label, animal in enumerate(CLASSES):
        examples = [path for path in sorted((directory / animal).glob("*.jpg"))
                    if path.relative_to(ROOT).as_posix() not in excluded]
        if not examples:
            raise ValueError(f"No images in {directory / animal}")
        paths.extend(examples)
        labels.extend([label] * len(examples))

    first = feature_vector(method, paths[0])
    # Preallocate so the raw-pixel baseline never holds two copies of the matrix.
    dtype = first.dtype if method == "hog" else np.float64
    matrix = np.empty((len(paths), first.size), dtype=dtype)
    matrix[0] = first
    for index, path in enumerate(paths[1:], start=1):
        matrix[index] = feature_vector(method, path)
    return matrix, np.array(labels)


def report(model, split, method):
    matrix, labels = dataset(split, method)
    guesses = model.predict(matrix)
    correct = np.count_nonzero(guesses == labels)
    print(f"{split}: {correct}/{len(labels)} correct ({correct / len(labels):.1%})")
    print("Confusion matrix (rows: actual cat/dog, columns: predicted cat/dog)")
    print(confusion_matrix(labels, guesses, labels=[0, 1]))


def train(method):
    matrix, labels = dataset("train", method)
    if method == "hog":
        model = make_estimator()
    else:
        model = LogisticRegression(solver="saga", C=0.1, max_iter=30, random_state=42)
    model.fit(matrix, labels)
    del matrix
    report(model, "validate", method)
    path = model_file(method)
    path.parent.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temp:
        fitted = Path(temp) / path.name
        joblib.dump(model, fitted, compress=3)
        fitted.replace(path)
    print(f"Saved {path}")


def predict_photo(model, method, photo):
    features = feature_vector(method, photo)
    return CLASSES[int(model.predict(features.reshape(1, -1))[0])]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", choices=("hog", "hog-logistic", "pixels"), default="hog",
        help="hog uses an RBF SVM; hog-logistic and pixels use the original logistic regression",
    )
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--evaluate", action="store_true", help="score a saved model on data/test")
    action.add_argument("--predict", type=Path, metavar="PHOTO", help="classify one image")
    args = parser.parse_args()
    if not args.evaluate and args.predict is None:
        train(args.model)
        return
    path = model_file(args.model)
    if not path.is_file():
        parser.exit(1, f"Train this model first with: python src/index.py --model {args.model}\n")
    model = joblib.load(path)
    if args.evaluate:
        report(model, "test", args.model)
    else:
        try:
            print(predict_photo(model, args.model, args.predict))
        except (OSError, ValueError) as error:
            parser.exit(1, f"Could not classify {args.predict}: {error}\n")


if __name__ == "__main__":
    main()
