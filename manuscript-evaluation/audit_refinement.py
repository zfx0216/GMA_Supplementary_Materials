"""Audit two saved RGB images in the paper's [0, 255] pixel space."""

import argparse
import json

import numpy as np
from PIL import Image


def read_rgb(path):
    with Image.open(path) as image:
        if image.mode != "RGB":
            raise ValueError(
                f"{path} is {image.mode}. The metrics require an 8-bit RGB image."
            )
        return np.asarray(image, dtype=np.int16)


def measure(original_path, evaluated_path):
    original = read_rgb(original_path)
    evaluated = read_rgb(evaluated_path)
    if original.shape != evaluated.shape:
        raise ValueError("The images must have equal dimensions.")
    difference = np.abs(evaluated - original)
    return {
        "Number": int(np.count_nonzero(difference)),
        "Intensity": float(difference.mean()),
        "RGB_elements": int(difference.size),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original")
    parser.add_argument("evaluated")
    parser.add_argument("--original-label", type=int)
    parser.add_argument("--evaluated-label", type=int)
    parser.add_argument("--target-label", type=int)
    args = parser.parse_args()
    has_labels = args.original_label is not None and args.evaluated_label is not None
    if (args.original_label is None) != (args.evaluated_label is None):
        parser.error("Supply both --original-label and --evaluated-label.")
    if args.target_label is not None and not has_labels:
        parser.error("--target-label requires the original and evaluated labels.")
    if args.target_label is not None and args.target_label == args.original_label:
        parser.error("The designated target must differ from the original class.")
    result = measure(args.original, args.evaluated)
    if has_labels:
        result["classification_criterion_met"] = (
            args.evaluated_label == args.target_label
            if args.target_label is not None
            else args.evaluated_label != args.original_label
        )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
