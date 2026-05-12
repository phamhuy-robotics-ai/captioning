"""Feature Extraction Module using Pre-trained Xception"""

import os
import numpy as np
from PIL import Image
from pickle import dump
from tqdm import tqdm
from tensorflow.keras.applications import Xception


def extract_features(directory, output_path="features.p"):
    """
    Extract features from all images in directory using Xception.

    Args:
        directory: Path to image directory
        output_path: Path to save features pickle file

    Returns:
        Dictionary of {image_filename: feature_vector}
    """
    model = Xception(include_top=False, pooling='avg')
    features = {}

    for img in tqdm(os.listdir(directory), desc="Extracting features"):
        filename = os.path.join(directory, img)
        image = Image.open(filename)
        image = image.resize((299, 299))
        image = np.expand_dims(image, axis=0)
        image = image / 127.5
        image = image - 1.0

        feature = model.predict(image, verbose=0)
        features[img] = feature

    dump(features, open(output_path, "wb"))
    print(f"Saved features to {output_path}")
    return features


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--image_dir", type=str, required=True)
    parser.add_argument("--output", type=str, default="features.p")
    args = parser.parse_args()

    extract_features(args.image_dir, args.output)