"""Training Pipeline for Image Captioning Model"""

import os
import time
import argparse
import numpy as np
from pickle import dump

from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.utils import to_categorical

from data_preprocessing import (
    load_photos, load_clean_descriptions, load_features,
    create_tokenizer, get_max_length
)
from model import define_model


def data_generator(descriptions, photos, tokenizer, max_length, vocab_size, batch_size=32):
    """Generate batches of training data."""
    keys = list(descriptions.keys())

    while True:
        X1, X2, y = [], [], []
        for key in keys:
            photo = photos[key]
            photo = np.asarray(photo)
            if photo.ndim == 2:
                photo = photo[0]

            for desc in descriptions[key]:
                seq = tokenizer.texts_to_sequences([desc])[0]
                for i in range(1, len(seq)):
                    in_seq, out_seq = seq[:i], seq[i]
                    in_seq = pad_sequences([in_seq], maxlen=max_length)[0]
                    out_seq = to_categorical([out_seq], num_classes=vocab_size)[0]

                    X1.append(photo)
                    X2.append(in_seq)
                    y.append(out_seq)

                    if len(X1) == batch_size:
                        X1b = np.array(X1, dtype="float32")
                        X2b = np.array(X2, dtype="int32")
                        yb = np.array(y, dtype="float32")
                        yield ((X1b, X2b), yb)
                        X1, X2, y = [], [], []


def train(dataset_text, dataset_images, descriptions_path, features_path,
          output_dir, epochs=50, batch_size=32):
    """Main training function."""
    os.makedirs(output_dir, exist_ok=True)

    # Load training data
    print("Loading training data...")
    train_file = os.path.join(dataset_text, "Flickr_8k.trainImages.txt")
    train_imgs = load_photos(train_file)
    train_descriptions = load_clean_descriptions(descriptions_path, train_imgs)
    train_features = load_features(train_imgs, features_path)

    print(f"Train images: {len(train_imgs)}")
    print(f"Train descriptions: {len(train_descriptions)}")

    # Create tokenizer
    print("Creating tokenizer...")
    tokenizer = create_tokenizer(train_descriptions)
    dump(tokenizer, open(os.path.join(output_dir, "tokenizer.p"), 'wb'))

    vocab_size = len(tokenizer.word_index) + 1
    max_length = get_max_length(train_descriptions)
    print(f"Vocabulary size: {vocab_size}")
    print(f"Max caption length: {max_length}")

    # Define model
    print("Building model...")
    model = define_model(vocab_size, max_length)

    # Training loop
    steps = max(1, len(train_descriptions) // batch_size)
    train_losses = []

    for i in range(epochs):
        print(f"\nEpoch {i+1}/{epochs}")
        gen = data_generator(
            train_descriptions, train_features,
            tokenizer, max_length, vocab_size, batch_size
        )

        t0 = time.time()
        history = model.fit(gen, epochs=1, steps_per_epoch=steps, verbose=1)
        loss = float(history.history["loss"][0])
        train_losses.append(loss)

        print(f"Epoch {i+1} | Loss: {loss:.4f} | Time: {time.time()-t0:.1f}s")

        # Save checkpoint
        model.save(os.path.join(output_dir, f"model_{i}.keras"))

    # Save training history
    np.save(os.path.join(output_dir, "train_losses.npy"), train_losses)
    print(f"\nTraining complete! Saved to {output_dir}")

    return model, train_losses


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Image Captioning Model")
    parser.add_argument("--dataset_text", type=str, default="/kaggle/input/flickr8k/Flickr8k_text")
    parser.add_argument("--dataset_images", type=str, default="/kaggle/input/flickr8k/Flickr8k_Dataset")
    parser.add_argument("--descriptions", type=str, default="descriptions.txt")
    parser.add_argument("--features", type=str, default="features.p")
    parser.add_argument("--output", type=str, default="models")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=32)

    args = parser.parse_args()
    train(
        args.dataset_text, args.dataset_images,
        args.descriptions, args.features,
        args.output, args.epochs, args.batch_size
    )