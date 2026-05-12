"""Evaluation Module - BLEU Score Calculation"""

import os
import re
import glob
import numpy as np
from pickle import load
from nltk.translate.bleu_score import corpus_bleu
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences


def load_doc(filename):
    with open(filename, "r") as f:
        return f.read()


def load_photos(filename):
    file = load_doc(filename)
    photos = file.split("\n")[:-1]
    return photos


def load_clean_descriptions(filename, photos):
    file = load_doc(filename)
    descriptions = {}
    for line in file.split("\n"):
        words = line.split()
        if len(words) < 1:
            continue
        image, image_caption = words[0], words[1:]
        if image in photos:
            if image not in descriptions:
                descriptions[image] = []
            desc = "<start> " + " ".join(image_caption) + " <end>"
            descriptions[image].append(desc)
    return descriptions


def get_start_end_tokens(tokenizer):
    """Detect start/end tokens from tokenizer."""
    cands_start = ["<start>", "startseq", "start"]
    cands_end = ["<end>", "endseq", "end"]

    start_tok = next((t for t in cands_start if t in tokenizer.word_index), None)
    end_tok = next((t for t in cands_end if t in tokenizer.word_index), None)

    if start_tok is None or end_tok is None:
        raise ValueError("Cannot find start/end tokens in tokenizer")

    start_id = tokenizer.word_index[start_tok]
    end_id = tokenizer.word_index[end_tok]

    return start_tok, end_tok, start_id, end_id


def greedy_decode(model, feature, tokenizer, max_length, start_id, end_id):
    """Generate caption using greedy decoding."""
    index_word = {v: k for k, v in tokenizer.word_index.items()}

    if feature.ndim == 2:
        feature = feature[0]
    photo = feature.reshape(1, -1)

    seq = [start_id]
    for _ in range(max_length):
        padded = pad_sequences([seq], maxlen=max_length)
        prob = model.predict((photo, padded), verbose=0)[0]
        wid = int(np.argmax(prob))
        seq.append(wid)
        if wid == end_id:
            break

    words = [index_word.get(i, "<unk>") for i in seq]
    if words and words[0] == tokenizer.index_word.get(start_id, ""):
        words = words[1:]
    if words and words[-1] == tokenizer.index_word.get(end_id, ""):
        words = words[:-1]

    return words


def evaluate_model(model_path, tokenizer_path, features_path, descriptions_path,
                   dataset_text, split="dev", limit=200):
    """Evaluate model using BLEU score."""
    tokenizer = load(open(tokenizer_path, "rb"))
    features_all = load(open(features_path, "rb"))

    start_tok, end_tok, start_id, end_id = get_start_end_tokens(tokenizer)

    # Load test images
    test_list = load_photos(os.path.join(dataset_text, f"Flickr_8k.{split.capitalize()}Images.txt"))
    test_descriptions = load_clean_descriptions(descriptions_path, test_list)

    # Load model
    model = load_model(model_path, compile=False)
    max_length = model.input_shape[1][1]

    # Evaluate
    refs_all, preds_all = [], []
    used = 0

    for k, desc_list in test_descriptions.items():
        if k not in features_all:
            continue

        refs = [d.split()[1:-1] for d in desc_list]
        pred = greedy_decode(model, features_all[k], tokenizer, max_length, start_id, end_id)

        refs_all.append(refs)
        preds_all.append(pred)
        used += 1

        if used >= limit:
            break

    bleu1 = corpus_bleu(refs_all, preds_all, weights=(1, 0, 0, 0))
    bleu4 = corpus_bleu(refs_all, preds_all, weights=(0.25, 0.25, 0.25, 0.25))

    print(f"BLEU-1: {bleu1:.4f} | BLEU-4: {bleu4:.4f}")
    return bleu1, bleu4


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--tokenizer", type=str, default="models/tokenizer.p")
    parser.add_argument("--features", type=str, default="features.p")
    parser.add_argument("--descriptions", type=str, default="descriptions.txt")
    parser.add_argument("--dataset_text", type=str, default="/kaggle/input/flickr8k/Flickr8k_text")
    parser.add_argument("--split", type=str, default="dev")
    args = parser.parse_args()

    evaluate_model(args.model, args.tokenizer, args.features,
                   args.descriptions, args.dataset_text, args.split)