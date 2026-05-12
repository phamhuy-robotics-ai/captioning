"""Inference Module - Generate Captions for Images"""

import os
import numpy as np
from pickle import load
from PIL import Image
from tensorflow.keras.models import load_model
from tensorflow.keras.applications import Xception
from tensorflow.keras.preprocessing.sequence import pad_sequences


def load_components(model_path, tokenizer_path):
    """Load model and tokenizer."""
    model = load_model(model_path, compile=False)
    tokenizer = load(open(tokenizer_path, "rb"))
    return model, tokenizer


def get_start_end_tokens(tokenizer):
    """Detect start/end tokens."""
    cands_start = ["<start>", "startseq", "start"]
    cands_end = ["<end>", "endseq", "end"]

    start_tok = next((t for t in cands_start if t in tokenizer.word_index), None)
    end_tok = next((t for t in cands_end if t in tokenizer.word_index), None)

    start_id = tokenizer.word_index[start_tok]
    end_id = tokenizer.word_index[end_tok]

    return start_tok, end_tok, start_id, end_id


def extract_single_feature(image_path, model=None):
    """Extract feature from single image using Xception."""
    if model is None:
        model = Xception(include_top=False, pooling='avg')

    image = Image.open(image_path)
    image = image.resize((299, 299))
    image = np.expand_dims(image, axis=0)
    image = image / 127.5
    image = image - 1.0

    feature = model.predict(image, verbose=0)
    return feature


def generate_caption_greedy(model, photo, tokenizer, max_length, start_id, end_id):
    """Generate caption using greedy decoding."""
    index_word = {v: k for k, v in tokenizer.word_index.items()}

    if photo.ndim == 2:
        photo = photo[0]
    photo = photo.reshape(1, -1)

    in_text = [start_id]
    for _ in range(max_length):
        padded = pad_sequences([in_text], maxlen=max_length)
        yhat = model.predict((photo, padded), verbose=0)[0]
        wid = int(np.argmax(yhat))
        in_text.append(wid)
        if wid == end_id:
            break

    words = [index_word.get(i, "<unk>") for i in in_text]
    if words and words[0] == tokenizer.index_word.get(start_id, ""):
        words = words[1:]
    if words and words[-1] == tokenizer.index_word.get(end_id, ""):
        words = words[:-1]

    return " ".join(words)


def generate_caption_beam(model, photo, tokenizer, max_length, start_id, end_id, beam_size=3):
    """Generate caption using beam search."""
    index_word = {v: k for k, v in tokenizer.word_index.items()}

    if photo.ndim == 2:
        photo = photo[0]
    photo = photo.reshape(1, -1)

    sequences = [([start_id], 0.0)]
    eps = 1e-9

    for _ in range(max_length):
        all_candidates = []
        for seq, score in sequences:
            if seq[-1] == end_id:
                all_candidates.append((seq, score))
                continue

            padded = pad_sequences([seq], maxlen=max_length)
            yhat = model.predict((photo, padded), verbose=0)[0]

            top_ids = np.argsort(yhat)[-beam_size:]
            for wid in top_ids:
                cand = seq + [int(wid)]
                cand_score = score + float(np.log(yhat[wid] + eps))
                all_candidates.append((cand, cand_score))

        sequences = sorted(all_candidates, key=lambda x: x[1], reverse=True)[:beam_size]

        if all(seq[-1] == end_id for seq, _ in sequences):
            break

    best_seq = sequences[0][0]
    words = [index_word.get(i, "<unk>") for i in best_seq]
    words = [w for w in words if w != tokenizer.index_word.get(start_id, "")
             and w != tokenizer.index_word.get(end_id, "")]

    return " ".join(words)


def predict(image_path, model_path, tokenizer_path, use_beam=False, beam_size=3):
    """Main inference function."""
    # Load components
    model, tokenizer = load_components(model_path, tokenizer_path)
    max_length = model.input_shape[1][1]
    start_tok, end_tok, start_id, end_id = get_start_end_tokens(tokenizer)

    # Extract features
    photo = extract_single_feature(image_path)

    # Generate caption
    if use_beam:
        caption = generate_caption_beam(model, photo, tokenizer, max_length, start_id, end_id, beam_size)
    else:
        caption = generate_caption_greedy(model, photo, tokenizer, max_length, start_id, end_id)

    return caption


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Generate caption for image")
    parser.add_argument("--image", type=str, required=True)
    parser.add_argument("--model", type=str, default="models/model_49.keras")
    parser.add_argument("--tokenizer", type=str, default="models/tokenizer.p")
    parser.add_argument("--beam", action="store_true")
    parser.add_argument("--beam_size", type=int, default=3)
    args = parser.parse_args()

    caption = predict(args.image, args.model, args.tokenizer, args.beam, args.beam_size)
    print(f"Caption: {caption}")