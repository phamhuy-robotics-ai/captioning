"""Data Preprocessing Module for Image Captioning"""

import string
import os
from pickle import dump, load


def load_doc(filename):
    """Load document from file."""
    with open(filename, 'r', encoding='utf-8') as file:
        return file.read()


def all_img_captions(filename):
    """Parse captions file and return dictionary {image_id: [captions]}."""
    file = load_doc(filename)
    captions = file.strip().split('\n')
    descriptions = {}

    for line in captions:
        if not line.strip():
            continue
        img, caption = line.split('\t', 1)
        img_id = img[:-2]  # Remove suffix #0, #1, etc.

        if img_id not in descriptions:
            descriptions[img_id] = [caption]
        else:
            descriptions[img_id].append(caption)

    return descriptions


def cleaning_text(captions):
    """Clean captions: lowercase, remove punctuation, keep only alpha tokens."""
    table = str.maketrans('', '', string.punctuation)

    for img, caps in captions.items():
        for i, img_caption in enumerate(caps):
            img_caption = img_caption.replace("-", " ")
            desc = img_caption.split()
            desc = [word.lower() for word in desc]
            desc = [word.translate(table) for word in desc]
            desc = [word for word in desc if len(word) > 1]
            desc = [word for word in desc if word.isalpha()]
            captions[img][i] = ' '.join(desc)

    return captions


def text_vocabulary(descriptions):
    """Build vocabulary from all captions."""
    vocab = set()
    for key in descriptions.keys():
        for d in descriptions[key]:
            vocab.update(d.split())
    return vocab


def save_descriptions(descriptions, filename):
    """Save cleaned descriptions to file."""
    lines = []
    for key, desc_list in descriptions.items():
        for desc in desc_list:
            lines.append(key + '\t' + desc)
    data = "\n".join(lines)
    with open(filename, "w", encoding="utf-8") as file:
        file.write(data)


def load_photos(filename):
    """Load list of image filenames from split file."""
    file = load_doc(filename)
    photos = file.split("\n")[:-1]
    return photos


def load_clean_descriptions(filename, photos):
    """Load clean descriptions for specific image list."""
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
            desc = '<start> ' + " ".join(image_caption) + ' <end>'
            descriptions[image].append(desc)

    return descriptions


def load_features(photos, features_path="features.p"):
    """Load features for specific image list."""
    all_features = load(open(features_path, "rb"))
    features = {k: all_features[k] for k in photos}
    return features


def dict_to_list(descriptions):
    """Convert descriptions dictionary to list."""
    all_desc = []
    for key in descriptions.keys():
        all_desc.extend(descriptions[key])
    return all_desc


def create_tokenizer(descriptions):
    """Create and fit tokenizer on descriptions."""
    from tensorflow.keras.preprocessing.text import Tokenizer
    desc_list = dict_to_list(descriptions)
    tokenizer = Tokenizer(oov_token="<unk>")
    tokenizer.fit_on_texts(desc_list)
    return tokenizer


def get_max_length(descriptions):
    """Get maximum caption length."""
    desc_list = dict_to_list(descriptions)
    return max(len(d.split()) for d in desc_list)