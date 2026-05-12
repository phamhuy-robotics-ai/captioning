"""CNN-LSTM Model Definition for Image Captioning"""

from tensorflow.keras.layers import Input, Dense, Dropout, Embedding, LSTM, Add
from tensorflow.keras.models import Model


def define_model(vocab_size, max_length):
    """
    Define CNN-LSTM captioning model.

    Args:
        vocab_size: Size of vocabulary
        max_length: Maximum caption length

    Returns:
        Compiled Keras model
    """
    # Image feature input (2048-dim from Xception)
    inputs1 = Input(shape=(2048,))
    fe1 = Dropout(0.5)(inputs1)
    fe2 = Dense(256, activation='relu')(fe1)

    # Caption sequence input
    inputs2 = Input(shape=(max_length,))
    se1 = Embedding(vocab_size, 256, mask_zero=True)(inputs2)
    se2 = Dropout(0.5)(se1)
    se3 = LSTM(256)(se2)

    # Combine image and text features
    decoder1 = Add()([fe2, se3])
    decoder2 = Dense(256, activation='relu')(decoder1)
    outputs = Dense(vocab_size, activation='softmax')(decoder2)

    model = Model([inputs1, inputs2], outputs)
    model.compile(loss='categorical_crossentropy', optimizer='adam')

    return model


def print_model_summary(model):
    """Print model architecture summary."""
    print("\n" + "="*60)
    print("MODEL ARCHITECTURE")
    print("="*60)
    model.summary()
    print("="*60 + "\n")