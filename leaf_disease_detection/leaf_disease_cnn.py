from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf
from PIL import Image
from keras.layers import Conv2D, Dense, Flatten, MaxPooling2D
from keras.models import Sequential
from sklearn.metrics import confusion_matrix
from tensorflow.keras.preprocessing.image import img_to_array, load_img


BASE_PATH = Path(__file__).resolve().parent / 'dataset'
TRAIN_PATH = BASE_PATH / 'Train'
TEST_PATH = BASE_PATH / 'Test'
VALID_PATH = BASE_PATH / 'Validation'


def total_files(folder_path: Path) -> int:
    return sum(1 for item in folder_path.iterdir() if item.is_file())


def preprocess_image(image_path: Path, target_size=(225, 225)):
    image = load_img(image_path, target_size=target_size)
    array = img_to_array(image) / 255.0
    return np.expand_dims(array, axis=0)


def main() -> None:
    print('\n=== DATASET STATS ===')
    for split, path in [('Train', TRAIN_PATH), ('Test', TEST_PATH), ('Validation', VALID_PATH)]:
        print(f'\n{split} Data:')
        for cls in ['Healthy', 'Powdery', 'Rust']:
            print(f'{cls}: {total_files(path / cls)}')

    powdery_img = Image.open(next((TRAIN_PATH / 'Powdery').iterdir()))
    rust_img = Image.open(next((TRAIN_PATH / 'Rust').iterdir()))

    plt.figure(figsize=(8, 4))
    plt.subplot(1, 2, 1)
    plt.imshow(powdery_img)
    plt.title('Powdery')
    plt.axis('off')

    plt.subplot(1, 2, 2)
    plt.imshow(rust_img)
    plt.title('Rust')
    plt.axis('off')
    plt.tight_layout()
    plt.savefig(Path(__file__).resolve().parent / 'sample_images.png', dpi=150)
    plt.close()

    train_datagen = tf.keras.preprocessing.image.ImageDataGenerator(
        rescale=1.0 / 255,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
    )
    test_datagen = tf.keras.preprocessing.image.ImageDataGenerator(rescale=1.0 / 255)

    train_generator = train_datagen.flow_from_directory(
        TRAIN_PATH,
        target_size=(225, 225),
        batch_size=32,
        class_mode='categorical',
    )
    validation_generator = test_datagen.flow_from_directory(
        VALID_PATH,
        target_size=(225, 225),
        batch_size=32,
        class_mode='categorical',
    )

    model = Sequential([
        Conv2D(32, (3, 3), activation='relu', input_shape=(225, 225, 3)),
        MaxPooling2D(2, 2),
        Conv2D(64, (3, 3), activation='relu'),
        MaxPooling2D(2, 2),
        Flatten(),
        Dense(64, activation='relu'),
        Dense(3, activation='softmax'),
    ])
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

    history = model.fit(train_generator, epochs=5, validation_data=validation_generator, verbose=0)

    sns.set_theme()
    plt.figure(figsize=(8, 6))
    plt.plot(history.history['accuracy'])
    plt.plot(history.history['val_accuracy'])
    plt.title('Model Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend(['Train', 'Validation'])
    plt.tight_layout()
    plt.savefig(Path(__file__).resolve().parent / 'accuracy_plot.png', dpi=150)
    plt.close()

    sample_image = next((TEST_PATH / 'Rust').iterdir())
    x = preprocess_image(sample_image)
    predictions = model.predict(x, verbose=0)

    labels = {v: k for k, v in train_generator.class_indices.items()}
    predicted_label = labels[np.argmax(predictions)]
    print('\nSample Prediction:', predicted_label)

    test_generator = test_datagen.flow_from_directory(
        TEST_PATH,
        target_size=(225, 225),
        batch_size=32,
        class_mode='categorical',
        shuffle=False,
    )

    y_pred = np.argmax(model.predict(test_generator, verbose=0), axis=1)
    y_true = test_generator.classes
    cm = confusion_matrix(y_true, y_pred)
    class_labels = list(test_generator.class_indices.keys())

    df_cm = pd.DataFrame(
        cm,
        index=[f'Actual_{label}' for label in class_labels],
        columns=[f'Pred_{label}' for label in class_labels],
    )
    print('\n=== CONFUSION MATRIX TABLE ===\n')
    print(df_cm)

    plt.figure(figsize=(8, 6))
    sns.heatmap(df_cm, annot=True, fmt='d', cmap='Blues')
    plt.title('Confusion Matrix')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.tight_layout()
    plt.savefig(Path(__file__).resolve().parent / 'confusion_matrix.png', dpi=150)
    plt.close()

    print('\n=== DETAILED MAPPING ===\n')
    for i, actual in enumerate(class_labels):
        for j, pred in enumerate(class_labels):
            value = cm[i][j]
            tag = 'Correct (TP)' if i == j else 'Misclassified'
            print(f'Actual: {actual} -> Predicted: {pred} = {value} [{tag}]')
        print()


if __name__ == '__main__':
    main()
