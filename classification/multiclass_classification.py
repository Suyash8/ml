from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from keras import regularizers
from keras.callbacks import EarlyStopping
from keras.layers import Dense, Dropout
from keras.models import Sequential
from keras.utils import to_categorical
from sklearn import preprocessing
from sklearn.model_selection import train_test_split


def load_balanced_frame(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)

    df_notask = df[df['Class'] == 0]
    df_task = df[df['Class'] == 1]
    df_hazard = df[df['Class'] == 2]

    random_notask = df_notask.sample(n=80, random_state=1)
    random_task = df_task.sample(n=80, random_state=1)
    random_hazard = df_hazard.sample(n=80, random_state=1)

    return pd.concat([random_notask, random_task, random_hazard], keys=['NoTask', 'Task', 'Hazard'])


def build_model() -> Sequential:
    model = Sequential()
    model.add(Dense(128, kernel_regularizer=regularizers.l2(0.001), input_dim=8, activation='relu'))
    model.add(Dropout(0.3))
    model.add(Dense(64, kernel_regularizer=regularizers.l2(0.001), activation='relu'))
    model.add(Dropout(0.3))
    model.add(Dense(3, kernel_regularizer=regularizers.l2(0.001), activation='softmax'))
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    return model


def main() -> None:
    base = Path(__file__).resolve().parent

    # Load training data
    df = load_balanced_frame(base / 'traindata_2sec.csv')
    dataset = df.values
    X = dataset[:, 0:8]
    Y = dataset[:, 8]

    # Preprocess
    scaler = preprocessing.MinMaxScaler()
    X_scaled = scaler.fit_transform(X)
    Y = to_categorical(Y, num_classes=3)

    X_train, X_val, Y_train, Y_val = train_test_split(
        X_scaled,
        Y,
        test_size=0.4,
        random_state=1,
    )

    # Train model
    model = build_model()
    early_stopping = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
    history = model.fit(
        X_train,
        Y_train,
        batch_size=32,
        epochs=300,
        validation_data=(X_val, Y_val),
        callbacks=[early_stopping],
        verbose=0,
    )

    # Load test data
    df1 = pd.read_csv(base / 'testdata_2sec.csv')
    df_task1 = df1[df1['Class'] == 1]
    df_notask1 = df1[df1['Class'] == 0]
    df_hazard1 = df1[df1['Class'] == 2]
    df_keys1 = pd.concat([df_task1, df_notask1, df_hazard1], keys=['Task', 'NoTask', 'Hazard'])

    dataset1 = df_keys1.values
    X_test = dataset1[:, 0:8]
    Y_test = dataset1[:, 8]

    X_test_scaled = scaler.transform(X_test)
    Y_test = to_categorical(Y_test, num_classes=3)

    # Evaluation
    score, acc = model.evaluate(X_test_scaled, Y_test, verbose=0)
    print('Test Accuracy:', acc)
    print('Score:', score)

    # Plot loss
    plt.plot(history.history['loss'])
    plt.plot(history.history['val_loss'])
    plt.title('Model Loss')
    plt.ylabel('Loss')
    plt.xlabel('Epoch')
    plt.legend(['Train', 'Validation'], loc='upper right')
    plt.tight_layout()
    plt.savefig(base / 'multiclass_loss.png', dpi=150)
    plt.close()

    # Plot accuracy
    plt.plot(history.history['accuracy'])
    plt.plot(history.history['val_accuracy'])
    plt.title('Model Accuracy')
    plt.ylabel('Accuracy')
    plt.xlabel('Epoch')
    plt.legend(['Train', 'Validation'], loc='lower right')
    plt.tight_layout()
    plt.savefig(base / 'multiclass_accuracy.png', dpi=150)
    plt.close()


if __name__ == '__main__':
    main()
