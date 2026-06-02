from pathlib import Path

import pandas as pd
from keras import regularizers
from keras.layers import Dense, Input
from keras.models import Sequential
from numpy.random import seed
from sklearn import preprocessing


seed(1)


def main() -> None:
    base = Path(__file__).resolve().parent
    data_path = base / 'copy of dataset12.csv'
    test_path = base / 'testdata12.csv'

    if not data_path.exists():
        alt = Path(__file__).resolve().parents[1] / 'support_vector_classification' / 'dataset12.csv'
        data_path = alt
    if not test_path.exists():
        alt_test = Path(__file__).resolve().parents[1] / 'support_vector_classification' / 'testdata12.csv'
        test_path = alt_test

    df = pd.read_csv(data_path)
    class_col = 'class' if 'class' in df.columns else 'Class'

    df_notask = df[df[class_col] == 0]
    df_task = df[df[class_col] == 1]

    print('Task matrix dimension', df_notask.shape)
    print('Task matrix dimension', df_task.shape)

    random_notask = df_notask.sample(n=min(10, len(df_notask)), random_state=1)
    random_task = df_task.sample(n=min(13, len(df_task)), random_state=1)

    frames = [random_notask, random_task]
    df_keys = pd.concat(frames, keys=['Notask', 'Task'])
    dataset = df_keys.values

    X = dataset[:, 0:8]
    Y = dataset[:, 8].astype(int)

    min_max_scaler = preprocessing.MinMaxScaler()
    X_scale = min_max_scaler.fit_transform(X)

    model = Sequential()
    model.add(Input(shape=(8,)))
    model.add(Dense(160, kernel_regularizer=regularizers.l2(0.001), activation='relu'))
    model.add(Dense(80, kernel_regularizer=regularizers.l2(0.001), activation='relu'))
    model.add(Dense(1, activation='sigmoid'))

    model.summary()
    model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])
    model.fit(X_scale, Y, epochs=100, batch_size=1, verbose=0)
    model.save(base / 'binary_classification_model.h5')

    df1 = pd.read_csv(test_path)
    test_class_col = 'class' if 'class' in df1.columns else 'Class'

    df_task1 = df1[df1[test_class_col] == 1]
    df_notask1 = df1[df1[test_class_col] == 0]

    random_task1 = df_task1.sample(n=min(86, len(df_task1)), random_state=1)
    random_notask1 = df_notask1.sample(n=min(42, len(df_notask1)), random_state=1)

    frames1 = [random_task1, random_notask1]
    df_keys1 = pd.concat(frames1, keys=['Task', 'No Task'])
    dataset1 = df_keys1.values

    X_test = dataset1[:, 0:8]
    Y_test = dataset1[:, 8].astype(int)

    X_scale1 = min_max_scaler.fit_transform(X_test)
    predictions = (model.predict(X_scale1, verbose=0) > 0.5).astype(int).ravel()

    tp = tn = fp = fn = 0
    for prediction, target in zip(predictions, Y_test):
        if prediction == 1 and target == 1:
            tp += 1
        elif prediction == 1 and target == 0:
            fp += 1
        elif prediction == 0 and target == 0:
            tn += 1
        else:
            fn += 1

    num = tp + tn
    dem = tp + tn + fp + fn
    print()
    accuracy = num / float(dem)
    print('Accuracy of the model: %.f' % (accuracy * 100))


if __name__ == '__main__':
    main()
