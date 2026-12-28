# ==========================================
# IMPORT LIBRARIES
# ==========================================

import pandas as pd
from sklearn.model_selection import train_test_split
import joblib

# ==========================================
# 1. LOAD DATA
# ==========================================

def load_data(fname: str):
    """
    Memuat dataset dari file CSV dan menampilkan ukuran dataset.

    Parameters:
        fname (str): Lokasi atau path file CSV yang akan dimuat.

    Returns:
        data (pd.DataFrame): Dataset yang telah dimuat dalam
                             bentuk DataFrame.
    """

    data = pd.read_csv(fname)

    print(f"Data Shape: {data.shape}")

    return data

# ==========================================
# 2. SPLIT INPUT AND OUTPUT
# ==========================================

def split_input_output(data: pd.DataFrame, target_col: str):
    """
    Memisahkan dataset menjadi input (X) dan output/target (y).

    Parameters:
        data (pd.DataFrame): Dataset utuh yang akan dipisahkan.
        target_col (str): Nama kolom yang berisi variabel target.

    Returns:
        X (pd.DataFrame): Dataset input tanpa kolom target.
        y (pd.Series): Kolom target yang akan diprediksi.
    """

    X = data.drop(columns=[target_col])
    y = data[target_col]

    print(f"Original data shape: {data.shape}")
    print(f"X data shape: {X.shape}")
    print(f"y data shape: {y.shape}")

    return X, y

# ==========================================
# 3. SPLIT TRAIN AND TEST
# ==========================================

def split_train_test(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float,
    random_state: int = None
):
    """
    Membagi dataset input dan target menjadi training set
    dan test set.

    Parameters:
        X (pd.DataFrame): Dataset input yang berisi fitur.
        y (pd.Series): Dataset target yang akan diprediksi.
        test_size (float): Proporsi dataset untuk test set.
        random_state (int): Seed untuk mengontrol pengacakan data.
                            Default value adalah None.

    Returns:
        X_train (pd.DataFrame): Data input untuk training.
        X_test (pd.DataFrame): Data input untuk testing.
        y_train (pd.Series): Data target untuk training.
        y_test (pd.Series): Data target untuk testing.
    """

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y
    )

    print(f"X train shape: {X_train.shape}")
    print(f"X test shape: {X_test.shape}")
    print(f"y train shape: {y_train.shape}")
    print(f"y test shape: {y_test.shape}")

    return X_train, X_test, y_train, y_test

# ==========================================
# 4. SERIALIZE DATA
# ==========================================

def serialize_data(data: object, path: str):
    """
    Melakukan serialization terhadap objek Python dan
    menyimpannya ke dalam file menggunakan Joblib.

    Parameters:
        data (object): Objek Python yang ingin diserialisasi.
        path (str): Lokasi dan nama file penyimpanan.

    Returns:
        filenames (list): Daftar nama file yang ditulis Joblib.
    """

    filenames = joblib.dump(data, path)

    return filenames

# ==========================================
# 5. DESERIALIZE DATA
# ==========================================

def deserialize_data(path: str):
    """
    Memuat kembali objek Python dari file hasil serialization
    menggunakan library Joblib.

    Parameters:
        path (str): Lokasi file hasil serialization.

    Returns:
        data (object): Objek Python yang berhasil dimuat.
    """

    data = joblib.load(path)

    return data
