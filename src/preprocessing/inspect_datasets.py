import os
import pandas as pd
import numpy as np

SPLIT_DIR = "data/processed_splits"


def inspect_split(name: str, train_file: str, test_file: str):
    train_path = os.path.join(SPLIT_DIR, train_file)
    test_path = os.path.join(SPLIT_DIR, test_file)

    df_train = pd.read_parquet(train_path)
    df_test = pd.read_parquet(test_path)

    print("=" * 70)
    print(f"VERİ SETİ: {name}")
    print("=" * 70)
    print(f"Train Satır Sayısı : {len(df_train):,} | Sütun Sayısı: {df_train.shape[1]}")
    print(f"Test  Satır Sayısı : {len(df_test):,} | Sütun Sayısı: {df_test.shape[1]}")

    # Sınıf dağılımları
    print("\n--- İkili Etiket Dağılımı (label: 0=Normal, 1=Saldırı) ---")
    print("Train:\n", df_train["label"].value_counts().to_dict(),
          f"(Saldırı oranı: %{df_train['label'].mean()*100:.2f})")
    print("Test :\n", df_test["label"].value_counts().to_dict(),
          f"(Saldırı oranı: %{df_test['label'].mean()*100:.2f})")

    attack_col = "attacker_type" if "attacker_type" in df_train.columns else "attack_type"
    if attack_col in df_train.columns:
        print(f"\n--- Alt Saldırı Türü Dağılımı ({attack_col}) ---")
        print("Train:", df_train[attack_col].value_counts().to_dict())
        print("Test :", df_test[attack_col].value_counts().to_dict())

    # Eksik değer kontrolü
    missing_train = df_train.isnull().sum().sum()
    missing_test = df_test.isnull().sum().sum()
    print(f"\n--- Eksik Veri (NaN) Kontrolü ---")
    print(f"Train toplam NaN: {missing_train} | Test toplam NaN: {missing_test}")

    # Sütun türleri ayrımı
    num_cols = df_train.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = [c for c in df_train.columns if c not in num_cols]

    print(f"\n--- Sütun Yapısı ({len(num_cols)} Sayısal, {len(cat_cols)} Kategorik/Metin) ---")
    print("Sayısal Sütunlar:", num_cols)
    print("Kategorik/Metin Sütunlar:", cat_cols)
    print("\nİlk 2 Örnek Satır (Transpoze):")
    print(df_train.head(2).T)
    print("\n")


if __name__ == "__main__":
    inspect_split("VeReMi_Extension (MixAll_0024)", "veremi_train_80.parquet", "veremi_test_20.parquet")
    inspect_split("ToN-IoT (Network)", "ton_iot_train_80.parquet", "ton_iot_test_20.parquet")