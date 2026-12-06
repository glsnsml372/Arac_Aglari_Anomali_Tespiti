import os
import glob
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, OrdinalEncoder

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

RAW_DIR = "data/raw/ton_iot"
OUT_DIR = "data/processed_splits"
os.makedirs(OUT_DIR, exist_ok=True)


def load_ton_iot_files(raw_dir: str) -> pd.DataFrame:
    csv_files = sorted(glob.glob(os.path.join(raw_dir, "**/*.csv"), recursive=True))
    if not csv_files:
        raise FileNotFoundError(f"'{raw_dir}' içinde CSV dosyası bulunamadı.")

    print(f"Toplam {len(csv_files)} ToN-IoT CSV dosyası okunuyor...")
    dfs = [pd.read_csv(f, low_memory=False) for f in csv_files]
    df = pd.concat(dfs, ignore_index=True)

    df["label"] = pd.to_numeric(df["label"], errors="coerce").fillna(0).astype(int)
    df["attack_type"] = df["type"].astype(str) if "type" in df.columns else np.where(df["label"] == 1, "attack", "normal")

    # Sayısal olması gerekirken '-' yüzünden string okunan sütunları düzelt
    for col in ["src_bytes", "dst_bytes", "duration", "missed_bytes", "src_pkts", "src_ip_bytes", "dst_pkts", "dst_ip_bytes"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    if {"src_ip", "dst_ip"}.issubset(df.columns):
        df["session_id"] = df["src_ip"].astype(str) + "->" + df["dst_ip"].astype(str)
    else:
        df["session_id"] = "default_session"

    if "ts" in df.columns:
        df["ts"] = pd.to_numeric(df["ts"], errors="coerce")
        df = df.dropna(subset=["ts"]).sort_values(by=["ts", "session_id"]).reset_index(drop=True)

    return df


def split_temporal_80_20(df: pd.DataFrame):
    split_idx = int(len(df) * 0.80)
    df_train = df.iloc[:split_idx].copy().reset_index(drop=True)
    df_test = df.iloc[split_idx:].copy().reset_index(drop=True)
    if "ts" in df.columns:
        assert df_train["ts"].max() <= df_test["ts"].min(), "Train ve Test zaman damgaları örtüşüyor!"
    return df_train, df_test


def main():
    df = load_ton_iot_files(RAW_DIR)
    print(f"Toplam ToN-IoT kaydı: {len(df):,} | Normal: {(df['label']==0).sum():,} | Saldırı: {(df['label']==1).sum():,}")

    df_train, df_test = split_temporal_80_20(df)

    # uid, IP adresleri, ts ve hedefleri özellik dışına çıkar
    exclude_cols = {"label", "type", "attack_type", "session_id", "ts", "src_ip", "dst_ip", "uid"}
    feature_cols = [c for c in df_train.columns if c not in exclude_cols]

    num_cols = df_train[feature_cols].select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = [c for c in feature_cols if c not in num_cols]

    train_means = df_train[num_cols].mean()
    df_train[num_cols] = df_train[num_cols].ffill().fillna(train_means)
    df_test[num_cols] = df_test[num_cols].ffill().fillna(train_means)

    df_train[cat_cols] = df_train[cat_cols].fillna("missing").astype(str)
    df_test[cat_cols] = df_test[cat_cols].fillna("missing").astype(str)

    scaler = StandardScaler()
    df_train[num_cols] = scaler.fit_transform(df_train[num_cols])
    df_test[num_cols] = scaler.transform(df_test[num_cols])

    encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    encoded_cat_cols = [f"{c}_enc" for c in cat_cols]
    df_train[encoded_cat_cols] = encoder.fit_transform(df_train[cat_cols])
    df_test[encoded_cat_cols] = encoder.transform(df_test[cat_cols])

    df_train.to_parquet(os.path.join(OUT_DIR, "ton_iot_train_80.parquet"), index=False)
    df_test.to_parquet(os.path.join(OUT_DIR, "ton_iot_test_20.parquet"), index=False)
    print(f"ToN-IoT split dosyaları güncellendi: Train={len(df_train):,}, Test={len(df_test):,}")


if __name__ == "__main__":
    main()