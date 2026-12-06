import os
import re
import json
import glob
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

RAW_DIR = "data/raw/veremi_ext"
OUT_DIR = "data/processed_splits"
os.makedirs(OUT_DIR, exist_ok=True)

# Dosya adı: traceJSON-<sender>-<receiver>-A<attackerType>-<time>-<id>.json
TRACE_PATTERN = re.compile(r"traceJSON-(\d+)-(\d+)-A(\d+)-")


def parse_veremi_mixall(raw_dir: str, max_scenarios: int = None) -> pd.DataFrame:
    trace_files = sorted(glob.glob(os.path.join(raw_dir, "**/traceJSON-*.json"), recursive=True))
    if not trace_files:
        raise FileNotFoundError(f"'{raw_dir}' altında traceJSON-*.json bulunamadı.")

    # Senaryo klasörlerine göre grupla
    scenario_dirs = sorted(list({os.path.dirname(f) for f in trace_files}))
    if max_scenarios is not None:
        scenario_dirs = scenario_dirs[:max_scenarios]

    print(f"Toplam {len(scenario_dirs)} senaryo klasörü işlenecek...")
    records = []

    for idx, s_dir in enumerate(scenario_dirs, 1):
        scenario_id = os.path.basename(s_dir)
        s_traces = glob.glob(os.path.join(s_dir, "traceJSON-*.json"))

        # 1. Önce bu senaryodaki her sender_id'nin gerçek attackerType değerini dosya adlarından haritala
        sender_attack_map = {}
        for tf in s_traces:
            m = TRACE_PATTERN.search(os.path.basename(tf))
            if m:
                s_id, _, atk_type = m.group(1), m.group(2), int(m.group(3))
                sender_attack_map[s_id] = atk_type

        # 2. Alıcı günlüklerindeki BSM (type == 3) mesajlarını oku
        for tf in s_traces:
            fname = os.path.basename(tf)
            m = TRACE_PATTERN.search(fname)
            receiver_id = m.group(1) if m else "unknown"

            with open(tf, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    rec = json.loads(line)
                    if rec.get("type") != 3:
                        continue

                    sender_id = str(rec.get("sender"))
                    attacker_type = sender_attack_map.get(sender_id, 0)

                    pos = rec.get("pos", [0.0, 0.0, 0.0])
                    pos_noise = rec.get("pos_noise", [0.0, 0.0, 0.0])
                    spd = rec.get("spd", [0.0, 0.0, 0.0])
                    spd_noise = rec.get("spd_noise", [0.0, 0.0, 0.0])
                    acl = rec.get("acl", [0.0, 0.0, 0.0])
                    acl_noise = rec.get("acl_noise", [0.0, 0.0, 0.0])
                    hed = rec.get("hed", [0.0, 0.0, 0.0])
                    hed_noise = rec.get("hed_noise", [0.0, 0.0, 0.0])

                    records.append({
                        "scenario_id": scenario_id,
                        "sender_id": sender_id,
                        "receiver_id": str(receiver_id),
                        "message_id": rec.get("messageID"),
                        "send_time": float(rec.get("sendTime", 0.0)),
                        "rcv_time": float(rec.get("rcvTime", 0.0)),
                        "pos_x": float(pos[0]), "pos_y": float(pos[1]), "pos_z": float(pos[2]),
                        "pos_noise_x": float(pos_noise[0]), "pos_noise_y": float(pos_noise[1]),
                        "spd_x": float(spd[0]), "spd_y": float(spd[1]), "spd_z": float(spd[2]),
                        "spd_noise_x": float(spd_noise[0]), "spd_noise_y": float(spd_noise[1]),
                        "acl_x": float(acl[0]), "acl_y": float(acl[1]), "acl_z": float(acl[2]),
                        "acl_noise_x": float(acl_noise[0]), "acl_noise_y": float(acl_noise[1]),
                        "hed_x": float(hed[0]), "hed_y": float(hed[1]), "hed_z": float(hed[2]),
                        "hed_noise_x": float(hed_noise[0]), "hed_noise_y": float(hed_noise[1]),
                        "rssi": float(rec.get("RSSI", 0.0)),
                        "attacker_type": attacker_type,
                        "label": int(attacker_type > 0)
                    })

        if idx % 5 == 0 or idx == len(scenario_dirs):
            print(f"  [{idx}/{len(scenario_dirs)}] senaryo okundu. Güncel satır: {len(records)}")

    df = pd.DataFrame(records)
    num_cols = [c for c in df.select_dtypes(include=[np.number]).columns
                if c not in ["attacker_type", "label", "message_id"]]
    df[num_cols] = df[num_cols].ffill().fillna(df[num_cols].mean())
    df = df.sort_values(by=["scenario_id", "sender_id", "send_time"]).reset_index(drop=True)
    return df


def split_vehicle_aware_80_20(df: pd.DataFrame, seed: int = RANDOM_SEED):
    groups = df["scenario_id"].astype(str) + "_" + df["sender_id"].astype(str)
    gss = GroupShuffleSplit(n_splits=1, train_size=0.80, test_size=0.20, random_state=seed)
    train_idx, test_idx = next(gss.split(df, df["label"], groups=groups))

    df_train = df.iloc[train_idx].sort_values(["scenario_id", "sender_id", "send_time"]).reset_index(drop=True)
    df_test = df.iloc[test_idx].sort_values(["scenario_id", "sender_id", "send_time"]).reset_index(drop=True)

    train_vehicles = set(df_train["scenario_id"] + "_" + df_train["sender_id"])
    test_vehicles = set(df_test["scenario_id"] + "_" + df_test["sender_id"])
    assert len(train_vehicles & test_vehicles) == 0, "Araç sızıntısı tespit edildi!"
    return df_train, df_test


def main():
    df = parse_veremi_mixall(RAW_DIR, max_scenarios=None)
    print(f"Toplam kayıt: {len(df):,} | Normal (0): {(df['label']==0).sum():,} | Saldırı (1): {(df['label']==1).sum():,}")

    df_train, df_test = split_vehicle_aware_80_20(df, seed=RANDOM_SEED)

    feature_num_cols = [
        "pos_x", "pos_y", "pos_z", "pos_noise_x", "pos_noise_y",
        "spd_x", "spd_y", "spd_z", "spd_noise_x", "spd_noise_y",
        "acl_x", "acl_y", "acl_z", "acl_noise_x", "acl_noise_y",
        "hed_x", "hed_y", "hed_z", "hed_noise_x", "hed_noise_y", "rssi"
    ]

    scaler = StandardScaler()
    df_train[feature_num_cols] = scaler.fit_transform(df_train[feature_num_cols])
    df_test[feature_num_cols] = scaler.transform(df_test[feature_num_cols])

    df_train.to_parquet(os.path.join(OUT_DIR, "veremi_train_80.parquet"), index=False)
    df_test.to_parquet(os.path.join(OUT_DIR, "veremi_test_20.parquet"), index=False)
    print("VeReMi split dosyaları güncellendi.")


if __name__ == "__main__":
    main()