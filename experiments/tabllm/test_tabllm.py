from pathlib import Path

import torch

from src.models.tabllm.tabllm_model import (
    TabularSerializer,
    TabLLMModel
)


def main():

    # Örnek tablo verileri
    rows = [
        {
            "sample_id": 1001,
            "speed": 80,
            "vehicle_type": "car",
            "position_x": 120.5,
            "label": "normal"
        },
        {
            "sample_id": 1002,
            "speed": 150,
            "vehicle_type": "truck",
            "position_x": None,
            "label": "attack"
        },
        {
            "sample_id": 1003,
            "speed": 60,
            "vehicle_type": "",
            "position_x": 90.2,
            "label": "normal"
        }
    ]

    feature_columns = [
        "speed",
        "vehicle_type",
        "position_x"
    ]

    target_column = "label"

    # Serializer oluştur
    serializer = TabularSerializer(
        feature_columns=feature_columns,
        target_column=target_column,
        sample_id_column="sample_id"
    )

    sample_ids, serialized_texts = serializer.serialize_rows(rows)

    labels = [
        row[target_column]
        for row in rows
    ]

    print("\n--- Dönüştürülen Veriler ---")

    for sample_id, text in zip(sample_ids, serialized_texts):
        print(f"Sample ID: {sample_id}")
        print(text)

    # Label leakage kontrolü
    print("\n--- Label Leakage Testi ---")

    try:
        TabularSerializer(
            feature_columns=[
                "speed",
                "vehicle_type",
                "label"
            ],
            target_column="label"
        )

    except ValueError as error:
        print("Beklenen hata yakalandı:")
        print(error)

    # TabLLM embedding üretimi
    model = TabLLMModel()

    embeddings = model.get_embeddings(
        serialized_texts,
        batch_size=2
    )

    print("\n--- Embedding Sonuçları ---")

    print(f"Örnek sayısı: {len(sample_ids)}")
    print(f"Embedding boyutu: {embeddings.shape}")
    print(f"Embedding cihazı: {embeddings.device}")
    print(f"Veri tipi: {embeddings.dtype}")

    # ID ve embedding eşleştirmesi
    print("\n--- Sample ID / Embedding Eşleştirmesi ---")

    for sample_id, embedding in zip(sample_ids, embeddings):
        print(
            f"Sample ID: {sample_id} | "
            f"Embedding boyutu: {embedding.shape}"
        )

    # Boyut ve ID kontrolleri
    assert len(sample_ids) == len(embeddings)
    assert len(sample_ids) == len(set(sample_ids))
    assert embeddings.shape == (len(rows), 512)

    # Kaydetme klasörünü oluştur
    output_dir = Path("results/tabllm")
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "tabllm_embeddings.pt"

    # Embedding ve ilgili bilgileri kaydet
    save_data = {
        "sample_ids": sample_ids,
        "embeddings": embeddings,
        "labels": labels
    }

    torch.save(save_data, output_path)

    print("\n--- Kaydetme Sonucu ---")
    print(f"Dosya kaydedildi: {output_path}")

    # Kaydedilen dosyayı tekrar yükleyerek kontrol et
    loaded_data = torch.load(
        output_path,
        map_location="cpu",
        weights_only=True
    )

    loaded_embeddings = loaded_data["embeddings"]

    assert loaded_data["sample_ids"] == sample_ids
    assert loaded_data["labels"] == labels
    assert torch.equal(loaded_embeddings, embeddings)

    print("\n--- Dosya Kontrolü ---")
    print(f"Yüklenen embedding boyutu: {loaded_embeddings.shape}")
    print("Sample ID kontrolü başarılı.")
    print("Label kontrolü başarılı.")
    print("Embedding kontrolü başarılı.")

    print("\nTüm işlemler başarıyla tamamlandı!")


if __name__ == "__main__":
    main()
