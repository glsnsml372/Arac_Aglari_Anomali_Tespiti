
from src.models.tabllm.tabllm_model import (
    TabularSerializer,
    TabLLMModel
)

# Örnek araç ağı verileri
rows = [
    {
        "speed": 80,
        "vehicle_type": "car",
        "position_x": 120.5
    },
    {
        "speed": 150,
        "vehicle_type": "truck",
        "position_x": 250.3
    },
    {
        "speed": 60,
        "vehicle_type": "car",
        "position_x": 90.2
    }
]

# Kullanılacak özellikler
feature_columns = [
    "speed",
    "vehicle_type",
    "position_x"
]

# 1. Tablo verilerini metne dönüştür
serializer = TabularSerializer(feature_columns)

texts = serializer.serialize_rows(rows)

print("--- TabLLM Metin Dönüştürme ---")

for i, text in enumerate(texts):
    print(f"Örnek {i + 1}: {text}")

# 2. TabLLM modelini yükle
print("\n--- TabLLM Modeli Yükleniyor ---")

tabllm = TabLLMModel()

# 3. Embedding çıkar
embeddings = tabllm.get_embeddings(
    texts,
    batch_size=2
)

# 4. Sonuçları göster
print("\n--- TabLLM Embedding Test Sonuçları ---")

print("İşlenen örnek sayısı:", len(texts))
print("Embedding boyutu:", embeddings.shape)
print("Embedding cihazı:", embeddings.device)
print("Veri tipi:", embeddings.dtype)

print("İlk örneğin ilk 10 değeri:")
print(embeddings[0, :10])
