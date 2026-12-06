
from src.models.tabllm.tabllm_model import TabularSerializer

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

# Serializer oluştur
serializer = TabularSerializer(feature_columns)

# Verileri metne dönüştür
texts = serializer.serialize_rows(rows)

# Sonuçları göster
print("--- TabLLM Veri Dönüştürme Testi ---")

for i, text in enumerate(texts):
    print(f"\nÖrnek {i + 1}:")
    print(text)

print("\nToplam örnek sayısı:", len(texts))
