
from src.models.roberta.roberta_model import RoBERTaModel

# Modeli yükle
roberta = RoBERTaModel()

# Test metinleri
texts = [
    "Vehicle sent a normal position update.",
    "Vehicle sent an unusual position update.",
    "Vehicle reported an unexpected location.",
    "Vehicle transmitted incorrect speed information.",
    "Vehicle behaved normally during communication."
]

# Batch embedding çıkarma
embeddings = roberta.get_embeddings(
    texts,
    batch_size=2
)

# Sonuçları göster
print("\n--- RoBERTa Batch Test Sonuçları ---")
print("İşlenen metin sayısı:", len(texts))
print("Embedding boyutu:", embeddings.shape)
print("Embedding cihazı:", embeddings.device)
print("Veri tipi:", embeddings.dtype)
print("İlk metnin ilk 10 değeri:", embeddings[0, :10])
