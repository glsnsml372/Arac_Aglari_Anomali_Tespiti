
import torch
from transformers import AutoTokenizer, AutoModel


class TabularSerializer:
    """
    Tablo satırlarını TabLLM için metinsel girdiye dönüştürür.
    """

    def __init__(self, feature_columns):

        if not feature_columns:
            raise ValueError("Özellik sütunları boş olamaz.")

        self.feature_columns = feature_columns

    def serialize_row(self, row):

        parts = []

        for column in self.feature_columns:

            if column not in row:
                raise ValueError(
                    f"Satırda '{column}' sütunu bulunamadı."
                )

            value = row[column]

            parts.append(f"{column} is {value}")

        return ". ".join(parts) + "."

    def serialize_rows(self, rows):

        if not rows:
            raise ValueError("Veri listesi boş olamaz.")

        return [
            self.serialize_row(row)
            for row in rows
        ]


class TabLLMModel:

    def __init__(self, model_name="google/flan-t5-small"):

        # GPU veya CPU seçimi
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        print(f"Kullanılan cihaz: {self.device}")

        # Tokenizer yükleme
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)

        # Modeli yükleme
        self.model = AutoModel.from_pretrained(model_name)

        self.model.to(self.device)
        self.model.eval()

        # Embedding boyutu
        self.embedding_dim = self.model.config.d_model

        print(f"Embedding boyutu: {self.embedding_dim}")

    def get_embeddings(self, texts, batch_size=8):

        if not texts:
            raise ValueError("Metin listesi boş olamaz.")

        if batch_size <= 0:
            raise ValueError("Batch size pozitif olmalıdır.")

        all_embeddings = []

        for i in range(0, len(texts), batch_size):

            batch_texts = texts[i:i + batch_size]

            inputs = self.tokenizer(
                batch_texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=256
            )

            inputs = {
                key: value.to(self.device)
                for key, value in inputs.items()
            }

            with torch.no_grad():

                # T5 encoder çıktısı
                outputs = self.model.encoder(
                    input_ids=inputs["input_ids"],
                    attention_mask=inputs["attention_mask"]
                )

                hidden_states = outputs.last_hidden_state

                # Padding tokenlarını hesaba katmadan ortalama
                mask = inputs["attention_mask"].unsqueeze(-1)

                summed = (hidden_states * mask).sum(dim=1)

                counts = mask.sum(dim=1).clamp(min=1)

                embeddings = summed / counts

            all_embeddings.append(embeddings.cpu())

        result = torch.cat(all_embeddings, dim=0)

        result = result.to(
            device="cpu",
            dtype=torch.float32
        )

        assert result.shape == (
            len(texts),
            self.embedding_dim
        )

        return result
