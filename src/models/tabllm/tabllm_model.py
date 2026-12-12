
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModel


class TabularSerializer:
    """
    Tablo satırlarını TabLLM için metinsel girdiye dönüştürür.
    Eksik değerleri kontrol eder.
    Hedef sütunun özellik olarak kullanılmasını engeller.
    sample_id değerlerini embedding'lerle eşleştirmek için korur.
    """

    def __init__(
        self,
        feature_columns,
        target_column,
        sample_id_column="sample_id"
    ):

        if not feature_columns:
            raise ValueError("Özellik sütunları boş olamaz.")

        if not target_column:
            raise ValueError("Hedef sütun belirtilmelidir.")

        if target_column in feature_columns:
            raise ValueError(
                f"'{target_column}' hedef sütunu özellikler arasında "
                "bulunamaz. Label leakage riski!"
            )

        if sample_id_column in feature_columns:
            raise ValueError(
                f"'{sample_id_column}' özellik olarak kullanılamaz."
            )

        if len(feature_columns) != len(set(feature_columns)):
            raise ValueError(
                "Özellik sütunlarında tekrar eden sütun var."
            )

        self.feature_columns = feature_columns
        self.target_column = target_column
        self.sample_id_column = sample_id_column

    def serialize_row(self, row):

        parts = []

        for column in self.feature_columns:

            if column not in row:
                raise ValueError(
                    f"Satırda '{column}' sütunu bulunamadı."
                )

            value = row[column]

            if pd.isna(value):
                value = "missing"

            elif isinstance(value, str) and not value.strip():
                value = "missing"

            parts.append(f"{column} is {value}")

        return ". ".join(parts) + "."

    def serialize_rows(self, rows):

        if not rows:
            raise ValueError("Veri listesi boş olamaz.")

        sample_ids = []
        serialized_texts = []

        for row in rows:

            if self.sample_id_column not in row:
                raise ValueError(
                    f"Satırda '{self.sample_id_column}' bulunamadı."
                )

            sample_id = row[self.sample_id_column]

            if pd.isna(sample_id):
                raise ValueError("sample_id boş olamaz.")

            sample_ids.append(sample_id)

            serialized_texts.append(
                self.serialize_row(row)
            )

        if len(sample_ids) != len(set(sample_ids)):
            raise ValueError(
                "sample_id değerleri benzersiz olmalıdır."
            )

        return sample_ids, serialized_texts


class TabLLMModel:

    def __init__(self, model_name="google/flan-t5-small"):

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        print(f"Kullanılan cihaz: {self.device}")

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)

        self.model.to(self.device)
        self.model.eval()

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

                outputs = self.model.encoder(
                    input_ids=inputs["input_ids"],
                    attention_mask=inputs["attention_mask"]
                )

                hidden_states = outputs.last_hidden_state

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
