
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
