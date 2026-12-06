from datasets import load_dataset


class CorpusLoader:
    def __init__(self):
        self.dataset_name = "freshstack/corpus-oct-2024"
        self.config_name = "langchain"

    def load(self):
        dataset = load_dataset(
            self.dataset_name,
            self.config_name,
            split="train"
        )

        records = []

        for row in dataset:
            text = row["text"].strip()

            if not text:
                continue

            records.append(
                {
                    "id": row["_id"],
                    "text": text,
                    "url": row["metadata"].get("url"),
                    "metadata": row["metadata"]
                }
            )

        return records

    def load_raw(self):
        return load_dataset(
            self.dataset_name,
            self.config_name,
            split="train"
        )