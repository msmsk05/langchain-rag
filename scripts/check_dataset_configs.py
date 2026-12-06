# scripts/check_dataset_configs.py

from datasets import get_dataset_config_names

configs = get_dataset_config_names(
    "freshstack/corpus-oct-2024"
)

for config in configs:
    print(config)