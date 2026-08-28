import json
import sys
from pathlib import Path
from typing import Any

sys.path.append(str(Path(__file__).resolve().parents[1]))
from config import config

GOLDEN_DATASET_FILE = "golden_dataset.jsonl"

# Exemple de structure -- à remplacer par vos vraies questions/réponses
# une fois le système testé sur vos données réelles.
EXAMPLE_ENTRIES = [
    {
        "question": "Quels problèmes de facturation reviennent le plus souvent ?",
        "ground_truth": "À COMPLÉTER : écrivez ici la réponse correcte telle "
                         "que vous la connaissez en ayant lu les vrais appels concernés.",
        "where": None,
    },
    {
        "question": "Comment se comporte l'agent X sur ses appels récents ?",
        "ground_truth": "À COMPLÉTER.",
        "where": {"agent_id": "REMPLACER_PAR_UN_VRAI_AGENT_ID"},
    },
]


def load_golden_dataset() -> list[dict[str, Any]]:
    path = Path(config.DATA_DIR) / GOLDEN_DATASET_FILE
    if not path.exists():
        raise FileNotFoundError(
            f"{path} introuvable. Créez-le avec vos propres questions/réponses "
            f"de référence (voir evaluation/golden_dataset.py pour le format), "
            f"ou lancez ce script une fois pour générer un exemple de départ."
        )
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def save_golden_dataset(entries: list[dict[str, Any]]) -> Path:
    out_path = Path(config.DATA_DIR) / GOLDEN_DATASET_FILE
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for entry in entries:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return out_path


if __name__ == "__main__":
    path = Path(config.DATA_DIR) / GOLDEN_DATASET_FILE
    if path.exists():
        entries = load_golden_dataset()
        print(f"[golden_dataset] {len(entries)} questions déjà présentes dans {path}")
    else:
        out_path = save_golden_dataset(EXAMPLE_ENTRIES)
        print(f"[golden_dataset] fichier d'exemple créé dans {out_path}")
        print("[golden_dataset] éditez-le avec vos vraies questions avant de lancer l'évaluation.")