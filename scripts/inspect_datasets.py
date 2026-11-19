from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from batterymind import inventory, OUT

if __name__ == "__main__":
    (OUT / "reports").mkdir(parents=True, exist_ok=True)
    path = OUT / "reports" / "data_inventory.csv"
    inventory().to_csv(path, index=False)
    print(path)
