from pathlib import Path
import logging
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
(ROOT/'results'/'logs').mkdir(parents=True,exist_ok=True)
logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s',
                    handlers=[logging.FileHandler(ROOT/'results'/'logs'/'phase2_run.log',encoding='utf-8'),logging.StreamHandler()])
from phase2_pipeline import run_phase2

if __name__=='__main__':
    run_phase2()
