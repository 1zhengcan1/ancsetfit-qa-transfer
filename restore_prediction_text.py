"""Rejoin public result IDs with locally downloaded dataset text for diagnostics."""
from pathlib import Path
import pandas as pd

ROOT=Path(__file__).resolve().parent
for task in ['emotion','qevasion','qnli']:
    test=pd.read_parquet(ROOT/'data/processed'/task/'test.parquet')
    for path in (ROOT/'results'/task).glob('*/predictions.csv'):
        result=pd.read_csv(path)
        if {'text_a','text_b','group'}.issubset(result.columns):continue
        restored=result.merge(test[['id','text_a','text_b','group']],on='id',how='left',validate='one_to_one',sort=False)
        assert restored.id.tolist()==result.id.tolist() and restored.group.notna().all()
        restored.to_csv(path,index=False,encoding='utf-8-sig')
print('Prediction texts restored from the local test splits.')
