"""Official GIFT dataset loading; no training dependencies."""
import os
import sys
from pathlib import Path

ALIASES = {
    "saugeen": "saugeenday", "temperature_rain": "temperature_rain_with_missing",
    "kdd_cup_2018": "kdd_cup_2018_with_missing", "car_parts": "car_parts_with_missing",
    "loop_seattle": "LOOP_SEATTLE", "sz_taxi": "SZ_TAXI", "m_dense": "M_DENSE",
}
OFFICIAL_MANIFEST_SHA256 = "d89f8247cf455a953cdfb961b1ddd8fe452bfd8e3131b641fcc54234b710d949"


def setup_dataset(gift_repo,data_root):
    os.environ['GIFT_EVAL']=str(Path(data_root).resolve());sys.path.insert(0,str(Path(gift_repo).resolve()/'src'))
    from gift_eval.data import Dataset
    return Dataset


def task_dataset(Dataset,data_root,config):
    name,freq_label,term=config.split('/');raw_name=ALIASES.get(name,name)
    if (Path(data_root)/raw_name/freq_label).exists():raw_name+='/'+freq_label
    probe=Dataset(name=raw_name,term=term,to_univariate=False)
    return Dataset(name=raw_name,term=term,to_univariate=probe.target_dim>1)
