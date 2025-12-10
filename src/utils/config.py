import os
import yaml
from types import SimpleNamespace

def _dict_to_namespace(d):
    """
    递归地把 dict 转成 SimpleNamespace，
    这样你可以用 cfg.xxx 访问，而不是 cfg["xxx"]。
    """
    if isinstance(d, dict):
        return SimpleNamespace(**{k: _dict_to_namespace(v) for k, v in d.items()})
    elif isinstance(d, list):
        return [_dict_to_namespace(v) for v in d]
    else:
        return d
        

def load_config(config_path: str):
    if not os.path.isfile(config_path):
        raise FileNotFoundError(f"Config file {config_path} not found")

    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
        
    cfg = _dict_to_namespace(config)
    return cfg