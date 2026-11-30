from config import MoBayesConfig
from llm_interface.ddxplus_display import is_numeric_scale

CONFIG = MoBayesConfig()


def apply(wm, fid, value, conf, bulk=False):
    schema = wm.likelihood_model.schema[fid]
    if not bulk and is_numeric_scale(schema.values) and value not in ("unknown", "absent"):
        wm.soft_update(fid, value, sigma=CONFIG.numeric_gaussian_sigma, confidence=conf)
    else:
        wm.update(fid, value, confidence=conf)
