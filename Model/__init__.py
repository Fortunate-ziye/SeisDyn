import sys

sys.modules.setdefault("model", sys.modules[__name__])
from . import model as _model
sys.modules.setdefault("model.model", _model)
