"""Model families. Every model renders block by block from plain arrays, so a
package needs nothing but its JSON manifest and a tensor file to play back."""
from .base import Model, model_from_parts
from .dynamic import DynamicCurveModel
from .fir import FIRModel
from .lookahead import LookaheadGainModel
from .recurrent import RecurrentModel
from .wh import WHModel

FAMILIES = {"fir": FIRModel, "wiener_hammerstein": WHModel, "dynamic_curve": DynamicCurveModel,
            "lookahead_gain": LookaheadGainModel, "recurrent": RecurrentModel}

__all__ = ["FAMILIES", "DynamicCurveModel", "FIRModel", "LookaheadGainModel", "Model", "RecurrentModel", "WHModel", "model_from_parts"]
