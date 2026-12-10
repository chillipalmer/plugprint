"""Model families. Every model renders block by block from plain arrays, so a
package needs nothing but its JSON manifest and a tensor file to play back."""
from .base import Model, model_from_parts
from .bias import BiasCurveModel
from .dynamic import DynamicCurveModel
from .fir import FIRModel
from .recurrent import RecurrentModel
from .wh import WHModel

FAMILIES = {"fir": FIRModel, "wiener_hammerstein": WHModel, "dynamic_curve": DynamicCurveModel,
            "bias_curve": BiasCurveModel, "recurrent": RecurrentModel}

__all__ = ["FAMILIES", "BiasCurveModel", "DynamicCurveModel", "FIRModel", "Model", "RecurrentModel", "WHModel", "model_from_parts"]
