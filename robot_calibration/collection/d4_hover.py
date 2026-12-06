"""Legacy import for archived runs. See manipulation.controller.d4_hover."""
import sys
from manipulation.controller import d4_hover

sys.modules[__name__] = d4_hover
