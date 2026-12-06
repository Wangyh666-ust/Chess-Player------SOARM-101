"""Legacy import for archived runs. See manipulation.controller.e4_act."""
import sys
from manipulation.controller import e4_act

sys.modules[__name__] = e4_act
