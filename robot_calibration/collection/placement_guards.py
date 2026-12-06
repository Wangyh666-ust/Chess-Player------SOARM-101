"""Legacy import for archived runs. See manipulation.controller.placement_guards."""
import sys
from manipulation.controller import placement_guards

sys.modules[__name__] = placement_guards
