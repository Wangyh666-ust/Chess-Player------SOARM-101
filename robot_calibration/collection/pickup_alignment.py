"""Legacy import for archived runs. See manipulation.controller.pickup_alignment."""
import sys
from manipulation.controller import pickup_alignment

sys.modules[__name__] = pickup_alignment
