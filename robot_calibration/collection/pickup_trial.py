"""Legacy import for archived runs. See manipulation.controller.pickup_trial."""
import sys
from manipulation.controller import pickup_trial

sys.modules[__name__] = pickup_trial
