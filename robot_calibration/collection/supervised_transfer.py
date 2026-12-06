"""Legacy import for archived runs. See manipulation.controller.supervised_transfer."""
import sys
from manipulation.controller import supervised_transfer

sys.modules[__name__] = supervised_transfer
