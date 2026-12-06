"""Legacy import for archived runs. See manipulation.controller.staged_knight."""
import sys
from manipulation.controller import staged_knight

sys.modules[__name__] = staged_knight
