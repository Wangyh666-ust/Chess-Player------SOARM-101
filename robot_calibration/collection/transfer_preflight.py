"""Compatibility entry point for manipulation.controller.transfer_preflight."""
import sys

if __name__ == "__main__":
    import runpy
    # Use the original module entry point, including its CLI error handling.
    runpy.run_module("manipulation.controller.transfer_preflight", run_name="__main__", alter_sys=True)
else:
    from manipulation.controller import transfer_preflight as implementation
    sys.modules[__name__] = implementation
