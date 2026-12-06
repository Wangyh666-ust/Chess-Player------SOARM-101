"""Compatibility entry point for manipulation.controller.trial1_clearance."""
import sys

if __name__ == "__main__":
    import runpy
    # Use the original module entry point, including its CLI error handling.
    runpy.run_module("manipulation.controller.trial1_clearance", run_name="__main__", alter_sys=True)
else:
    from manipulation.controller import trial1_clearance as implementation
    sys.modules[__name__] = implementation
