"""Compatibility entry point for manipulation.controller.supervised_transfer_plan."""
import sys

if __name__ == "__main__":
    import runpy
    # Use the original module entry point, including its CLI error handling.
    runpy.run_module("manipulation.controller.supervised_transfer_plan", run_name="__main__", alter_sys=True)
else:
    from manipulation.controller import supervised_transfer_plan as implementation
    sys.modules[__name__] = implementation
