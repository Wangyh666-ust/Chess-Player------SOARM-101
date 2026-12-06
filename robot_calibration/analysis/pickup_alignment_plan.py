"""Compatibility entry point for manipulation.controller.pickup_alignment_plan."""
import sys

if __name__ == "__main__":
    import runpy
    # Use the original module entry point, including its CLI error handling.
    runpy.run_module("manipulation.controller.pickup_alignment_plan", run_name="__main__", alter_sys=True)
else:
    from manipulation.controller import pickup_alignment_plan as implementation
    sys.modules[__name__] = implementation
