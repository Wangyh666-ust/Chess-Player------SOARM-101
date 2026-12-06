"""Compatibility entry point for manipulation.controller.f4_lift."""
import sys

if __name__ == "__main__":
    import runpy
    # Use the original module entry point, including its CLI error handling.
    runpy.run_module("manipulation.controller.f4_lift", run_name="__main__", alter_sys=True)
else:
    from manipulation.controller import f4_lift as implementation
    sys.modules[__name__] = implementation
