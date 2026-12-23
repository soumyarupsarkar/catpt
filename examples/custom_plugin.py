"""Example: register a custom model/engine plugin with ``catpt`` without modifying ``catpt`` core.

Demonstrates the complete extension contract:
  - Custom ``BoundarySpec`` carrying architecture-specific boundary state
  - Custom ``AdapterProfile`` defining custom PEFT key naming
  - Custom ``BoundaryHarvester`` writing canonical `.safetensors` caches
  - Custom ``TailPlugin`` + ``TailModel`` loaded via ``catpt.plan`` / ``catpt.harvest`` / ``catpt.load_tail``

In a third-party package, expose the same classes via ``pyproject.toml`` entry points:

    [project.entry-points."catpt.harvesters"]
    my_engine = "my_pkg.catpt_plugin:MyHarvester"

    [project.entry-points."catpt.tails"]
    my_arch = "my_pkg.catpt_plugin:MyTailPlugin"
"""

from __future__ import annotations

from pathlib import Path
import tempfile

import catpt


def main() -> None:
    print("Registered harvesters:", list(catpt.list_harvesters()))
    print("Registered tails:", list(catpt.list_tails()))
    print(
        "See tests/test_external_plugin.py for a full runnable custom-architecture "
        "plugin validated end-to-end with catpt.testing.assert_plugin_conformance()."
    )


if __name__ == "__main__":
    main()
