"""Put the vendored Ch3 modules on sys.path (they use top-level imports: params, objects, utils, ...)."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
for p in (os.path.join(HERE, "third_party"), os.path.join(HERE, "ch3")):
    if p not in sys.path:
        sys.path.insert(0, p)
