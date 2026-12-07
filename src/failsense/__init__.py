"""FailSense: failure detection for frozen image classifiers via cross-layer disagreement.

This package currently implements only **Model A** — the frozen, pretrained
CIFAR-10 classifier whose predictions FailSense will later learn to audit.
No auxiliary detector ("Model B"), probes, or ensembles are implemented yet.
"""

__version__ = "0.1.0"
