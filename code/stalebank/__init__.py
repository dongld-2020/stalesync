"""StaleBank: asynchronous FL with a staleness- and quality-aware Knowledge Bank and sparse updates.

Package layout (see README.md):

* backend-agnostic core (numpy OR torch arrays; no torch import at module level):
  ``backend``, ``weights``, ``sparsify``, ``partition``, ``client_common``, ``server``,
  ``availability``, ``simulator``, ``metrics``, ``config``
* torch-only modules (imported lazily by ``run_experiment.py``):
  ``data``, ``models``, ``client``

The binding specification is ``docs/ALGORITHM_SPEC.md`` (v1). Every place where the code had to
choose something the spec does not fix is listed in README.md, section "Open decisions".
"""

__version__ = "0.1.0"
SPEC_VERSION = "v1"
