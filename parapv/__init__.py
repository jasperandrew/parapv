"""Independent, exact-source ParaPV workflow. Importing it makes no API calls."""

from importlib import import_module
import sys

# Historical Python imports resolve to the canonical implementation modules.
_FLAT_IMPORTS = {
    'pipeline': ('annotation', 'batch', 'clients', 'generation', 'prompts',
                 'rubric', 'selection', 'workflow'),
    'dataset': ('prepare', 'batch_materialize', 'materialize', 'dataset_export'),
    'tools': ('io', 'costs', 'progress', 'reporting'),
}
for _group, _names in _FLAT_IMPORTS.items():
    for _name in _names:
        _module = import_module(f'{__name__}.{_group}.{_name}')
        globals()[_name] = sys.modules[f'{__name__}.{_name}'] = _module
