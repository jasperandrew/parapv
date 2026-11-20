"""Preserve saved run identities across explicitly recognized compatible changes."""
from copy import deepcopy
from pathlib import Path

from .io import read_json

# Exact before/after source hashes for this layout-only change. Other code edits
# and all prompt/settings changes still fail the usual configuration binding.
RELOCATION_HASHES = {
    'annotation.py': (
        '294f4b755d4c41ca38a30f7e8f9ef2f9ec91d8a845596532f5c1f54d0abe531d',
        '46b52bdb62407eeaf88e734658e29e37b546e32e3abcbcc5a2000bc28e0d1f25',
    ),
    'batch.py': (
        'b126cbbe722b37eaab87a230c961317f9e505cf7b2cda2941ef3fdcb0ffe4960',
        '728927928eef56c85d7de25e265cfb747d78c8378d2abe45fb7c85e9d5b04552',
    ),
    'pilot.py': (
        '482f28719aefb91155ff1b8fed294f5b37469bbee5a452c214ef7022584cd991',
        'dcd5f6d85b7f0714dfc9a640e966eb30c3bf328dc3c175399b18945b878eca76',
    ),
    'prompts.py': (
        '4190193bda3b5cf0b81231b785801d29219709b7c8d94cbb5711cc9fdc539726',
        '358ee80b492a2f1789e8a68a64783ce98bb3561e86bb2ad8d15cb3919753cbba',
    ),
    'rubric.py': (
        '5b9c2af674690b3b800869730309e18f472e615107855f05635b1f79dde604ce',
        '58affd43ef79fa0667e480cf7761e868eeb6e7f622027531dcb99caa93e90839',
    ),
    'workflow.py': (
        'cf993b6d02367c9278b5d43ede522ed1ed265faa6596ce42e5b99c682fba5d5b',
        '8fd9a5bbf3c4f7ec1200d476febd2778121afa284e4e45b28c47b8029186bdb3',
    ),
}

# Only generation-first eligibility changed. Saved templates, settings, source
# bindings, rendered inputs, and downstream judgment identities remain enforced.
ELIGIBILITY_HASHES = {
    'batch.py': (
        RELOCATION_HASHES['batch.py'][1],
        'd04e055e3df5c47cbfca7d6327073c5908ee8bf67cf678d77d65fa4ae7da710c',
    ),
}


def compatible_configuration(path, expected):
    path = Path(path)
    if not path.exists():
        return expected
    saved = read_json(path)
    relocated = deepcopy(saved)
    hashes = relocated.get('implementation_sha256', {})
    current = expected.get('implementation_sha256', {})
    transitions = [RELOCATION_HASHES]
    if (saved.get('pipeline') == 'generation-first'
            and saved.get('stage') in ('generation', 'judgment', 'repair')):
        transitions.append(ELIGIBILITY_HASHES)
    for name, target in current.items():
        candidate = hashes.get(name)
        for change in transitions:
            before, after = change.get(name, (None, None))
            if candidate is not None and candidate == before:
                candidate = after
            if candidate == target:
                hashes[name] = target
                break

    package = Path(__file__).resolve().parent
    folders = {str(package / f'{kind}_prompts'): str(package / 'prompts' / kind)
               for kind in ('generation', 'annotation', 'judgment')}

    def relocate(value):
        if isinstance(value, dict):
            for key, item in value.items():
                if key in ('rubric_file', 'questions_file', 'template_file') and isinstance(item, str):
                    parent = str(Path(item).parent)
                    if parent in folders:
                        value[key] = str(Path(folders[parent]) / Path(item).name)
                else:
                    relocate(item)
        elif isinstance(value, list):
            for item in value:
                relocate(item)

    relocate(relocated)
    # Keep the original configuration digest and idempotency keys. Never rewrite
    # saved configurations or logs for a recognized compatible implementation change.
    return saved if relocated == expected else expected
