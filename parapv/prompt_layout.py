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

# Exact compatible generation-first implementations after prompt relocation.
GENERATION_BATCH_HASHES = (
    RELOCATION_HASHES['batch.py'][1],
    'd04e055e3df5c47cbfca7d6327073c5908ee8bf67cf678d77d65fa4ae7da710c',
    '9f7516c3ed43d1bc7c1cac3bfada5a674c18185cff3b5e87a57458f2a7d47270',
    'caeba719cd23f9d268ba9b3726a02ade87dd699f19d1788d464473b3c212b774',
    '40b603e9ae554b4efbfc6a68c492321312dfc4974179c495544c1aa90bccafe9',
)


ANNOTATION_RETIRE_JUDGE_HASHES = {
    'workflow.py': (
        {'5b352fed1eb57eae19553f4b4a1d0997baa97a65f92cfbff21397e2bca4f2417',
         '08cf1983496c2ad484d66c974b90346ce7eca03f73a7f00a414ef222292c37ce',
         RELOCATION_HASHES['workflow.py'][1]},
        '515d21b2facde7ab4255339beddd2f2e7fdd9b12c5e857d0442653ca2897c169',
    ),
    'clients.py': (
        {'d1f1f144676da408a0ffca1b1228853320288815ce8c2961ea64df4cd0bd9173'},
        '7ea39a0a8e68f8cf8f98dd04ca3ccf38c19d306117d843dceec3a621436d0daf',
    ),
    'prompts.py': (
        {'9bd541d21e98b66c2a50a28662b7f9c175f5b30da936370186b1fb6b235233aa'},
        RELOCATION_HASHES['prompts.py'][1],
    ),
    'rubric.py': (
        {'65efb0a5bafd713447a287f324ecfad97dda5873f3412d05f7e150febeaf94a9'},
        RELOCATION_HASHES['rubric.py'][1],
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
    if (saved.get('pipeline') == 'generation-first' and saved.get('stage') == 'generation'
            and current.get('batch.py') == GENERATION_BATCH_HASHES[-1]
            and hashes.get('batch.py') in (RELOCATION_HASHES['batch.py'][0], *GENERATION_BATCH_HASHES)):
        hashes['batch.py'] = GENERATION_BATCH_HASHES[-1]
    if saved.get('stage') == 'annotation':
        for name, (before, after) in ANNOTATION_RETIRE_JUDGE_HASHES.items():
            if hashes.get(name) in before and current.get(name) == after:
                hashes[name] = after
    for name, (before, after) in RELOCATION_HASHES.items():
        if hashes.get(name) == before and current.get(name) == after:
            hashes[name] = after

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
