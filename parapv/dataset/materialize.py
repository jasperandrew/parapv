"""Read saved source annotations for offline materialization."""
from pathlib import Path

from parapv.pipeline.annotation import DEFAULT_ANNOTATION_MODE
from parapv.tools.io import digest, file_hash, read_json
from parapv.pipeline.workflow import read_stage, stage_directory


def optional_stage(work, stage, ids, *, annotation_mode=DEFAULT_ANNOTATION_MODE):
    directory = stage_directory(work, stage, annotation_mode=annotation_mode)
    path = directory / 'config.json'
    if not path.exists():
        if (directory / 'attempts.jsonl').exists():
            raise ValueError(f'{stage} log lacks configuration')
        return [], None
    saved = read_json(path)
    # Read historical judgments under their own saved specification. Execution
    # still requires the current configuration; exports never rebind old runs.
    if (saved.get('annotation_mode') != annotation_mode
            or saved.get('sources_sha256') != file_hash(Path(work) / 'prepared/sources.jsonl')
            or saved.get('prepared_manifest_sha256') != file_hash(Path(work) / 'prepared/manifest.json')
            or digest(saved.get('rubric')) != saved.get('rubric_sha256')
            or digest(saved.get('questions')) != saved.get('questions_sha256')):
        raise ValueError('saved annotation specification or prepared-source binding is inconsistent')
    config = saved
    return read_stage(work, stage, config, ids), config


def annotation_for(source, histories, config, annotation_mode=DEFAULT_ANNOTATION_MODE):
    history = histories[source['source_id']]
    result = next((event for event in history if event['status'] == 'completed'), None)
    if result:
        return {**result['source_pv_annotation'], 'status': 'completed', 'annotation_mode': annotation_mode,
                'model': result['jev_model'], 'rubric_sha256': result['rubric_sha256'],
                'request_payload': result['request_payload'],
                **({'target_mapping': result['target_mapping']} if 'target_mapping' in result else {}),
                'request_metadata': {k: result[k] for k in
                                     ('configuration_sha256', 'judge_idempotency_key', 'request_payload_sha256',
                                      'created_unix', 'jev_endpoint')}}
    return {'status': 'failed' if history else 'missing', 'annotation_mode': annotation_mode,
            'class': None, 'is_true_pv': None,
            'confidence': None, 'selected_option_probability': None, 'probabilities': None,
            'model': config['jev_model'] if config else None,
            'rubric_sha256': config['rubric_sha256'] if config else None,
            'last_error': history[-1].get('error') if history else None}
