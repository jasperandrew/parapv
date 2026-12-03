"""Validate and replay the committed final runs against the current preparation."""
from dataclasses import dataclass

from parapv.dataset.batch_materialize import attach_meaning, build_dataset
from parapv.dataset.paired_export import REFERENCES
from parapv.dataset.prepare import ROOT
from parapv.pipeline.batch import generated_by_source, validate_log
from parapv.pipeline.prompts import MODES
from parapv.pipeline.workflow import validate_events, verify_annotation_inputs
from parapv.tools.io import digest, events, file_hash, read_json

ARCHIVE = ROOT / 'parapv/data/generated'
SOURCE_FIELDS = ('source_id', 'source_sentence', 'target_pv', 'target_pv_lemma', 'datasets', 'record_ids')
# Digest of the release-bearing fields shared by the historical and current snapshots.
SOURCE_CONTENT_SHA256 = 'c93e68c7e015cf79ab53846777828b94b2fbc4f91104a694659d663145a05c64'


def load_final(sources):
    content = [{**{key: source[key] for key in SOURCE_FIELDS},
                'contributions': [{key: row[key] for key in ('dataset', 'record_id', 'record')}
                                  for row in source['contributions']]}
               for source in sorted(sources, key=lambda row: row['source_id'])]
    if digest(content) != SOURCE_CONTENT_SHA256:
        raise ValueError('prepared source content differs from the committed final runs')

    annotation = ARCHIVE / 'jev-construction'
    config = read_json(annotation / 'config.json')
    log = events(annotation / 'attempts.jsonl')
    validate_events(log, {s['source_id'] for s in sources}, config)
    verify_annotation_inputs(sources, log, config)
    labels = {e['source_id']: e['source_pv_annotation'] for e in log if e['status'] == 'completed'}
    if len(labels) != len(sources):
        raise ValueError('committed construction annotations are incomplete')

    snapshots = {}
    for mode in MODES:
        directory = ARCHIVE / f'gpt-{mode}'
        snapshots[mode] = (read_json(directory / 'config.json'), events(directory / 'attempts.jsonl'))
    selection = snapshots['basic'][0]['generation_selection']
    policy = selection['policy']
    if (policy != {'version': 1, 'enabled': True, 'annotation_mode': 'full-construction',
                   'pv_only': True, 'min_confidence': .70}
            or selection['policy_sha256'] != digest(policy)
            or selection['annotation_config_sha256'] != file_hash(annotation / 'config.json')
            or selection['annotation_attempts_sha256'] != file_hash(annotation / 'attempts.jsonl')):
        raise ValueError('committed generation selection differs from its annotation binding')

    selected, excluded = [], []
    for source in sources:
        label = labels[source['source_id']]
        confidence = label['confidence']
        if label['class'] == 'verb_particle' and confidence is not None and confidence >= policy['min_confidence']:
            selected.append(source)
        else:
            reason = ('non_pv_label' if label['class'] != 'verb_particle'
                      else 'missing_confidence' if confidence is None else 'below_confidence')
            excluded.append({**{key: source[key] for key in SOURCE_FIELDS}, 'annotation_class': label['class'],
                             'annotation_confidence': confidence, 'selection_reason': reason})
    ids = {s['source_id'] for s in selected}
    if digest(sorted(ids)) != selection['eligible_source_ids_sha256']:
        raise ValueError('committed generation cohort differs from its saved binding')
    for mode, (generation, attempts) in snapshots.items():
        if (generation['generation_selection'] != selection
                or generation['prompt_mode'] != mode
                or any(generation[key] != config[key] for key in ('sources_sha256', 'prepared_manifest_sha256'))
                or generation['prompt_sha256'] != digest(generation['prompt'])):
            raise ValueError(f'incompatible committed {mode} configuration')
        validate_log(attempts, 'generation', mode, generation, selected)
        if generated_by_source(attempts).keys() != ids:
            raise ValueError(f'committed {mode} generations are incomplete')
    return selected, selection, {'full-construction': (log, config)}, snapshots, excluded

@dataclass
class FinalReplay:
    sources: list
    dataset: tuple
    meaning: dict
    selection: dict
    annotation_runs: dict
    snapshots: dict
    excluded: list
    annotations: dict
    results: dict

    def scoring_rows(self):
        _, rows, metadata = self.dataset
        return [
            {**source, 'id': row['id'], 'metadata': details,
             'references': {mode: {'selected_reference_sentence': row[REFERENCES[mode]]} for mode in MODES}}
            for source, row, details in zip(self.sources, rows, metadata, strict=True)
        ]


def replay_final(all_sources):
    sources, selection, annotation_runs, snapshots, excluded = load_final(all_sources)
    sources.sort(key=lambda row: row['source_id'])
    annotations, results, dataset = build_dataset(
        all_sources, sources, snapshots, annotation_runs['full-construction'], 'full-construction', MODES)
    meaning = attach_meaning(None, None, sources, dataset, archived=ARCHIVE / 'jev-meaning')
    return FinalReplay(sources, dataset, meaning, selection, annotation_runs, snapshots, excluded, annotations, results)
