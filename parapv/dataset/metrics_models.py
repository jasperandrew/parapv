"""Batched local inference for ParaPV metrics."""

import importlib.metadata
import logging
from pathlib import Path

from parapv.dataset.metrics_values import parse_metrics
from parapv.sources.pv_parsing import build_stanza_pipeline, parse_unique_texts, parser_fingerprint

LOG = logging.getLogger(__name__)
BERTSCORE = {'model': 'roberta-large', 'layer': 17, 'idf': False, 'rescale_with_baseline': False,
             'use_fast_tokenizer': False, 'token_limit': 512}
COLA = {'model': 'textattack/roberta-base-CoLA', 'token_limit': 512}


def model_snapshot(model, download):
    from huggingface_hub import hf_hub_download, snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    repo = 'FacebookAI/roberta-large' if model == 'roberta-large' else model
    weights = ('model.safetensors', 'pytorch_model.bin')

    def complete(snapshot):
        return (all((snapshot / name).is_file() for name in ('config.json', 'vocab.json', 'merges.txt'))
                and any((snapshot / name).is_file() for name in weights))

    LOG.info('Resolving %s (%s)', repo, 'downloads enabled' if download else 'local cache only')
    # Keep using complete snapshots cached under the historical alias.
    for cache_repo in dict.fromkeys((repo, model)):
        try:
            snapshot = Path(hf_hub_download(cache_repo, "config.json", local_files_only=True)).parent
        except LocalEntryNotFoundError:
            continue
        if complete(snapshot):
            return snapshot

    if not download:
        raise ValueError(f'checkpoint unavailable or incomplete for {repo}; use --download-models')
    # RoBERTa-large publishes both formats. Download only its safetensors weights.
    patterns = ['*.json', '*.txt', weights[0]]
    if repo == model:
        patterns.append(weights[1])
    snapshot = Path(snapshot_download(repo, allow_patterns=patterns))
    if not complete(snapshot):
        raise ValueError(f'incomplete downloaded checkpoint for {repo}')
    return snapshot


class LocalModels:
    def __init__(self, download):
        import torch

        self.torch = torch
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        LOG.info('Using %s for local inference', self.device)
        self.bert_path = model_snapshot(BERTSCORE['model'], download)
        self.cola_path = model_snapshot(COLA['model'], download)
        LOG.info('Fingerprinting Stanza English resources')
        self.fingerprint = {
            'bertscore': {**BERTSCORE, 'revision': self.bert_path.name},
            'cola': {**COLA, 'revision': self.cola_path.name},
            'stanza': parser_fingerprint(cpu=self.device == 'cpu', download_models=download),
            'versions': {name: importlib.metadata.version(name) for name in
                         ('bert-score', 'torch', 'transformers', 'tokenizers')},
            'device': self.device,
        }
        self.bert = None

    def load(self):
        from bert_score import BERTScorer
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        LOG.info('Loading BERTScore checkpoint')
        self.bert = BERTScorer(
            model_type=str(self.bert_path), num_layers=BERTSCORE['layer'], device=self.device,
            idf=BERTSCORE['idf'], rescale_with_baseline=BERTSCORE['rescale_with_baseline'],
            use_fast_tokenizer=BERTSCORE['use_fast_tokenizer'],
        )
        LOG.info('Loading CoLA checkpoint')
        self.cola_tokenizer = AutoTokenizer.from_pretrained(self.cola_path, local_files_only=True)
        self.cola = AutoModelForSequenceClassification.from_pretrained(
            self.cola_path, local_files_only=True).to(self.device).eval()
        LOG.info('Loading Stanza English pipeline')
        self.nlp = build_stanza_pipeline(use_gpu=self.device == 'cuda', local_only=True)

    def bert_scores(self, pairs, batch_size):
        # Match BERTScore's slow RoBERTa tokenizer preprocessing without truncating.
        from transformers import RobertaTokenizer

        tokenizer = self.bert._tokenizer
        limit = min(tokenizer.model_max_length, BERTSCORE['token_limit'])
        options = {'add_prefix_space': True} if isinstance(tokenizer, RobertaTokenizer) else {}
        lengths = {text: len(tokenizer.encode(text.strip(), truncation=False, verbose=False, **options))
                   for text in dict.fromkeys(text for pair in pairs for text in pair)}
        selected = [i for i, (source, text) in enumerate(pairs)
                    if lengths[source] <= limit and lengths[text] <= limit]
        scores = [None] * len(pairs)
        if selected:
            sources, candidates = zip(*(pairs[i] for i in selected))
            components = self.bert.score(list(candidates), list(sources), batch_size=batch_size)
            for i, values in zip(selected, zip(*(component.tolist() for component in components))):
                scores[i] = dict(zip(('precision', 'recall', 'f1'), values))
        return scores

    def cola_scores(self, texts, batch_size):
        tokenizer = self.cola_tokenizer
        encoded = tokenizer(texts, truncation=False, verbose=False)['input_ids']
        limit = min(tokenizer.model_max_length, COLA['token_limit'])
        selected = [i for i, ids in enumerate(encoded) if len(ids) <= limit]
        scores = [None] * len(texts)
        with self.torch.inference_mode():
            for start in range(0, len(selected), batch_size):
                indices = selected[start:start + batch_size]
                batch = tokenizer.pad({'input_ids': [encoded[i] for i in indices]},
                                      padding=True, return_tensors='pt').to(self.device)
                probs = self.cola(**batch).logits.softmax(dim=-1)
                for index, label, probability in zip(indices, probs.argmax(dim=-1).tolist(), probs[:, 1].tolist()):
                    scores[index] = {'label': 'acceptable' if label == 1 else 'unacceptable',
                                     'class_1_probability': probability}
        return scores

    def score(self, pairs, batch_size):
        if self.bert is None:
            self.load()
        parsed = parse_unique_texts(self.nlp, [text for pair in pairs for text in pair],
                                    batch_size, extractor=parse_metrics)
        return parsed, self.bert_scores(pairs, batch_size), self.cola_scores(
            [text for _, text in pairs], batch_size)
