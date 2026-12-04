from types import SimpleNamespace as NS
import unittest

from benchmark import CORPORA, align, sample, scorable, tally


class BenchmarkTests(unittest.TestCase):
    def test_sampling_and_rule_precedence(self):
        sources = [dict(source_id=f'{corpus}{i}', datasets=[corpus],
                        source_sentence='They ran out.', target_pv='ran out',
                        target_pv_lemma='ran out' if i == 0 else 'run out')
                   for corpus in CORPORA for i in range(20)]
        rules = [dict(source_id='', old_lemma='ran out', new_lemma='run out', reason='global'),
                 dict(source_id='paws0', old_lemma='ran out', new_lemma='run away', reason='local')]
        rows = sample(sources, rules)
        self.assertEqual(rows, sample(list(reversed(sources)), rules))
        self.assertEqual(len(rows), 64)
        self.assertEqual(next(r['gold'] for r in rows if r['source_id'] == 'paws0'), 'run away')

    def test_split_repeated_and_invalid_offsets(self):
        head = NS(id=1, text='put', lemma='put', upos='VERB', head=0, deprel='root',
                  start_char=0, end_char=3, xpos='VBD', feats=None)
        particle = NS(id=2, text='out', lemma='out', head=1, deprel='compound:prt',
                      start_char=7, end_char=10)
        tokens = [NS(words=[word], start_char=word.start_char, end_char=word.end_char)
                  for word in (head, particle)]
        sentence = NS(words=[head, particle], tokens=tokens)
        doc = NS(sentences=[sentence])
        self.assertEqual(align(doc, 'put it out', 'put out')['particle_span'], [7, 10])
        self.assertEqual(align(NS(sentences=[sentence, sentence]), 'put it out', 'put out')
                         ['alignment'], 'repeated_match')
        self.assertEqual(align(doc, 'put it off', 'put out')['alignment'], 'unusable_offsets')

    def test_fixes_regressions_and_abstentions(self):
        items = [dict(gold='a', predictions=dict(stanza='b', spacy='a')),
                 dict(gold='a', predictions=dict(stanza='a', spacy=None))]
        self.assertEqual(tally(items, 'spacy', {'a'}),
                         dict(correct=1, fixes=1, regressions=1, abstentions=1, inventory_matches=1))

    def test_scoring_requires_alignment_and_label(self):
        good = dict(alignment='aligned', gold='take off')
        self.assertEqual(scorable([good, dict(alignment='aligned', gold=''),
                                  dict(alignment='repeated_match', gold='take off')]), [good])
