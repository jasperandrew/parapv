from types import SimpleNamespace as NS

from parapv.dataset.lemmatization import counts, predict, requires_review


def test_split_target_predictions_and_review():
    source = dict(id=1, source_id='source', datasets=['paws'], source_sentence='saw it through',
                  target_pv='saw through', target_pv_lemma='see through')
    words = [NS(id=1, text='saw', lemma='see', upos='VERB', xpos='VBD', head=0,
                deprel='root', start_char=0, end_char=3),
             NS(id=2, text='through', lemma='through', head=1, deprel='compound:prt',
                start_char=7, end_char=14)]
    segment = NS(words=words, tokens=[NS(words=[word], start_char=word.start_char,
                                        end_char=word.end_char) for word in words])

    def lookup(*args, **kwargs):
        return ('see', 'saw')

    def is_base(tag):
        return tag == 'VB'

    repair = NS(new_lemma='saw through', reason='review')
    row = predict(source, NS(sentences=[segment]), repair, lookup, is_base)
    assert row['alignment'] == 'aligned'
    assert row['raw_prediction'] == 'see through'
    assert row['conservative_candidate'] is None
    assert row['candidate_status'] == 'ambiguous_lemma'
    assert requires_review(row)
    assert counts([row])['raw_agreement'] == 0
    assert predict(source, NS(sentences=[segment, segment]), None, lookup, is_base)[
        'alignment'] == 'repeated_match'
    assert predict({**source, 'source_sentence': 'saw it THROuGH'}, NS(sentences=[segment]),
                   None, lookup, is_base)['alignment'] == 'unusable_offsets'
