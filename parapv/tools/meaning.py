"""Request and response handling for Jev meaning scoring."""
import json
import math

FULL, CORE = "full_meaning_preserved", "core_message_preserved"


def request_for(config, item):
    data = {k:item[k] for k in ('source_sentence','reference_sentence')}
    return {'model':config['jev_model'], 'state':config['prompt']+'\n\n'+json.dumps(data,ensure_ascii=False), 'questions':config['questions']}


def parse_answers(raw, request):
    if not isinstance(raw, dict) or raw.get('model') != request['model']:
        raise ValueError('resolved model drift or invalid response')
    result = {}
    for name in request['questions']:
        p = raw.get('answers',{}).get(name,{}).get('noul')
        if type(p) not in (float,int) or not math.isfinite(p) or not 0 <= p <= 1:
            raise ValueError('invalid probability: '+name)
        result[name] = p
    return result

