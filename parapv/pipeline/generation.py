"""GPT adapter for an exact, already-rendered production prompt."""
from parapv.pipeline.clients import load_env


def generate_rendered(model, rendered_input, reasoning_effort):
    load_env()
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise RuntimeError('Install the openai package to execute generation') from exc
    response = OpenAI().responses.create(model=model, input=rendered_input,
                                        reasoning={'effort': reasoning_effort})
    candidate = (response.output_text or '').strip()
    if not candidate:
        raise ValueError('OpenAI returned an empty candidate')
    usage = getattr(response, 'usage', None)
    return candidate, getattr(response, 'id', None), usage.model_dump() if usage else None
