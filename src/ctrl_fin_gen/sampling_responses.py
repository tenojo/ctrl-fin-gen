"""Structured sampling over the existing OpenAI/vLLM Responses adapters.

Reuse their lazy clients, native artifacts, result translation, and recovery.
These adapters are local to sampling; the text-generation registry is unchanged.
"""

from .providers.openai import OpenAIProvider
from .providers.vllm_server import VLLMServerProvider


def selection_format(items, number_of_features, kind):
    """Return a Responses text.format schema; semantic checks remain local."""
    item = {'type': 'string'}
    if items:
        item['enum'] = list(items)
    properties = {'items': {
        'type': 'array', 'items': item,
        'minItems': number_of_features, 'maxItems': number_of_features,
    }}
    if kind == 'lemmas':
        properties['theme'] = {'type': 'string'}
    return {
        'type': 'json_schema', 'name': 'sampling_selection', 'strict': True,
        'schema': {'type': 'object', 'properties': properties,
                   'required': list(properties), 'additionalProperties': False},
    }


class _SamplingFormat:
    separate_artifacts = True

    def format_request(self, request):
        body = super().format_request(request)
        selection = request.conditions['sampling']
        body['text'] = {'format': selection_format(
            selection['items'], selection['number_of_features'], selection['kind'],
        )}
        return body


class OpenAISamplingProvider(_SamplingFormat, OpenAIProvider):
    pass


class VLLMSamplingProvider(_SamplingFormat, VLLMServerProvider):
    pass


def create_sampling_provider(settings, workspace, client=None):
    """Validate locally and construct an adapter without contacting a service."""
    providers = {'openai': OpenAISamplingProvider, 'vllm_server': VLLMSamplingProvider}
    if settings.backend not in providers:
        raise ValueError('Sampling supports only openai and vllm_server Responses backends.')
    if settings.mode != 'immediate':
        raise ValueError('Adaptive sampling requires immediate Responses requests.')
    if not isinstance(settings.model, str) or not settings.model.strip():
        raise ValueError('Supply a model for sampling.')
    maximum = settings.max_output_tokens
    if isinstance(maximum, bool) or not isinstance(maximum, int) or maximum <= 0:
        raise ValueError('The sampling output-token budget must be a positive integer.')
    provider = providers[settings.backend](settings, workspace, client)
    provider.validate_settings()
    return provider
