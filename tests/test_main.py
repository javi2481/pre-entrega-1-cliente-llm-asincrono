"""Tests of the script's exit code with a fake manager: no API keys or internet needed.
Tests del código de salida del script con un manager falso: sin API keys ni internet.
"""

import pytest

import main as script
from schemas import LLMError, ModelConfig, ModelResponse, StreamChunk

ERROR = LLMError(type="authentication", message="401")


# Fake manager that answers, or fails in the modes it is told to.
# Manager falso que responde, o falla en los modos que se le indiquen.
class FakeManager:
    def __init__(self, normal_error=None, stream_error=None) -> None:
        self.config = ModelConfig(provider="openai", model="fake", api_key="k")
        self.normal_error = normal_error
        self.stream_error = stream_error

    async def generate(self, messages):
        return ModelResponse(content="ok", provider="openai", model="fake", error=self.normal_error)

    async def stream(self, messages):
        yield StreamChunk(text="ok", error=self.stream_error)

    async def close(self):
        pass


# The script returns 0 if everything worked and 1 if either mode failed.
# El script devuelve 0 si todo funcionó y 1 si falló alguno de los dos modos.
@pytest.mark.parametrize(
    "manager, expected",
    [
        (FakeManager(), 0),
        (FakeManager(normal_error=ERROR), 1),
        (FakeManager(stream_error=ERROR), 1),
    ],
)
async def test_exit_code(monkeypatch, manager, expected) -> None:
    monkeypatch.setattr("sys.argv", ["main.py"])
    monkeypatch.setattr(script.AsyncLLMManager, "from_env", lambda provider: manager)
    assert await script.main() == expected


# A configuration error also ends with code 1.
# Un error de configuración también termina con código 1.
async def test_exit_code_on_configuration_error(monkeypatch) -> None:
    monkeypatch.setattr("sys.argv", ["main.py", "gemini"])
    assert await script.main() == 1
