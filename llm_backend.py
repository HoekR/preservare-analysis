"""
llm_backend.py — unified LLM wrapper for the VOC preservation analysis.

Supports:
  - Ollama  (local models, e.g. llama3.2)  — default, free, no API key needed
  - OpenAI  (gpt-4o-mini, gpt-4o, …)      — requires OPENAI_API_KEY env var

Usage in notebook cell 2:
    from llm_backend import LLMBackend
    analyzer = LLMBackend(model="llama3.2", backend="ollama")
    response = analyzer.analyze_text(text="...", prompt="System instruction.")
"""
from __future__ import annotations

from typing import Optional


class LLMBackend:
    """Thin, unified wrapper around Ollama or OpenAI chat completions."""

    def __init__(
        self,
        model: str = "llama3.2",
        backend: str = "ollama",
        host: Optional[str] = None,
    ):
        """
        Parameters
        ----------
        model : str
            Model name.
            - Ollama:  any locally pulled model, e.g. "llama3.2", "mistral"
            - OpenAI:  "gpt-4o-mini", "gpt-4o", "gpt-3.5-turbo", etc.
        backend : str
            "ollama" (default) or "openai".
        host : str, optional
            Custom Ollama server URL (e.g. "http://remote-host:11434").
            Ignored for OpenAI.
        """
        self.model   = model
        self.backend = backend

        if backend == "ollama":
            try:
                import ollama
            except ImportError:
                raise ImportError(
                    "The 'ollama' package is not installed. "
                    "Run:  pip install ollama"
                )
            self._client = ollama.Client(host=host)

        elif backend == "openai":
            try:
                import openai
            except ImportError:
                raise ImportError(
                    "The 'openai' package is not installed. "
                    "Run:  pip install openai"
                )
            import os
            api_key = os.environ.get("OPENAI_API_KEY")
            if not api_key:
                raise EnvironmentError(
                    "OPENAI_API_KEY environment variable not set.\n"
                    "Export it before starting Jupyter:\n"
                    "  export OPENAI_API_KEY='sk-...'"
                )
            self._client = openai.OpenAI(api_key=api_key)

        else:
            raise ValueError(
                f"Unknown backend '{backend}'. Choose 'ollama' or 'openai'."
            )

    # ── main method ───────────────────────────────────────────────────────────

    def analyze_text(self, text: str, prompt: str = "") -> str:
        """
        Send `prompt` (system instruction) + `text` (user message) to the LLM.

        Parameters
        ----------
        text : str
            User message / query.
        prompt : str
            System instruction prepended to the conversation.

        Returns
        -------
        str
            The model's reply.
        """
        messages: list[dict] = []
        if prompt:
            messages.append({"role": "system", "content": prompt})
        messages.append({"role": "user", "content": text})

        if self.backend == "ollama":
            response = self._client.chat(model=self.model, messages=messages)
            return response.message.content
        else:  # openai
            response = self._client.chat.completions.create(
                model=self.model,
                messages=messages,
            )
            return response.choices[0].message.content

    # kept for drop-in compatibility with the old OllamaAnalyzer
    def analyze_image(self, base64_image: str, prompt: str) -> str:  # pragma: no cover
        raise NotImplementedError(
            "Image analysis is not supported by LLMBackend. "
            "Use OllamaAnalyzer directly for image tasks."
        )
