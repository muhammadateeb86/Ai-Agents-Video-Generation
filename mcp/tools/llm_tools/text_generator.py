from __future__ import annotations

import os

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq


class LLMTextGenerator:
	def __init__(self, model: str | None = None, temperature: float = 0.7) -> None:
		load_dotenv()
		provider = os.getenv("LLM_PROVIDER", "google").strip().lower()
		if provider == "groq":
			api_key = os.getenv("GROQ_API_KEY")
			if not api_key:
				raise ValueError("GROQ_API_KEY is required in .env")
			self._model_name = model or os.getenv("GROQ_MODEL", "llama-3.1-70b-versatile")
			self._client = ChatGroq(
				model=self._model_name,
				groq_api_key=api_key,
				temperature=temperature,
			)
			return

		api_key = os.getenv("GOOGLE_STUDIO_KEY")
		if not api_key:
			raise ValueError("GOOGLE_STUDIO_KEY is required in .env")
		self._model_name = model or os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
		self._client = ChatGoogleGenerativeAI(
			model=self._model_name,
			google_api_key=api_key,
			temperature=temperature,
		)

	@property
	def model_name(self) -> str:
		return self._model_name

	def generate(self, prompt: str) -> str:
		response = self._client.invoke([HumanMessage(content=prompt)])
		content = response.content
		if isinstance(content, list):
			return "".join(self._stringify_part(part) for part in content).strip()
		return str(content).strip()

	@staticmethod
	def _stringify_part(part: object) -> str:
		if isinstance(part, dict):
			return str(part.get("text", ""))
		return str(part)
