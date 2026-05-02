from __future__ import annotations

import json
import re
from typing import Type, TypeVar

from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


class JSONStructurer:
	def structure(self, raw_text: str, schema_class: Type[T]) -> T:
		json_text = self._extract_json(raw_text)
		try:
			data = json.loads(json_text)
		except json.JSONDecodeError as exc:
			raise ValueError(f"Failed to parse JSON: {exc}") from exc

		try:
			return schema_class.model_validate(data)
		except Exception as exc:
			raise ValueError(f"Failed to validate JSON against {schema_class.__name__}") from exc

	def _extract_json(self, raw_text: str) -> str:
		if not raw_text:
			raise ValueError("Empty response")

		code_block_match = re.search(r"```json\s*(.*?)```", raw_text, re.DOTALL | re.IGNORECASE)
		if not code_block_match:
			code_block_match = re.search(r"```\s*(.*?)```", raw_text, re.DOTALL)

		candidate = code_block_match.group(1) if code_block_match else raw_text
		candidate = candidate.strip()

		json_start = min(
			[i for i in (candidate.find("{"), candidate.find("[")) if i != -1],
			default=-1,
		)
		json_end = max(candidate.rfind("}"), candidate.rfind("]"))
		if json_start != -1 and json_end != -1 and json_end > json_start:
			candidate = candidate[json_start : json_end + 1]

		return candidate
