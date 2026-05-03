from __future__ import annotations

from abc import ABC, abstractmethod


class BaseTool(ABC):
	@abstractmethod
	def run(self, *args, **kwargs):
		raise NotImplementedError
