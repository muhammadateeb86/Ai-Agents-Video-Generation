from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from agents.edit_agent.executor import EditExecutor
from agents.edit_agent.intent_classifier import classify
from state_manager.state_manager import StateManager
from state_manager.storage import PROJECT_ROOT, read_json


def run(query: str) -> dict[str, Any]:
    """Classify and execute a natural-language edit command."""
    story = read_json(PROJECT_ROOT / "data" / "outputs" / "story_output.json", {})
    intent = classify(query, story)
    if intent.intent == "history":
        return {
            "status": "success",
            "intent": intent.model_dump(),
            "history": StateManager().history(),
        }

    result = EditExecutor().execute(intent)
    return result.model_dump()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Phase 5 Intelligent Edit & Undo agent.")
    parser.add_argument("query", nargs="*", help="Free-text edit command.")
    parser.add_argument("--json", action="store_true", help="Print raw JSON result.")
    args = parser.parse_args(argv)

    query = " ".join(args.query).strip()
    if not query:
        query = input("Edit request: ").strip()
    if not query:
        print("Edit request is required.")
        return 2

    result = run(query)
    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0

    print("\n=== Phase 5 Edit Agent ===")
    print(f"Status : {result.get('status')}")
    intent = result.get("intent", {})
    print(f"Intent : {intent.get('intent')} ({intent.get('target')})")
    if result.get("version"):
        print(f"Snapshot: v{result['version']}")
    print(f"Message: {result.get('message', 'Loaded history.')}")
    changed = result.get("changed_files", [])
    if changed:
        print("Changed files:")
        for path in changed[:12]:
            print(f"  - {path}")
        if len(changed) > 12:
            print(f"  ... {len(changed) - 12} more")
    if result.get("history") is not None:
        print("History:")
        for entry in result["history"]:
            print(f"  v{entry.get('version')}: {entry.get('reason')} @ {entry.get('created_at')}")
    if result.get("errors"):
        print("Errors:")
        for error in result["errors"]:
            print(f"  - {error}")
    return 0 if result.get("status") != "failed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
