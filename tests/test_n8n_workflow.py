from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

WORKFLOW_PATH = Path(__file__).resolve().parents[1] / "workflows" / "n8n_inspection_workflow.json"


class N8nWorkflowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.workflow = json.loads(WORKFLOW_PATH.read_text(encoding="utf-8"))
        cls.nodes = {node["name"]: node for node in cls.workflow["nodes"]}

    def targets(self, node_name: str, index: int = 0) -> list[str]:
        branches = self.workflow["connections"].get(node_name, {}).get("main", [])
        if index >= len(branches):
            return []
        return [item["node"] for item in branches[index]]

    def assert_path(self, names: list[str]) -> None:
        for source, target in zip(names, names[1:]):
            self.assertIn(target, self.targets(source), f"{source} -> {target}")

    def test_manual_triggers_are_preserved(self) -> None:
        self.assertEqual(self.nodes["Vision Trigger"]["type"], "n8n-nodes-base.manualTrigger")
        self.assertEqual(self.nodes["RFQ Trigger"]["type"], "n8n-nodes-base.manualTrigger")
        self.assert_path(["Vision Trigger", "Read Sample Image", "Call Vision API", "Format Vision Result"])
        self.assert_path(["RFQ Trigger", "Read Sample RFQ", "Call RFQ API", "Format RFQ Result"])

    def test_vision_webhook_success_and_error_branches(self) -> None:
        webhook = self.nodes["Vision Webhook"]
        self.assertEqual(webhook["type"], "n8n-nodes-base.webhook")
        self.assertEqual(webhook["parameters"]["path"], "industrial-ai/vision")
        self.assert_path(
            [
                "Vision Webhook",
                "Read Webhook Image",
                "Call Webhook Vision API",
                "Format Webhook Vision Result",
                "Respond Webhook Vision Success",
            ]
        )
        self.assertIn("Format Webhook Vision Error", self.targets("Call Webhook Vision API", index=1))
        self.assert_path(["Format Webhook Vision Error", "Respond Webhook Vision Error"])
        self.assertEqual(self.nodes["Call Webhook Vision API"]["onError"], "continueErrorOutput")
        self.assertEqual(self.nodes["Respond Webhook Vision Error"]["type"], "n8n-nodes-base.respondToWebhook")

    def test_rfq_webhook_success_and_error_branches(self) -> None:
        webhook = self.nodes["RFQ Webhook"]
        self.assertEqual(webhook["type"], "n8n-nodes-base.webhook")
        self.assertEqual(webhook["parameters"]["path"], "industrial-ai/rfq")
        self.assert_path(
            [
                "RFQ Webhook",
                "Read Webhook RFQ",
                "Call Webhook RFQ API",
                "Format Webhook RFQ Result",
                "Respond Webhook RFQ Success",
            ]
        )
        self.assertIn("Format Webhook RFQ Error", self.targets("Call Webhook RFQ API", index=1))
        self.assert_path(["Format Webhook RFQ Error", "Respond Webhook RFQ Error"])
        self.assertEqual(self.nodes["Call Webhook RFQ API"]["onError"], "continueErrorOutput")
        self.assertEqual(self.nodes["Respond Webhook RFQ Error"]["type"], "n8n-nodes-base.respondToWebhook")

    def test_machine_specific_paths_are_not_embedded(self) -> None:
        text = WORKFLOW_PATH.read_text(encoding="utf-8")
        self.assertNotIn("/home/abdur", text)
        self.assertIn("INDUSTRIAL_AI_PROJECT_ROOT", text)
        self.assertIn("INDUSTRIAL_AI_API_URL", text)
        for name in ("Call Vision API", "Call RFQ API", "Call Webhook Vision API", "Call Webhook RFQ API"):
            self.assertIn("$env.INDUSTRIAL_AI_API_URL", self.nodes[name]["parameters"]["url"])


if __name__ == "__main__":
    unittest.main()
