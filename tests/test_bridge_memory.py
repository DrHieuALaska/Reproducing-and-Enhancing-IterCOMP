import json
from pathlib import Path
import unittest

from itercomp.backends.mock import MockBackend
from itercomp.config import load_config
from itercomp.controller import parse_judgment
from itercomp.embedding import MockEncoder
from itercomp.pipeline import CompressionPipeline, ReaderPipeline, remember_bridge
from itercomp.prompt_builder import load_prompts
from itercomp.schemas import EvidenceSegment, InputSample, Paragraph


ROOT = Path(__file__).resolve().parents[1]
QUESTION = "Where was the father of the author of Book X born?"
FIRST_QUERY = "Who was Alice's father?"
SECOND_QUERY = "Where was Bob born?"
SAMPLE = InputSample("bridge-test", QUESTION, (
    Paragraph(0, "Book X", "Alice wrote Book X."),
    Paragraph(1, "Alice biography", "Her father was Bob."),
    Paragraph(2, "Bob biography", "He was born in Paris."),
))


def bridge_pipeline(decisions):
    config = load_config(ROOT / "configs/itercomp_stall_stop_bridge_memory.yaml", {
        "embedding": {"device": "cpu", "mock_representations": {
            text: {"dense": vector} for text, vector in (
                (QUESTION, [1, 0, 0]), (FIRST_QUERY, [0, 1, 0]), (SECOND_QUERY, [0, 0, 1]),
                ("Book X: Alice wrote Book X.", [1, 0, 0]),
                ("Alice biography: Her father was Bob.", [0, 1, 0]),
                ("Bob biography: He was born in Paris.", [0, 0, 1]),
            )}},
        "controller": {"device": "cpu"},
        "reader": {"device": "cpu"},
    })
    backend = MockBackend([json.dumps(d) for d in decisions])
    pipeline = CompressionPipeline(config, load_prompts(config), MockEncoder(config.embedding), backend)
    return pipeline, backend


class BridgeMemoryTests(unittest.TestCase):
    def test_carries_both_bridges_to_later_prompt_and_resets_for_next_question(self):
        pipeline, backend = bridge_pipeline([
            {"answer": "unanswerable", "bridge_entity": "Alice", "follow_up_question": FIRST_QUERY},
            {"answer": "unanswerable", "bridge_entity": "Bob", "follow_up_question": SECOND_QUERY},
            {"answer": "answerable", "bridge_entity": None, "follow_up_question": None},
        ])
        output = pipeline.compress(SAMPLE)
        self.assertIsNone(output["error"])
        self.assertEqual(output["stop_reason"], "answerable")
        self.assertEqual(output["controller_llm_calls"], 3)
        prompts = [messages[0]["content"] for messages in backend.messages]
        self.assertEqual([json.loads(prompt.split("Known bridges:\n")[1]) for prompt in prompts],
                         [step["known_bridges"] for step in output["iteration_trace"]])
        self.assertTrue(prompts[0].endswith("[]\n"))
        self.assertIn("[p0_s0] Book X: Alice wrote Book X.", prompts[2])
        self.assertEqual([bridge["entity"] for bridge in output["iteration_trace"][2]["known_bridges"]],
                         ["Alice", "Bob"])
        self.assertEqual(output["iteration_trace"][2]["known_bridges"][1]["source_sentence_id"], "p1_s0")
        reader_backend = MockBackend(["Paris"])
        prediction = ReaderPipeline(pipeline.config, load_prompts(pipeline.config), reader_backend).read(output)
        self.assertEqual(prediction["predicted_answer"], "Paris")
        reader_prompt = reader_backend.messages[0][0]["content"]
        self.assertIn("Bob biography: He was born in Paris.", reader_prompt)
        self.assertNotIn("[p0_s0]", reader_prompt)
        self.assertNotIn("Known bridges:", reader_prompt)
        self.assertEqual(pipeline.compress(SAMPLE)["iteration_trace"][0]["known_bridges"], [])

    def test_stall_skips_next_call_even_after_a_bridge_is_added(self):
        pipeline, _ = bridge_pipeline([
            {"answer": "unanswerable", "bridge_entity": "Alice", "follow_up_question": QUESTION},
        ])
        output = pipeline.compress(SAMPLE)
        self.assertEqual(output["stop_reason"], "no_progress")
        self.assertEqual(output["controller_llm_calls"], 1)
        self.assertEqual(output["iteration_trace"][0]["bridge_update"]["outcome"], "added")

    def test_ambiguous_source_and_missing_bridge_field(self):
        pipeline, _ = bridge_pipeline([])
        memory = []
        segments = [EvidenceSegment("p0_s0", 0, 0, "Alice wrote Book X.", ""),
                    EvidenceSegment("p1_s0", 1, 0, "Alice attended the meeting.", "")]
        self.assertEqual(remember_bridge(memory, "Alice", segments, pipeline.config.context)["outcome"],
                         "ambiguous_source")
        self.assertEqual(remember_bridge(memory, "Carol", segments, pipeline.config.context)["outcome"],
                         "no_matching_sentence")
        self.assertEqual(memory, [])
        decision = parse_judgment('{"answer":"unanswerable","follow_up_question":"Who was the author?"}',
                                  with_bridge=True)
        self.assertEqual(decision.follow_up_question, "Who was the author?")
        self.assertIsNone(decision.bridge_entity)
        self.assertEqual(decision.format_warnings, ("missing_bridge_entity",))
