import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from langchain_core.messages import AIMessage

from doc_helper.dialog import DialogError
from evaluation.run_eval import Case, evaluate, load_cases, summarize


class EvaluationTest(unittest.TestCase):
    def test_validate_questions_before_run(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "questions.json"
            valid = {"question": " Когда? ", "expected_answer": "Завтра"}
            path.write_text(json.dumps([valid]), encoding="utf-8-sig")
            self.assertEqual(load_cases(path)[0].question, "Когда?")
            for data in ([], {}, [valid, {}], [dict(valid, expected_answer="  ")]):
                with self.subTest(data=data), self.assertRaises(ValueError):
                    path.write_text(json.dumps(data), encoding="utf-8")
                    load_cases(path)

    @patch("builtins.print")
    def test_scoring_and_response_times(self, _print):
        cases = [Case(question=str(i), expected_answer="Эталон") for i in range(4)]
        dialog, judge = Mock(), Mock()
        dialog.ask.side_effect = [
            {"answer": "А"}, DialogError("Сбой"), {"answer": "Б"}, {"answer": "В"}
        ]
        judge.invoke.side_effect = [
            AIMessage(content='{"score": 100, "reason": "Верно"}'),
            AIMessage(content='{"score": 101, "reason": "Ошибка"}'),
            AIMessage(content='```json\n{"score": 50, "reason": "Частично"}\n```'),
        ]
        with patch("evaluation.run_eval.perf_counter", side_effect=[0, 1, 10, 20, 25, 30, 33]):
            rows = evaluate(cases, dialog, judge)
        self.assertEqual([r["score"] for r in rows], [100, 0, None, 50])
        self.assertEqual(summarize(rows), {
            "questions": 4, "answers": 3, "grading_errors": 1,
            "score": 50, "average_seconds": 3, "max_seconds": 5,
        })
        self.assertEqual([call.args for call in dialog.ask.call_args_list], [(str(i),) for i in range(4)])
        self.assertEqual(judge.invoke.call_count, 3)
        payload = json.loads(judge.invoke.call_args.args[0][-1][1])
        self.assertEqual(payload, {"question": "3", "expected_answer": "Эталон", "answer": "В"})

    @patch("builtins.print")
    def test_no_answers_or_no_grades(self, _print):
        cases = [Case(question="Где?", expected_answer="Там")]
        dialog, judge = Mock(), Mock()
        dialog.ask.return_value = {"answer": " "}
        stats = summarize(evaluate(cases, dialog, judge))
        judge.invoke.assert_not_called()
        self.assertEqual(stats["score"], 0)
        self.assertIsNone(stats["average_seconds"])
        self.assertIsNone(stats["max_seconds"])

        dialog.ask.return_value = {"answer": "Там"}
        judge.invoke.side_effect = TimeoutError("sensitive request data")
        rows = evaluate(cases, dialog, judge)
        self.assertNotIn("sensitive", rows[0]["error"])
        self.assertIsNone(summarize(rows)["score"])
