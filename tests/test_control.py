import unittest
from blackboard.control import Controller, score
from blackboard.model import Action


class ControlTests(unittest.TestCase):
    def setUp(self):
        self.c = Controller()

    def test_later_cue(self):
        self.c.observe(0, "pair", .57)
        self.c.observe(0, "pear", .43)
        self.assertEqual(self.c.run(3)[0], "exhausted")
        words = self.c.board.level("word")
        self.assertEqual(max(words, key=lambda h: h.confidence).key[2], "pair")
        self.c.observe(1, "tree", .96)
        reason, result = self.c.run(10)
        self.assertEqual(reason, "goal")
        self.assertEqual(result.key[2], "pear tree")
        self.assertEqual(len(self.c.board.level("phrase")), 2)
        self.assertAlmostEqual(result.confidence, 1 - (1 - .43 * .96) * .05)

    def test_focus_shift(self):
        self.c.observe(0, "x", .55)
        self.c.observe(1, "y", .94)
        self.assertEqual(self.c.ranked()[0].output[2], "y")
        self.c.observe(0, "z", .45)
        self.assertEqual(self.c.ranked()[0].output[2], "x")
        self.assertEqual(self.c.focus, (0, 1))

    def test_stale_activation(self):
        self.c.observe(0, "x", .9)
        stale = self.c.ranked()[0]
        self.c.observe(0, "x", .4)
        self.assertFalse(stale.enabled(self.c.board))
        with self.assertRaises(ValueError):
            stale.apply(self.c.board)
        self.assertEqual(len(self.c.ranked()), 1)
        self.assertEqual(self.c.step().confidence, .4)

    def test_transitive_invalidation(self):
        self.c.observe(0, "pear", .4)
        self.c.observe(1, "tree", .95)
        old = self.c.run(10)[1]
        self.c.observe(0, "pear", .6)
        self.assertFalse(self.c.board.current(old))
        self.assertEqual(self.c.board.level("phrase"), [])
        self.assertGreater(self.c.run(10)[1].version, old.version)

    def test_deduplication(self):
        event = self.c.observe(0, "a", .5)
        self.c.trigger(event)
        self.assertEqual(len(self.c.pending), 1)
        self.c.step()
        self.c.trigger(event)
        self.assertFalse(self.c.pending)

    def test_tie_and_budget(self):
        self.c.observe(0, "b", .5)
        self.c.observe(0, "a", .5)
        self.assertEqual(self.c.run(0)[0], "budget")
        self.assertEqual(self.c.run(1)[0], "budget")
        self.assertEqual(self.c.trace[0][1].key[2], "a")
        self.assertEqual(self.c.run(1)[0], "exhausted")
        self.assertEqual(len(self.c.trace), 2)

    def test_half_open_spans_and_cost(self):
        output = ("phrase", (1, 3), "plane ticket")
        a = Action("compose", output, .6, 3, ())
        self.assertAlmostEqual(score(a, (0, 1)), .4)
        self.assertAlmostEqual(score(a, (1, 2)), .8)
        with self.assertRaises(ValueError):
            Action("compose", output, .6, 0, ())
