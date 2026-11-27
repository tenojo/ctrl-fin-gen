"""Occurrence allocations are generic, reproducible, and independent of models."""

import unittest

from ctrl_fin_gen.stratification import (
    Stratification, random_selection, stratification_report, stratify, validate_selection,
)


class StratificationTests(unittest.TestCase):
    def test_pilot_allocations_balance_39_items_and_preserve_source(self):
        source = [f'item_{index}' for index in range(39)]
        original = source.copy()
        for size, expected in [(1, {25, 26}), (3, {76, 77}), (5, {128, 129})]:
            with self.subTest(size=size):
                plan = stratify(source, size)
                self.assertEqual(set(plan.targets.values()), expected)
                self.assertEqual(sum(plan.targets.values()), 1000 * size)
                self.assertEqual(plan, stratify(source, size, seed=0))
                self.assertNotEqual(plan.targets, stratify(source, size, seed=1).targets)
        self.assertEqual(source, original)

    def test_explicit_targets_and_reusable_plans(self):
        source = {'PronType=Rel': 4, 'SCONJ': 2, 'Case=Ine': 2}
        plan = stratify(source, 2, 4)
        self.assertEqual(plan.targets, source)
        self.assertEqual(stratify(plan, 2, 4), plan)
        source['SCONJ'] = 0
        self.assertEqual(plan.targets['SCONJ'], 2)
        with self.assertRaisesRegex(ValueError, 'different'):
            stratify(plan, 1, 4)

    def test_invalid_allocations_fail_before_any_selection(self):
        cases = [
            ([], 1, 1000), (['a', 'a'], 1, 10), ('single string', 1, 10),
            (['a'], True, 10), (['a'], 1, False), (['a'], 1, 0),
            ({'a': 11}, 1, 10), ({'a': 9}, 1, 10), ({'a': True}, 1, 1),
            ({'a': -1, 'b': 11}, 1, 10), (['a', ' b'], 1, 10),
        ]
        for source, size, number in cases:
            with self.subTest(source=source, size=size, number=number), self.assertRaises(ValueError):
                stratify(source, size, number)

    def test_zero_feature_generation_remains_a_real_condition(self):
        plan = stratify([], 0, 3)
        self.assertEqual(plan.targets, {})
        report = stratification_report(plan, [[], [], []])
        self.assertTrue(report['complete'])
        self.assertTrue(report['within_tolerance'])
        self.assertEqual(report['completed_generations'], 3)

    def test_report_rounds_tolerance_up_and_reports_both_directions(self):
        plan = Stratification(1000, 1, {'a': 200, 'b': 800})
        selections = [['a']] * 211 + [['b']] * 789
        report = stratification_report(plan, selections)
        self.assertTrue(report['complete'])
        self.assertFalse(report['within_tolerance'])
        self.assertEqual(report['items']['a']['difference'], 11)
        self.assertEqual(report['items']['a']['allowed_deviation'], 10)
        self.assertEqual(report['items']['b']['difference'], -11)
        self.assertTrue(report['items']['b']['within_tolerance'])
        small = stratification_report(stratify(['a', 'b'], 1, 3), [])
        self.assertFalse(small['complete'])
        self.assertEqual(small['items']['a']['allowed_deviation'], 1)
        rounded = stratification_report(Stratification(26, 1, {'a': 26}), [])
        self.assertEqual(rounded['items']['a']['allowed_deviation'], 2)

    def test_invalid_choices_are_not_normalized_into_valid_choices(self):
        plan = stratify(['a', 'b', 'c'], 2, 3)
        for selection in [['a'], ['a', 'a'], ['a', 'unknown']]:
            with self.subTest(selection=selection), self.assertRaises(ValueError):
                validate_selection(plan, selection)

    def test_random_draws_meet_exact_marginals_without_allocation_dead_ends(self):
        plans = [stratify(['a', 'b', 'c', 'd', 'e'], 3, 50),
                 stratify({'a': 4, 'b': 2, 'c': 2}, 2, 4),
                 stratify([], 0, 3)]
        for plan in plans:
            with self.subTest(plan=plan):
                selections = []
                for _ in range(plan.number_of_generations):
                    selections.append(random_selection(plan, selections, seed=7))
                report = stratification_report(plan, selections)
                self.assertTrue(report['complete'])
                self.assertTrue(all(item['difference'] == 0 for item in report['items'].values()))

    def test_random_choices_are_reproducible_from_accepted_prefix_and_seed(self):
        plan = stratify(['a', 'b', 'c', 'd', 'e'], 2, 20)
        prefix = [random_selection(plan, [], seed=9)]
        expected = random_selection(plan, prefix, seed=9)
        self.assertEqual(random_selection(plan, prefix, seed=9), expected)
        self.assertEqual(len(set(expected)), 2)
        with self.assertRaises(ValueError):
            random_selection(stratify(['a'], 1, 1), [['a']])
