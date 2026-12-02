"""Plot regressions at the active notebook entry points, without parsing."""

import importlib.util
import unittest
from unittest.mock import patch

AVAILABLE = all(importlib.util.find_spec(name) for name in ('matplotlib', 'numpy', 'pandas', 'ipywidgets', 'scipy'))
if AVAILABLE:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from notebooks.constraint_report import plots


@unittest.skipUnless(AVAILABLE, 'Install requirements/notebooks.txt for notebook plot checks.')
class PlotTests(unittest.TestCase):
    def tearDown(self):
        plt.close('all')

    def test_control_success_keeps_lengths_separate(self):
        rows = [
            {'generation': 'run', 'family': 'Overall', 'target_sentences': length,
             'lemma_count': lemmas, 'feature_count': features,
             'success_pct': rate, 'low': rate - 5, 'high': rate + 5}
            for length, rates in ((10, (80, 70, 60, 30)), (20, (75, 65, 50, 25)))
            for (lemmas, features), rate in zip(((0, 0), (1, 0), (0, 1), (1, 1)), rates)
        ]
        rows.extend(dict(r, generation='other', success_pct=0) for r in rows[:8])
        fig = plots.control_success_lines(rows, generation='run')
        self.assertEqual(len(fig.axes), 2)
        for ax, length, rates in zip(fig.axes, (10, 20), ((80, 70), (75, 65))):
            with self.subTest(length=length):
                self.assertIn(f'{length} requested sentences', ax.get_title())
                self.assertEqual(list(ax.containers[0].lines[0].get_ydata()), list(rates))
                self.assertEqual(len(ax.containers), 2)

    def test_correlation_plot_uses_only_valid_texts_in_selected_stratum(self):
        rows = [
            {'generation': 'run', 'lemma_count': lemmas, 'feature_count': 1,
             'target_sentences': 10, 'linguistic': {'NOUN': value}}
            for lemmas, value in ((0, .1), (0, .2), (1, .3), (1, .4), (1, None))
        ]
        rows += [dict(rows[0], feature_count=0, linguistic={'NOUN': 100}),
                 dict(rows[0], generation='other', linguistic={'NOUN': 100})]
        for feature, coefficient, sample_size in (('NOUN', '+0.894', 4), ('MATTR', 'undefined', 0)):
            with self.subTest(feature=feature):
                fig = plots.correlation_plot(rows, feature=feature, predictor='lemma_count',
                    fixed={'feature_count': 1, 'target_sentences': 10}, generation='run')
                self.assertEqual(len(fig.axes), 1)
                self.assertIn(coefficient, fig.axes[0].get_title())
                self.assertIn(f'n = {sample_size}', fig.axes[0].get_title())
                if feature == 'NOUN':
                    self.assertIn('% of all tokens', fig.axes[0].get_ylabel())

    def test_widget_replaces_output_without_inline_duplicate(self):
        rows = [{'generation': 'run', 'lemma_count': n, 'feature_count': 0, 'target_sentences': 10}
                for n in (0, 1)]
        selectors = plots.relationship_controls(rows)
        self.assertTrue(selectors['lemma_count'].disabled)
        selectors['varying'].value = 'feature_count'
        self.assertFalse(selectors['lemma_count'].disabled)
        self.assertTrue(selectors['feature_count'].disabled)

        def draw(**values):
            fig, ax = plt.subplots()
            ax.plot([0, values['lemma_count']])
            plots.show_figure(fig)

        with patch('IPython.display.display') as outside_display:
            panel = plots.interactive_panel(draw, selectors)
            self.addCleanup(panel.close)
            output = panel.children[1]
            self.assertEqual(len(output.outputs), 1)
            selectors['lemma_count'].value = 1
            self.assertEqual(len(output.outputs), 1)
            outside_display.assert_not_called()
        self.assertEqual(plt.get_fignums(), [])


if __name__ == '__main__':
    unittest.main()
