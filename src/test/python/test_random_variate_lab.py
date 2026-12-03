import importlib.util
import pathlib
import sys
import unittest

import numpy as np
from matplotlib.figure import Figure


path = pathlib.Path(__file__).resolve().parents[2] / "random_variate_lab.py"
spec = importlib.util.spec_from_file_location("random_variate_lab", path)
lab = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = lab
spec.loader.exec_module(lab)


class DistributionTest(unittest.TestCase):
    def test_available_methods_and_moments_follow_distribution_parameters(self):
        normal = lab.build_distribution("Normal", {"Mean": 4, "Std dev": 2})
        self.assertIn("Box-Muller", lab.available_methods(normal))
        self.assertAlmostEqual(lab.theoretical_moments(normal)[0], 4)

        bounded_beta = lab.build_distribution("Beta", {"Alpha": 2, "Beta": 3})
        self.assertIn("Acceptance-rejection", lab.available_methods(bounded_beta))
        unbounded_beta = lab.build_distribution("Beta", {"Alpha": 0.5, "Beta": 3})
        self.assertNotIn("Acceptance-rejection", lab.available_methods(unbounded_beta))

    def test_formula_reference_covers_all_distributions_and_current_values(self):
        self.assertEqual(set(lab.FORMULAS), set(lab.DISTRIBUTIONS))
        normal = lab.build_distribution("Normal", {"Mean": 4, "Std dev": 2})
        reference = lab.distribution_reference(normal)
        self.assertIn("f(x)", reference)
        self.assertIn("μ=4, σ=2", reference)

    def test_consecutive_generation_seeds_produce_fresh_samples(self):
        distribution = lab.build_distribution("Weibull", {"Shape": 2, "Scale": 1})
        first, _ = lab.sample_variates(distribution, "Automatic", 500, 42)
        next_run, _ = lab.sample_variates(distribution, "Automatic", 500, 43)
        self.assertFalse(np.array_equal(first, next_run))

    def test_rejection_envelopes_cover_exact_continuous_maxima(self):
        beta = lab.build_distribution("Beta", {"Alpha": 20, "Beta": 30})
        mode = 19 / 48
        self.assertGreaterEqual(
            lab._rejection_envelope(beta), float(beta.pdf(mode))
        )

        triangular = lab.build_distribution(
            "Triangular", {"Low": -2, "Mode": -2, "High": 4}
        )
        reference = lab.distribution_reference(triangular)
        self.assertIn("2(b−x)/(b−a)²", reference)
        self.assertGreaterEqual(
            lab._rejection_envelope(triangular),
            float(np.max(triangular.pdf(np.linspace(-2, 4, 1001)))),
        )

    def test_discrete_rejection_uses_uniform_proposal_efficiently(self):
        distribution = lab.build_distribution(
            "Binomial", {"Trials": 10000, "Probability": 0.5}
        )
        samples, method = lab.sample_variates(
            distribution, "Acceptance-rejection", 100, 91
        )
        self.assertEqual(method, "Acceptance-rejection")
        self.assertAlmostEqual(float(np.mean(samples)), 5000, delta=25)

    def test_zero_trial_binomial_is_a_valid_degenerate_distribution(self):
        distribution = lab.build_distribution(
            "Binomial", {"Trials": 0, "Probability": 0.5}
        )
        samples, _ = lab.sample_variates(distribution, "Inverse transform", 20, 3)
        self.assertTrue(np.all(samples == 0))

    def test_redrawing_replaces_previous_distribution_plots(self):
        class CanvasStub:
            def draw_idle(self):
                pass

        app = lab.RandomVariateLab.__new__(lab.RandomVariateLab)
        app.figure = Figure(constrained_layout=True)
        app.pdf_axis, app.cdf_axis = app.figure.subplots(2, 1)
        app.canvas = CanvasStub()

        first = lab.build_distribution("Beta", {"Alpha": 2, "Beta": 2})
        samples, _ = lab.sample_variates(first, "Inverse transform", 500, 1)
        app._plot(first, samples, "Inverse transform")
        previous_axes = tuple(app.figure.axes)

        second = lab.build_distribution("Normal", {"Mean": 3, "Std dev": 2})
        samples, _ = lab.sample_variates(second, "Box-Muller", 500, 2)
        app._plot(second, samples, "Box-Muller")

        self.assertEqual(len(app.figure.axes), 2)
        self.assertTrue(all(axis not in app.figure.axes for axis in previous_axes))
        self.assertEqual(len(app.pdf_axis.get_legend().get_texts()), 2)
        self.assertEqual(len(app.cdf_axis.get_legend().get_texts()), 2)
        self.assertEqual(app.figure._suptitle.get_text(), "Normal  //  Box-Muller")

    def test_continuous_plot_preserves_untruncated_sample_mass(self):
        class CanvasStub:
            def draw_idle(self):
                pass

        distribution = lab.build_distribution("Normal", {"Mean": 0, "Std dev": 1})
        samples, _ = lab.sample_variates(distribution, "Inverse transform", 10_000, 55)
        app = lab.RandomVariateLab.__new__(lab.RandomVariateLab)
        app.figure = Figure(constrained_layout=True)
        app.pdf_axis, app.cdf_axis = app.figure.subplots(2, 1)
        app.canvas = CanvasStub()
        app._plot(distribution, samples, "Inverse transform")

        low, high = distribution.ppf([0.001, 0.999])
        visible_fraction = np.mean((samples >= low) & (samples <= high))
        plotted_mass = sum(patch.get_height() * patch.get_width()
                           for patch in app.pdf_axis.patches)
        self.assertAlmostEqual(plotted_mass, float(visible_fraction), places=12)
        np.testing.assert_allclose(app.cdf_axis.lines[1].get_xdata(),
                                   np.linspace(low, high, 500))

    def test_monte_carlo_plot_shows_running_mean_and_theoretical_target(self):
        class CanvasStub:
            def draw_idle(self):
                pass

        app = lab.RandomVariateLab.__new__(lab.RandomVariateLab)
        app.monte_carlo_figure = Figure(constrained_layout=True)
        app.monte_carlo_canvas = CanvasStub()
        distribution = lab.build_distribution("Normal", {"Mean": 3, "Std dev": 1})
        samples = np.asarray([1, 3, 5, 3])

        app._plot_monte_carlo(distribution, samples, theoretical_mean=3)

        np.testing.assert_allclose(
            app.monte_carlo_axis.lines[0].get_ydata(), [1, 2, 3, 3]
        )
        self.assertEqual(
            app.monte_carlo_axis.lines[1].get_label(),
            "Theoretical mean = 3",
        )
        self.assertEqual(
            app.monte_carlo_figure._suptitle.get_text(),
            "Normal  //  MONTE CARLO",
        )

    def test_monte_carlo_plot_handles_undefined_theoretical_mean(self):
        class CanvasStub:
            def draw_idle(self):
                pass

        app = lab.RandomVariateLab.__new__(lab.RandomVariateLab)
        app.monte_carlo_figure = Figure(constrained_layout=True)
        app.monte_carlo_canvas = CanvasStub()
        distribution = lab.build_distribution(
            "Student's t", {"Degrees of freedom": 0.5}
        )

        app._plot_monte_carlo(
            distribution, np.asarray([1.0, -2.0, 0.5]), theoretical_mean=np.nan
        )

        self.assertEqual(len(app.monte_carlo_axis.lines), 1)
        self.assertIn("undefined or not finite", app.monte_carlo_axis.texts[0].get_text())

    def test_every_default_distribution_generates_finite_samples(self):
        for name, (_, parameter_specs) in lab.DISTRIBUTIONS.items():
            with self.subTest(distribution=name):
                parameters = dict(parameter_specs)
                distribution = lab.build_distribution(name, parameters)
                samples, _ = lab.sample_variates(distribution, "Automatic", 64, 123)
                self.assertEqual(samples.size, 64)
                self.assertTrue(np.isfinite(samples).all())

    def test_inverse_transform_matches_uniform_parameters(self):
        distribution = lab.build_distribution("Uniform", {"Low": -2, "High": 4})
        samples, method = lab.sample_variates(distribution, "Inverse transform", 20_000, 7)
        self.assertEqual(method, "Inverse transform")
        self.assertAlmostEqual(float(np.mean(samples)), 1, delta=0.08)
        self.assertGreaterEqual(float(samples.min()), -2)
        self.assertLess(float(samples.max()), 4)

    def test_specialized_generators_have_expected_moments(self):
        normal = lab.build_distribution("Normal", {"Mean": 3, "Std dev": 2})
        samples, _ = lab.sample_variates(normal, "Box-Muller", 12_000, 2)
        self.assertAlmostEqual(float(np.mean(samples)), 3, delta=0.08)
        self.assertAlmostEqual(float(np.std(samples)), 2, delta=0.08)

        gamma = lab.build_distribution("Gamma", {"Shape": 3, "Scale": 2})
        samples, _ = lab.sample_variates(gamma, "Marsaglia-Tsang", 12_000, 2)
        self.assertAlmostEqual(float(np.mean(samples)), 6, delta=0.15)

    def test_composition_matches_mixture_weights(self):
        mixture = lab.build_distribution(
            "Normal mixture",
            {"Weight 1": 0.8, "Mean 1": -3, "Std dev 1": 0.5,
             "Mean 2": 3, "Std dev 2": 0.5},
        )
        samples, method = lab.sample_variates(mixture, "Automatic", 15_000, 10)
        self.assertEqual(method, "Composition (mixture)")
        self.assertAlmostEqual(float(np.mean(samples < 0)), 0.8, delta=0.015)
        self.assertAlmostEqual(float(mixture.cdf(0)), 0.8, places=6)

    def test_mixture_inverse_transform_expands_to_extreme_quantiles(self):
        mixture = lab.build_distribution(
            "Normal mixture",
            {"Weight 1": 0.5, "Mean 1": -2, "Std dev 1": 0.7,
             "Mean 2": 2, "Std dev 2": 0.7},
        )
        probability = 1e-100
        quantile = mixture.ppf(np.asarray([probability]))[0]
        self.assertAlmostEqual(float(mixture.cdf(quantile)) / probability, 1, delta=0.02)

    def test_special_gamma_generator_boosts_shapes_below_one(self):
        gamma = lab.build_distribution("Gamma", {"Shape": 0.4, "Scale": 2})
        samples, _ = lab.sample_variates(gamma, "Marsaglia-Tsang", 20_000, 31)
        self.assertAlmostEqual(float(np.mean(samples)), 0.8, delta=0.04)

    def test_acceptance_rejection_for_bounded_beta(self):
        beta = lab.build_distribution("Beta", {"Alpha": 2, "Beta": 3})
        samples, _ = lab.sample_variates(beta, "Acceptance-rejection", 6000, 19)
        self.assertAlmostEqual(float(np.mean(samples)), 0.4, delta=0.025)
        self.assertTrue(np.all((samples >= 0) & (samples <= 1)))

    def test_method_and_parameter_constraints_are_reported(self):
        normal = lab.build_distribution("Normal", {"Mean": 0, "Std dev": 1})
        with self.assertRaisesRegex(ValueError, "available for Gamma"):
            lab.sample_variates(normal, "Marsaglia-Tsang", 10, 1)
        with self.assertRaisesRegex(ValueError, "greater than zero"):
            lab.build_distribution("Normal", {"Mean": 0, "Std dev": 0})


if __name__ == "__main__":
    unittest.main()
