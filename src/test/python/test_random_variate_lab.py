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

    def test_survey_continuous_distributions_and_generators(self):
        inverse_gaussian = lab.build_distribution(
            "Inverse Gaussian (Wald)", {"Mean": 2, "Shape": 4}
        )
        self.assertIn("Special transformation", lab.available_methods(inverse_gaussian))
        samples, method = lab.sample_variates(
            inverse_gaussian, "Automatic", 30_000, 32
        )
        self.assertEqual(method, "Special transformation")
        self.assertAlmostEqual(float(np.mean(samples)), 2, delta=0.04)
        self.assertAlmostEqual(float(np.var(samples)), 2, delta=0.12)

        generalized_normal = lab.build_distribution(
            "Exponential power (generalized normal)",
            {"Shape": 2, "Location": 3, "Scale": 2},
        )
        samples, _ = lab.sample_variates(generalized_normal, "Automatic", 30_000, 33)
        self.assertAlmostEqual(float(np.mean(samples)), 3, delta=0.04)
        self.assertAlmostEqual(float(np.std(samples)), 2 / np.sqrt(2), delta=0.04)

        circular = lab.build_distribution(
            "von Mises", {"Mean direction (radians)": 0.5, "Concentration": 2}
        )
        samples, _ = lab.sample_variates(circular, "Automatic", 1000, 34)
        self.assertTrue(np.all(np.isfinite(samples)))
        self.assertIn("Special transformation", lab.available_methods(circular))

        stable = lab.build_distribution(
            "Stable", {"Alpha": 1.5, "Beta": 0, "Location": 1, "Scale": 2}
        )
        samples, _ = lab.sample_variates(stable, "Automatic", 1000, 35)
        self.assertTrue(np.all(np.isfinite(samples)))
        self.assertTrue(np.isinf(lab.theoretical_moments(stable)[1]))

    def test_remaining_pearson_types_sample_and_match_theoretical_moments(self):
        cases = (
            ("Pearson Type I", {"Alpha": 2, "Beta": 3, "Low": -2, "High": 4}),
            ("Pearson Type II", {"Shape": 2, "Location": 1, "Scale": 3}),
            (
                "Pearson Type IV",
                {"Shape m": 3, "Skew ν": 0.5, "Location": 2, "Scale": 1.5},
            ),
            ("Pearson Type V", {"Shape": 4, "Scale": 2, "Location": 1}),
            (
                "Pearson Type VI",
                {"Alpha": 3, "Beta": 5, "Location": -1, "Scale": 2},
            ),
        )
        for seed, (name, parameters) in enumerate(cases, start=80):
            with self.subTest(distribution=name):
                distribution = lab.build_distribution(name, parameters)
                samples, method = lab.sample_variates(
                    distribution, "Automatic", 30_000, seed
                )
                mean, standard_deviation = lab.theoretical_moments(distribution)
                self.assertTrue(np.all(np.isfinite(samples)))
                self.assertAlmostEqual(float(np.mean(samples)), mean, delta=0.07)
                self.assertAlmostEqual(
                    float(np.std(samples)), standard_deviation, delta=0.08
                )
                self.assertAlmostEqual(float(distribution.cdf(-np.inf)), 0.0)
                self.assertAlmostEqual(float(distribution.cdf(np.inf)), 1.0)
                if name == "Pearson Type IV":
                    self.assertEqual(method, "Special transformation")

    def test_dipole_density_cdf_sampler_and_defined_moment_case(self):
        dipole = lab.build_distribution("Dipole", {"A": 0.25, "B": 0.35})
        grid = np.linspace(-4, 4, 1001)
        density = dipole.pdf(grid)
        cdf = dipole.cdf(grid)
        self.assertTrue(np.all(density >= 0))
        self.assertTrue(np.all(np.diff(cdf) >= 0))
        np.testing.assert_allclose(dipole.cdf(dipole.ppf([0.1, 0.5, 0.9])),
                                   [0.1, 0.5, 0.9], atol=1e-10)

        samples, method = lab.sample_variates(dipole, "Automatic", 30_000, 91)
        self.assertEqual(method, "Special transformation")
        self.assertTrue(np.all(np.isfinite(samples)))
        for value in (-1.0, 0.0, 1.0):
            self.assertAlmostEqual(
                float(np.mean(samples <= value)),
                float(dipole.cdf(value)),
                delta=0.015,
            )

        bounded_dipole = lab.build_distribution("Dipole", {"A": 1, "B": 0})
        self.assertEqual(lab.theoretical_moments(bounded_dipole), (0.0, 1.0))

    def test_new_survey_distributions_reject_invalid_parameters(self):
        with self.assertRaisesRegex(ValueError, "High"):
            lab.build_distribution(
                "Pearson Type I", {"Alpha": 2, "Beta": 3, "Low": 1, "High": 1}
            )
        with self.assertRaisesRegex(ValueError, "greater than 0.5"):
            lab.build_distribution(
                "Pearson Type IV",
                {"Shape m": 0.5, "Skew ν": 0, "Location": 0, "Scale": 1},
            )
        with self.assertRaisesRegex(ValueError, "A²"):
            lab.build_distribution("Dipole", {"A": 1, "B": 1})

    def test_ansari_bradley_distribution_uses_exact_rank_combinatorics(self):
        distribution = lab.build_distribution(
            "Ansari-Bradley statistic",
            {"First sample size": 2, "Second sample size": 2},
        )
        np.testing.assert_array_equal(distribution.frozen.xk, [2, 3, 4])
        np.testing.assert_allclose(distribution.frozen.pk, [1 / 6, 4 / 6, 1 / 6])
        self.assertAlmostEqual(distribution.frozen.mean(), 3)

    def test_survey_distribution_parameters_reject_invalid_values(self):
        with self.assertRaisesRegex(ValueError, "Alpha"):
            lab.build_distribution(
                "Stable", {"Alpha": 0, "Beta": 0, "Location": 0, "Scale": 1}
            )
        with self.assertRaisesRegex(ValueError, "Concentration"):
            lab.build_distribution(
                "von Mises",
                {"Mean direction (radians)": 0, "Concentration": -1},
            )
        with self.assertRaisesRegex(ValueError, "40 observations"):
            lab.build_distribution(
                "Ansari-Bradley statistic",
                {"First sample size": 20, "Second sample size": 21},
            )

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

    def test_bivariate_normal_sampler_matches_requested_mean_and_covariance(self):
        mean = np.asarray([2.0, -1.0])
        covariance = np.asarray([[4.0, 1.2], [1.2, 9.0]])

        samples, method = lab.sample_bivariate_normal(
            mean, covariance, size=50_000, seed=71
        )

        self.assertEqual(method, "Cholesky transformation")
        self.assertEqual(samples.shape, (50_000, 2))
        np.testing.assert_allclose(np.mean(samples, axis=0), mean, atol=0.06)
        np.testing.assert_allclose(
            np.cov(samples, rowvar=False), covariance, atol=0.12
        )

    def test_bivariate_normal_rejects_non_positive_definite_covariance(self):
        with self.assertRaisesRegex(ValueError, "positive definite"):
            lab.sample_bivariate_normal(
                np.zeros(2), np.asarray([[1.0, 2.0], [2.0, 1.0]]), 10, 3
            )

    def test_dirichlet_sampler_matches_mean_and_stays_on_simplex(self):
        concentrations = np.asarray([2.0, 3.0, 5.0])

        samples, method = lab.sample_dirichlet(concentrations, 60_000, 17)

        self.assertEqual(method, "Gamma normalization")
        self.assertEqual(samples.shape, (60_000, 3))
        self.assertTrue(np.all(samples > 0))
        np.testing.assert_allclose(np.sum(samples, axis=1), 1.0, atol=1e-14)
        np.testing.assert_allclose(
            np.mean(samples, axis=0), concentrations / concentrations.sum(), atol=0.006
        )

    def test_dirichlet_rejects_non_positive_concentrations(self):
        with self.assertRaisesRegex(ValueError, "greater than zero"):
            lab.sample_dirichlet(np.asarray([1.0, 0.0, 2.0]), 10, 3)

    def test_six_category_dirichlet_multinomial_has_expected_counts(self):
        concentrations = np.asarray([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
        trials = 12

        samples, method = lab.sample_dirichlet_multinomial(
            concentrations, trials, 40_000, 73
        )

        self.assertEqual(method, "Dirichlet–multinomial compound sampling")
        self.assertEqual(samples.shape, (40_000, 6))
        self.assertTrue(np.issubdtype(samples.dtype, np.integer))
        self.assertTrue(np.all(samples >= 0))
        self.assertTrue(np.all(samples.sum(axis=1) == trials))
        expected_mean = trials * concentrations / concentrations.sum()
        np.testing.assert_allclose(np.mean(samples, axis=0), expected_mean, atol=0.07)

    def test_dirichlet_multinomial_rejects_invalid_trial_count(self):
        with self.assertRaisesRegex(ValueError, "at least 1"):
            lab.sample_dirichlet_multinomial(np.ones(3), 0, 10, 4)

    def test_multivariate_samplers_support_dimension_six(self):
        dimension = 6
        mean = np.arange(dimension, dtype=float)
        covariance = np.eye(dimension)
        normal, _ = lab.sample_multivariate_normal(mean, covariance, 5000, 17)
        np.testing.assert_allclose(np.mean(normal, axis=0), mean, atol=0.06)

        student_t, _ = lab.sample_multivariate_student_t(
            mean, covariance, 12, 5000, 18
        )
        np.testing.assert_allclose(np.mean(student_t, axis=0), mean, atol=0.08)

        wishart, _ = lab.sample_wishart(covariance, 9, 5000, 19)
        self.assertEqual(wishart.shape, (5000, dimension, dimension))
        self.assertTrue(np.all(np.linalg.eigvalsh(wishart) > 0))
        np.testing.assert_allclose(np.mean(wishart, axis=0), 9 * covariance, atol=0.2)

    def test_survey_multivariate_gamma_and_beta_ii_constructions(self):
        independent_shapes = np.asarray([2.0, 3.0, 4.0])
        samples, mean, covariance, method = lab.sample_multivariate_gamma(
            1.5, independent_shapes, 0.7, 30_000, 61
        )
        self.assertIn("Shared gamma", method)
        np.testing.assert_allclose(np.mean(samples, axis=0), mean, atol=0.035)
        np.testing.assert_allclose(
            np.cov(samples, rowvar=False), covariance, atol=0.05
        )

        beta_ii, beta_mean, method = lab.sample_multivariate_beta_ii(
            independent_shapes, 7, 30_000, 62
        )
        self.assertIn("shared gamma denominator", method)
        np.testing.assert_allclose(
            np.mean(beta_ii, axis=0), beta_mean, atol=0.025
        )
        self.assertTrue(np.all(beta_ii > 0))
        undefined_mean, mean_if_defined, _ = lab.sample_multivariate_beta_ii(
            independent_shapes, 1, 100, 63
        )
        self.assertEqual(undefined_mean.shape, (100, 3))
        self.assertIsNone(mean_if_defined)

        kibble, kibble_mean, kibble_covariance, method = (
            lab.sample_kibble_multivariate_gamma(2, 0.4, 1.5, 3, 40_000, 631)
        )
        self.assertIn("Negative-binomial gamma mixture", method)
        np.testing.assert_allclose(np.mean(kibble, axis=0), kibble_mean, atol=0.04)
        np.testing.assert_allclose(
            np.cov(kibble, rowvar=False), kibble_covariance, atol=0.2
        )
        np.testing.assert_allclose(
            np.corrcoef(kibble, rowvar=False)[0, 1], 0.4, atol=0.02
        )

    def test_survey_order_geometry_and_permutation_samplers(self):
        order, order_mean, _ = lab.sample_uniform_order_statistics(5, 20_000, 64)
        self.assertTrue(np.all(np.diff(order, axis=1) >= 0))
        np.testing.assert_allclose(np.mean(order, axis=0), order_mean, atol=0.006)

        sphere, _ = lab.sample_uniform_sphere(4, 20_000, 65)
        np.testing.assert_allclose(np.linalg.norm(sphere, axis=1), 1, atol=1e-14)
        np.testing.assert_allclose(np.mean(sphere, axis=0), 0, atol=0.01)

        ball, _ = lab.sample_uniform_ball(4, 20_000, 66)
        radii = np.linalg.norm(ball, axis=1)
        self.assertTrue(np.all(radii <= 1))
        self.assertAlmostEqual(float(np.mean(radii**2)), 4 / 6, delta=0.01)

        permutations, permutation_mean, _ = lab.sample_random_permutations(
            6, 20_000, 67
        )
        np.testing.assert_array_equal(
            np.sort(permutations, axis=1), np.tile(np.arange(1, 7), (20_000, 1))
        )
        np.testing.assert_allclose(
            np.mean(permutations, axis=0), permutation_mean, atol=0.03
        )

    def test_survey_multivariate_ar1_and_poisson_point_process(self):
        transition = np.asarray([[0.5, 0.0], [0.0, 0.25]])
        innovation_covariance = np.asarray([[1.0, 0.2], [0.2, 0.8]])
        series, stationary_covariance, method = lab.sample_multivariate_ar1(
            transition, innovation_covariance, 50_000, 68
        )
        self.assertIn("Stationary initialization", method)
        self.assertEqual(series.shape, (50_000, 2))
        np.testing.assert_allclose(np.mean(series, axis=0), 0, atol=0.04)
        np.testing.assert_allclose(
            np.cov(series, rowvar=False), stationary_covariance, atol=0.06
        )
        lag_one = np.corrcoef(series[:-1, 0], series[1:, 0])[0, 1]
        self.assertAlmostEqual(float(lag_one), 0.5, delta=0.025)
        with self.assertRaisesRegex(ValueError, "spectral radius"):
            lab.sample_multivariate_ar1(np.eye(2), np.eye(2), 10, 69)

        counts, points, method = lab.sample_homogeneous_poisson_point_process(
            3, 2.0, 1.5, 10_000, 70
        )
        self.assertIn("Poisson counts", method)
        self.assertAlmostEqual(float(np.mean(counts)), 2.0 * 1.5**3, delta=0.06)
        self.assertEqual(points.shape, (int(np.sum(counts)), 3))
        self.assertTrue(np.all(points >= 0))
        self.assertTrue(np.all(points < 1.5))

    def test_gaussian_copula_preserves_uniform_gamma_and_beta_marginals(self):
        correlation = np.asarray([[1.0, 0.65], [0.65, 1.0]])
        uniform, _ = lab.sample_gaussian_copula(
            correlation, 30_000, 41, "uniform"
        )
        np.testing.assert_allclose(np.mean(uniform, axis=0), 0.5, atol=0.012)
        self.assertGreater(np.corrcoef(uniform.T)[0, 1], 0.55)

        gamma, _ = lab.sample_gaussian_copula(
            correlation, 30_000, 42, "gamma",
            np.asarray([2.0, 3.0]), np.asarray([1.0, 2.0]),
        )
        np.testing.assert_allclose(np.mean(gamma, axis=0), [2.0, 6.0], atol=0.08)
        self.assertGreater(np.corrcoef(gamma.T)[0, 1], 0.55)

        beta, _ = lab.sample_gaussian_copula(
            correlation, 30_000, 43, "beta",
            np.asarray([2.0, 3.0]), np.asarray([3.0, 2.0]),
        )
        np.testing.assert_allclose(np.mean(beta, axis=0), [0.4, 0.6], atol=0.012)
        with self.assertRaisesRegex(ValueError, "ones on the diagonal"):
            lab.sample_gaussian_copula(np.asarray([[0.9, 0], [0, 1]]), 10, 4, "uniform")

    def test_noncentral_wishart_mean_and_validation(self):
        scale = np.asarray([[1.0, 0.2], [0.2, 1.5]])
        noncentrality = np.asarray([[1.0, 0.25], [0.25, 0.5]])
        degrees_freedom = 5
        samples, method = lab.sample_noncentral_wishart(
            scale, noncentrality, degrees_freedom, 30_000, 44
        )

        self.assertEqual(method, "Noncentral Wishart normal-matrix construction")
        self.assertTrue(np.all(np.linalg.eigvalsh(samples) > 0))
        np.testing.assert_allclose(
            np.mean(samples, axis=0), degrees_freedom * scale + noncentrality, atol=0.06
        )
        with self.assertRaisesRegex(ValueError, "positive semidefinite"):
            lab.sample_noncentral_wishart(
                np.eye(2), np.asarray([[1, 2], [2, 1]]), 3, 10, 45
            )
        with self.assertRaisesRegex(ValueError, "at least 2"):
            lab.sample_noncentral_wishart(np.eye(2), np.zeros((2, 2)), 1, 10, 46)

    def test_random_correlation_and_sample_covariance_matrix_moments(self):
        correlations, _ = lab.sample_random_correlation_matrices(3, 8, 10_000, 47)
        np.testing.assert_allclose(
            np.diagonal(correlations, axis1=1, axis2=2), 1.0, atol=1e-14
        )
        np.testing.assert_allclose(np.mean(correlations, axis=0), np.eye(3), atol=0.035)
        self.assertTrue(np.all(np.linalg.eigvalsh(correlations) > 0))

        covariance = np.asarray([[2.0, 0.4], [0.4, 1.0]])
        samples, _ = lab.sample_covariance_matrices(covariance, 6, 20_000, 48)
        np.testing.assert_allclose(np.mean(samples, axis=0), covariance, atol=0.025)
        with self.assertRaisesRegex(ValueError, "greater than the dimension"):
            lab.sample_covariance_matrices(covariance, 2, 10, 49)

    def test_general_bivariate_discrete_pmf_sampling(self):
        probabilities = np.asarray([[0.1, 0.2], [0.3, 0.1], [0.1, 0.2]])
        samples, theoretical_mean, method = lab.sample_bivariate_discrete(
            probabilities, 30_000, 50
        )

        self.assertEqual(method, "Joint-PMF categorical sampling")
        self.assertEqual(samples.shape, (30_000, 2))
        np.testing.assert_allclose(theoretical_mean, [1.0, 0.5])
        np.testing.assert_allclose(np.mean(samples, axis=0), theoretical_mean, atol=0.02)
        with self.assertRaisesRegex(ValueError, "sum to 1"):
            lab.sample_bivariate_discrete(np.ones((2, 2)), 10, 51)

    def test_contingency_tables_preserve_both_margins(self):
        rows = np.asarray([10, 20])
        columns = np.asarray([12, 8, 10])
        samples, method = lab.sample_contingency_tables(rows, columns, 1000, 52)

        self.assertEqual(method, "Patefield fixed-margin table sampling")
        self.assertEqual(samples.shape, (1000, 2, 3))
        np.testing.assert_array_equal(samples.sum(axis=2), np.broadcast_to(rows, (1000, 2)))
        np.testing.assert_array_equal(
            samples.sum(axis=1), np.broadcast_to(columns, (1000, 3))
        )
        with self.assertRaisesRegex(ValueError, "same total"):
            lab.sample_contingency_tables(rows, np.asarray([1, 2]), 10, 53)

    def test_dimension_six_category_samplers_preserve_vector_constraints(self):
        probabilities = np.full(6, 1 / 6)
        multinomial, _ = lab.sample_multinomial(probabilities, 12, 2000, 21)
        self.assertTrue(np.all(multinomial.sum(axis=1) == 12))

        population = np.asarray([20, 25, 30, 35, 40, 45])
        hypergeometric, _ = lab.sample_multivariate_hypergeometric(
            population, 15, 2000, 22
        )
        self.assertTrue(np.all(hypergeometric.sum(axis=1) == 15))
        self.assertTrue(np.all(hypergeometric <= population))

        dirichlet, _ = lab.sample_dirichlet(np.ones(6), 2000, 23)
        self.assertEqual(dirichlet.shape, (2000, 6))
        np.testing.assert_allclose(dirichlet.sum(axis=1), 1.0, atol=1e-14)

    def test_vector_and_matrix_inputs_validate_selected_dimension(self):
        np.testing.assert_array_equal(
            lab._parse_vector_input("1, 2, 3", 3, "Mean"), [1, 2, 3]
        )
        np.testing.assert_array_equal(
            lab._parse_matrix_input("1,0; 0,1", 2, "Scale"), np.eye(2)
        )
        with self.assertRaisesRegex(ValueError, "exactly 3"):
            lab._parse_vector_input("1,2", 3, "Mean")
        with self.assertRaisesRegex(ValueError, "exactly 2"):
            lab._parse_matrix_input("1,0; 0,1; 0,0", 2, "Scale")

    def test_multivariate_run_routes_all_families_at_dimension_six(self):
        class Value:
            def __init__(self, value):
                self.value = str(value)

            def get(self):
                return self.value

        class Label:
            def configure(self, **kwargs):
                self.options = kwargs

        app = lab.RandomVariateLab.__new__(lab.RandomVariateLab)
        app.multivariate_family_var = Value("")
        app.multivariate_dimension_var = Value(6)
        app.multivariate_parameter_vars = {}
        app.sample_var = Value(100)
        app.seed_var = Value(42)
        app.run_count = 0
        app.methods_title = Label()
        app.methods_summary = Label()
        app.formula_summary = Label()
        app.summary = Label()
        app.status = Label()
        for plotter in (
            "_plot_multivariate",
            "_plot_time_series",
            "_plot_point_process",
            "_plot_category_vectors",
            "_plot_component_convergence",
            "_plot_wishart",
            "_plot_wishart_convergence",
        ):
            setattr(app, plotter, lambda *args: None)

        identity = "; ".join(
            ", ".join("1" if row == column else "0" for column in range(6))
            for row in range(6)
        )
        vector = "0, 0, 0, 0, 0, 0"
        concentrations = "1, 2, 3, 4, 5, 6"
        cases = {
            "Multivariate Normal": {
                "Mean vector": vector,
                "Covariance matrix": identity,
            },
            "Multivariate gamma (common shock)": {
                "Common shape α₀": "1",
                "Independent shapes αᵢ (comma-separated)": concentrations,
                "Scale": "1",
            },
            "Kibble multivariate gamma": {
                "Shape α": "2",
                "Correlation ρ": "0.5",
                "Scale θ": "1",
            },
            "Multivariate beta type II": {
                "Numerator shapes αᵢ (comma-separated)": concentrations,
                "Shared denominator shape β": "10",
            },
            "Multivariate AR(1) time series": {
                "Transition matrix A": "; ".join(
                    ", ".join("0.5" if row == column else "0" for column in range(6))
                    for row in range(6)
                ),
                "Innovation covariance Q": identity,
            },
            "Gaussian copula (Uniform marginals)": {
                "Latent correlation matrix": identity,
            },
            "Gaussian copula (Gamma marginals)": {
                "Shapes (comma-separated)": concentrations,
                "Scales (comma-separated)": "1, 1, 1, 1, 1, 1",
                "Latent correlation matrix": identity,
            },
            "Gaussian copula (Beta marginals)": {
                "Alpha parameters (comma-separated)": concentrations,
                "Beta parameters (comma-separated)": concentrations,
                "Latent correlation matrix": identity,
            },
            "Bivariate discrete joint PMF": {
                "Joint probability matrix": "0.1, 0.2, 0.2; 0.1, 0.2, 0.2",
            },
            "Contingency table": {
                "Row margins (comma-separated)": "10, 10, 10, 10, 10, 10",
                "Column margins (comma-separated)": "10, 10, 10, 10, 10, 10",
            },
            "Dirichlet": {"Concentrations α (comma-separated)": concentrations},
            "Multinomial": {
                "Trials per vector": "20",
                "Probabilities (comma-separated)": ", ".join(["0.166666666666667"] * 6),
            },
            "Multivariate Student t": {
                "Degrees of freedom": "10",
                "Mean vector": vector,
                "Scale matrix": identity,
            },
            "Wishart": {"Degrees of freedom": "9", "Scale matrix": identity},
            "Noncentral Wishart": {
                "Degrees of freedom": "9",
                "Scale matrix": identity,
                "Mean-shift Gram matrix Ω": "; ".join(
                    ", ".join(["0"] * 6) for _ in range(6)
                ),
            },
            "Random correlation matrix": {"Degrees of freedom": "9"},
            "Sample covariance matrix": {
                "Sample size": "10",
                "Population covariance matrix": identity,
            },
            "Multivariate hypergeometric": {
                "Population counts (comma-separated)": "20, 20, 20, 20, 20, 20",
                "Draw size": "10",
            },
            "Dirichlet-multinomial": {
                "Trials per vector": "20",
                "Concentrations α (comma-separated)": concentrations,
            },
            "Homogeneous Poisson point process": {
                "Intensity per unit volume λ": "0.5",
                "Region side length": "1",
            },
            "Random permutation": {},
            "Uniform order statistics": {},
            "Uniform points in a ball": {},
            "Uniform points on a sphere": {},
        }
        for family, parameters in cases.items():
            with self.subTest(family=family):
                app.multivariate_family_var = Value(family)
                app.multivariate_parameter_vars = {
                    name: Value(value) for name, value in parameters.items()
                }
                app._run_multivariate_simulation()
                self.assertIn("generator", app.summary.options["text"])
                self.assertIn("GENERATED", app.status.options["text"])

    def test_distribution_groups_filter_choices_and_keep_selection_valid(self):
        class Value:
            def __init__(self, value):
                self.value = value

            def get(self):
                return self.value

            def set(self, value):
                self.value = value

        class Combo:
            def configure(self, **kwargs):
                self.options = kwargs

        app = lab.RandomVariateLab.__new__(lab.RandomVariateLab)
        app.univariate_group_var = Value("Discrete")
        app.distribution_var = Value("Normal")
        app.distribution_combo = Combo()
        univariate_refreshes = []
        app._distribution_changed = lambda: univariate_refreshes.append(True)
        app._univariate_group_changed()
        discrete_choices = tuple(
            sorted(
                name
                for name, (kind, _) in lab.DISTRIBUTIONS.items()
                if kind == "discrete"
            )
        )
        self.assertEqual(
            app.distribution_combo.options["values"], discrete_choices
        )
        self.assertEqual(app.distribution_var.get(), discrete_choices[0])
        self.assertEqual(len(univariate_refreshes), 1)
        app.univariate_group_var.set("All")
        app._univariate_group_changed()
        self.assertEqual(
            app.distribution_combo.options["values"], tuple(sorted(lab.DISTRIBUTIONS))
        )

        app.multivariate_family_groups = {
            "Continuous-valued": ("Multivariate Normal", "Dirichlet"),
            "Count-valued": ("Multinomial", "Dirichlet-multinomial"),
        }
        app.multivariate_group_var = Value("Count-valued")
        app.multivariate_family_var = Value("Multivariate Normal")
        app.multivariate_family_combo = Combo()
        app._make_multivariate_parameters = lambda: None
        multivariate_refreshes = []
        app.run_simulation = lambda: multivariate_refreshes.append(True)
        app._multivariate_group_changed()
        self.assertEqual(
            app.multivariate_family_combo.options["values"],
            ("Dirichlet-multinomial", "Multinomial"),
        )
        self.assertEqual(app.multivariate_family_var.get(), "Dirichlet-multinomial")
        self.assertEqual(len(multivariate_refreshes), 1)

        app.multivariate_group_var = Value("All")
        app._multivariate_group_changed()
        self.assertEqual(
            app.multivariate_family_combo.options["values"],
            tuple(sorted(("Multivariate Normal", "Dirichlet", "Multinomial",
                          "Dirichlet-multinomial"))),
        )

    def test_app_modes_route_to_their_own_simulator(self):
        class Tabs:
            def __init__(self, selected):
                self.selected = selected

            def index(self, _current):
                return self.selected

        for mode, selected_tab, expected in (
            ("univariate", None, "univariate"),
            ("multivariate", None, "multivariate"),
            ("both", 0, "univariate"),
            ("both", 1, "multivariate"),
        ):
            with self.subTest(mode=mode, selected_tab=selected_tab):
                app = lab.RandomVariateLab.__new__(lab.RandomVariateLab)
                app.mode = mode
                app.model_tabs = Tabs(selected_tab) if mode == "both" else None
                calls = []
                app._run_univariate_simulation = lambda: calls.append("univariate")
                app._run_multivariate_simulation = lambda: calls.append("multivariate")
                app.run_simulation()
                self.assertEqual(calls, [expected])

    def test_multinomial_sampler_matches_expected_category_counts(self):
        probabilities = np.asarray([0.2, 0.3, 0.5])
        trials = 12

        samples, method = lab.sample_multinomial(probabilities, trials, 30_000, 28)

        self.assertEqual(method, "Multinomial sampling")
        self.assertTrue(np.all(np.sum(samples, axis=1) == trials))
        np.testing.assert_allclose(
            np.mean(samples, axis=0), trials * probabilities, atol=0.05
        )

    def test_multinomial_rejects_probabilities_that_do_not_sum_to_one(self):
        with self.assertRaisesRegex(ValueError, "sum to 1"):
            lab.sample_multinomial(np.asarray([0.2, 0.3, 0.4]), 10, 5, 2)

    def test_multivariate_student_t_sampler_matches_finite_moments(self):
        mean = np.asarray([1.0, -2.0])
        scale = np.asarray([[1.0, 0.3], [0.3, 2.0]])
        degrees_freedom = 10
        samples, method = lab.sample_multivariate_student_t(
            mean, scale, degrees_freedom, 50_000, 44
        )

        self.assertEqual(method, "Normal–chi-square scale mixture")
        np.testing.assert_allclose(np.mean(samples, axis=0), mean, atol=0.05)
        expected_covariance = degrees_freedom / (degrees_freedom - 2) * scale
        np.testing.assert_allclose(
            np.cov(samples, rowvar=False), expected_covariance, atol=0.15
        )

    def test_wishart_sampler_matches_expected_matrix_and_positive_definiteness(self):
        scale = np.asarray([[2.0, 0.4], [0.4, 1.5]])
        degrees_freedom = 5
        samples, method = lab.sample_wishart(scale, degrees_freedom, 30_000, 19)

        self.assertEqual(method, "Bartlett decomposition")
        self.assertTrue(np.all(np.linalg.eigvalsh(samples) > 0))
        np.testing.assert_allclose(
            np.mean(samples, axis=0), degrees_freedom * scale, atol=0.1
        )

    def test_multivariate_hypergeometric_samples_without_replacement(self):
        population = np.asarray([50, 30, 20])
        draws = 10
        samples, method = lab.sample_multivariate_hypergeometric(
            population, draws, 20_000, 31
        )

        self.assertEqual(method, "Multivariate hypergeometric sampling")
        self.assertTrue(np.all(np.sum(samples, axis=1) == draws))
        self.assertTrue(np.all(samples <= population))
        np.testing.assert_allclose(
            np.mean(samples, axis=0), draws * population / population.sum(), atol=0.05
        )

    def test_multivariate_hypergeometric_rejects_invalid_draw_size(self):
        with self.assertRaisesRegex(ValueError, "Draw size"):
            lab.sample_multivariate_hypergeometric(
                np.asarray([3, 4, 5]), 13, 5, 3
            )

    def test_dirichlet_plots_simplex_samples_and_mean_convergence(self):
        class CanvasStub:
            def draw_idle(self):
                pass

        app = lab.RandomVariateLab.__new__(lab.RandomVariateLab)
        app.figure = Figure(constrained_layout=True)
        app.canvas = CanvasStub()
        app.monte_carlo_figure = Figure(constrained_layout=True)
        app.monte_carlo_canvas = CanvasStub()
        samples = np.asarray(
            [[0.2, 0.3, 0.5], [0.4, 0.2, 0.4], [0.3, 0.4, 0.3]]
        )
        theoretical_mean = np.asarray([0.3, 0.3, 0.4])

        app._plot_dirichlet(samples, theoretical_mean)
        app._plot_dirichlet_monte_carlo(samples, theoretical_mean)

        self.assertEqual(len(app.scatter_axis.collections), 2)
        self.assertEqual(len(app.monte_carlo_axis.lines), 6)
        self.assertEqual(app.monte_carlo_axis.get_legend()._ncols, 3)
        np.testing.assert_allclose(
            app.monte_carlo_axis.lines[0].get_ydata(), [0.2, 0.3, 0.3]
        )
        self.assertIn("DIRICHLET", app.figure._suptitle.get_text())

    def test_multivariate_plots_show_sample_cloud_and_component_convergence(self):
        class CanvasStub:
            def draw_idle(self):
                pass

        app = lab.RandomVariateLab.__new__(lab.RandomVariateLab)
        app.figure = Figure(constrained_layout=True)
        app.canvas = CanvasStub()
        app.monte_carlo_figure = Figure(constrained_layout=True)
        app.monte_carlo_canvas = CanvasStub()
        mean = np.asarray([2.0, -1.0])
        samples = np.asarray([[1.0, -2.0], [3.0, 0.0], [2.0, -1.0]])

        app._plot_multivariate(samples, mean)
        app._plot_multivariate_monte_carlo(samples, mean)

        self.assertEqual(len(app.scatter_axis.collections), 2)
        self.assertEqual(len(app.monte_carlo_axis.lines), 4)
        np.testing.assert_allclose(
            app.monte_carlo_axis.lines[0].get_ydata(), [1.0, 2.0, 2.0]
        )
        self.assertIn("MULTIVARIATE NORMAL", app.figure._suptitle.get_text())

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
