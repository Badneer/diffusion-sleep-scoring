import unittest

from utils.compare_learning_rates import METRICS, summarize


class LearningRateSummaryTests(unittest.TestCase):
    def test_separates_training_variation_from_sampling_variation(self):
        training = [dict(learning_rate=.001, training_seed=s, best_validation=.1,
                         best_epoch=10) for s in (101, 102, 103)]
        generated = []
        for seed, values in zip((101, 102, 103), ((1, 2, 3), (3, 4, 5), (5, 6, 7))):
            for value in values:
                generated.append(dict(learning_rate=.001, training_seed=seed,
                                      tail_count=0, **dict.fromkeys(METRICS, value)))
        summary = summarize(training, generated)[0]
        self.assertEqual(summary["rms_w1"]["mean"], 4)
        self.assertEqual(summary["rms_w1"]["sd_across_training_means"], 2)
        self.assertEqual(summary["rms_w1"]["mean_sampling_sd"], 1)

    def test_single_seed_does_not_claim_a_standard_deviation(self):
        training = [dict(learning_rate=.001, training_seed=101,
                         best_validation=.1, best_epoch=10)]
        generated = [dict(learning_rate=.001, training_seed=101, tail_count=0,
                          **dict.fromkeys(METRICS, .1))]
        summary = summarize(training, generated)[0]
        self.assertIsNone(summary["best_validation_sd"])
        self.assertIsNone(summary["rms_w1"]["sd_across_training_means"])
        self.assertIsNone(summary["rms_w1"]["mean_sampling_sd"])
