"""身份锚点修正模块的数值与接口自检，使用标准库 unittest。"""

import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from defense.gabor import (
    COMPETITION_RULES,
    REAL_DOMINANCE,
    compete_orientation,
    gabor_response,
    orientation_histogram,
)
from defense.identity_anchor import (
    ANCHOR_RULES,
    AnchorCorrectionDefense,
    IdentityGallery,
    build_gabor_bank,
    correct_features,
    gabor_descriptors,
)


class CorrectFeaturesTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.features = torch.randn(8, 16)
        self.prototypes = F.normalize(torch.randn(8, 16), dim=1)

    def test_alpha_zero_returns_input(self):
        corrected = correct_features(self.features, self.prototypes, alpha=0.0)
        self.assertTrue(torch.allclose(corrected, self.features, atol=1e-6))

    def test_norm_is_preserved(self):
        for alpha in (0.0, 0.25, 0.5, 0.75, 1.0):
            corrected = correct_features(self.features, self.prototypes, alpha)
            self.assertTrue(
                torch.allclose(
                    corrected.norm(dim=1), self.features.norm(dim=1), atol=1e-5
                ),
                msg=f"alpha={alpha}",
            )

    def test_alpha_one_uses_prototype_direction(self):
        corrected = correct_features(self.features, self.prototypes, alpha=1.0)
        expected = self.features.norm(dim=1, keepdim=True) * self.prototypes
        self.assertTrue(torch.allclose(corrected, expected, atol=1e-5))

    def test_cosine_to_prototype_increases(self):
        before = F.normalize(self.features, dim=1).mul(self.prototypes).sum(1)
        corrected = correct_features(self.features, self.prototypes, alpha=0.75)
        after = F.normalize(corrected, dim=1).mul(self.prototypes).sum(1)
        self.assertTrue(bool((after >= before - 1e-6).all()))

    def test_invalid_alpha_is_rejected(self):
        with self.assertRaises(ValueError):
            correct_features(self.features, self.prototypes, alpha=1.5)


class GalleryTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1)
        self.descriptors = F.normalize(torch.randn(6, 4), dim=1)
        self.labels = torch.tensor([0, 0, 1, 1, 2, 2])
        self.prototypes = F.normalize(torch.randn(3, 5), dim=1)
        self.gallery = IdentityGallery(
            descriptors=self.descriptors,
            descriptor_labels=self.labels,
            prototypes=self.prototypes,
            prototype_labels=torch.tensor([0, 1, 2]),
        )

    def test_retrieve_returns_registered_label(self):
        query = self.descriptors.clone()
        labels, indices, scores = self.gallery.retrieve(query)
        self.assertTrue(torch.equal(labels, self.labels))
        self.assertTrue(torch.equal(indices, torch.arange(6)))
        self.assertTrue(bool((scores > 0.99).all()))

    def test_prototypes_for_maps_labels(self):
        selected = self.gallery.prototypes_for(torch.tensor([2, 0]))
        self.assertTrue(torch.equal(selected, self.prototypes[[2, 0]]))

    def test_unknown_label_is_rejected(self):
        with self.assertRaises(KeyError):
            self.gallery.prototypes_for(torch.tensor([7]))

    def test_prototypes_and_mask_marks_unknown(self):
        prototypes, mask = self.gallery.prototypes_and_mask(torch.tensor([2, 7, 0]))
        self.assertEqual(mask.tolist(), [True, False, True])
        self.assertEqual(prototypes[1].norm().item(), 0.0)
        self.assertTrue(torch.equal(prototypes[[0, 2]], self.prototypes[[2, 0]]))

    def test_save_load_roundtrip(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "gallery.npz"
            self.gallery.save(path)
            loaded = IdentityGallery.load(path)
        self.assertTrue(torch.equal(loaded.descriptors, self.descriptors))
        self.assertTrue(torch.equal(loaded.descriptor_labels, self.labels))
        self.assertTrue(torch.equal(loaded.prototypes, self.prototypes))
        self.assertTrue(
            torch.equal(loaded.prototype_labels, self.gallery.prototype_labels)
        )
        self.assertIsNone(loaded.dominance)

    def test_save_load_preserves_dominance(self):
        gallery = IdentityGallery(
            descriptors=self.descriptors,
            descriptor_labels=self.labels,
            prototypes=self.prototypes,
            prototype_labels=torch.tensor([0, 1, 2]),
            dominance=REAL_DOMINANCE,
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "gallery.npz"
            gallery.save(path)
            loaded = IdentityGallery.load(path)
        self.assertEqual(loaded.dominance, REAL_DOMINANCE)


class DefenseRuleTest(unittest.TestCase):
    def setUp(self):
        self.bank = build_gabor_bank(32, wavelengths=[4, 8], orientations=2, grid=2)
        self.dimension = self.bank.num_scales * 2 * 2 * self.bank.num_orientations
        self.prototypes = F.normalize(torch.randn(1, 4), dim=1)
        self.model = nn.Module()
        self.model.fc = nn.Linear(4, 2)  # 只需提供 fc，构造时不会前向

    def gallery(self, dominance):
        return IdentityGallery(
            descriptors=F.normalize(torch.randn(1, self.dimension), dim=1),
            descriptor_labels=torch.tensor([0]),
            prototypes=self.prototypes,
            prototype_labels=torch.tensor([0]),
            dominance=dominance,
        )

    def test_gallery_rule_must_match_query(self):
        defense = AnchorCorrectionDefense(
            self.model, self.gallery("max"), self.bank, grid=2
        )
        self.assertEqual(defense.dominance, "max")
        with self.assertRaises(ValueError):
            AnchorCorrectionDefense(
                self.model,
                self.gallery("max"),
                self.bank,
                grid=2,
                dominance=REAL_DOMINANCE,
            )

    def test_legacy_gallery_uses_magnitude_max(self):
        defense = AnchorCorrectionDefense(
            self.model, self.gallery(None), self.bank, grid=2
        )
        self.assertEqual(defense.dominance, "max")


class GaborDescriptorTest(unittest.TestCase):
    def test_competition_rule_matches_filters(self):
        bank = build_gabor_bank(48, wavelengths=[4, 8], orientations=6)
        images = torch.rand(2, 1, 48, 48, generator=torch.Generator().manual_seed(29))
        response = gabor_response(images, bank).reshape(2, 2, 6, 48, 48)
        expected = {
            REAL_DOMINANCE: response.real.argmin(2),
            "min": response.abs().argmin(2),
            "max": response.abs().argmax(2),
        }
        self.assertEqual(ANCHOR_RULES, COMPETITION_RULES)
        for rule, codes in expected.items():
            actual = compete_orientation(images, bank, rule, filter_chunk=3)
            self.assertTrue(torch.equal(actual, codes), msg=rule)

    def test_unknown_competition_rule_is_rejected(self):
        bank = build_gabor_bank(32, wavelengths=[4], orientations=2)
        with self.assertRaises(ValueError):
            compete_orientation(torch.rand(1, 1, 32, 32), bank, "median")

    def test_default_competes_on_signed_real_response(self):
        bank = build_gabor_bank(48, wavelengths=[4, 8], orientations=6)
        images = torch.rand(2, 1, 48, 48, generator=torch.Generator().manual_seed(23))
        response = gabor_response(images, bank).reshape(2, 2, 6, 48, 48)
        for rule, codes in [
            (None, response.real.argmin(2)),
            ("min", response.abs().argmin(2)),
            ("max", response.abs().argmax(2)),
        ]:
            expected = F.normalize(orientation_histogram(codes, bank).flatten(1), dim=1)
            options = {} if rule is None else {"dominance": rule}
            actual = gabor_descriptors(images, bank, filter_chunk=3, **options)
            torch.testing.assert_close(actual, expected)

    def test_shape_and_normalization(self):
        bank = build_gabor_bank(64, wavelengths=[8.0, 16.0], orientations=4, grid=4)
        images = torch.rand(3, 1, 64, 64)
        descriptors = gabor_descriptors(images, bank, grid=4)
        expected = 2 * 4 * 4 * 4
        self.assertEqual(tuple(descriptors.shape), (3, expected))
        self.assertTrue(
            torch.allclose(descriptors.norm(dim=1), torch.ones(3), atol=1e-5)
        )

    def test_normalized_input_is_rejected(self):
        bank = build_gabor_bank(64, wavelengths=[8.0, 16.0], orientations=4, grid=4)
        images = (torch.rand(1, 1, 64, 64) - 0.5) / 0.2
        with self.assertRaises(ValueError):
            gabor_descriptors(images, bank, grid=4)


if __name__ == "__main__":
    unittest.main()
