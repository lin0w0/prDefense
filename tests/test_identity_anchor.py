"""身份锚点修正模块的数值与接口自检，使用标准库 unittest。"""

import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F

from defense.identity_anchor import (
    IdentityGallery, build_gabor_bank, correct_features, gabor_descriptors,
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
            self.assertTrue(torch.allclose(
                corrected.norm(dim=1), self.features.norm(dim=1), atol=1e-5),
                msg=f'alpha={alpha}')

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
        prototypes, mask = self.gallery.prototypes_and_mask(
            torch.tensor([2, 7, 0]))
        self.assertEqual(mask.tolist(), [True, False, True])
        self.assertEqual(prototypes[1].norm().item(), 0.0)
        self.assertTrue(torch.equal(prototypes[[0, 2]],
                                    self.prototypes[[2, 0]]))

    def test_save_load_roundtrip(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'gallery.npz'
            self.gallery.save(path)
            loaded = IdentityGallery.load(path)
        self.assertTrue(torch.equal(loaded.descriptors, self.descriptors))
        self.assertTrue(torch.equal(loaded.descriptor_labels, self.labels))
        self.assertTrue(torch.equal(loaded.prototypes, self.prototypes))
        self.assertTrue(torch.equal(loaded.prototype_labels,
                                    self.gallery.prototype_labels))


class GaborDescriptorTest(unittest.TestCase):
    def test_shape_and_normalization(self):
        bank = build_gabor_bank(
            64, wavelengths=[8.0, 16.0], orientations=4, grid=4)
        images = torch.rand(3, 1, 64, 64)
        descriptors = gabor_descriptors(images, bank, grid=4)
        expected = 2 * 4 * 4 * 4
        self.assertEqual(tuple(descriptors.shape), (3, expected))
        self.assertTrue(torch.allclose(
            descriptors.norm(dim=1), torch.ones(3), atol=1e-5))

    def test_normalized_input_is_rejected(self):
        bank = build_gabor_bank(
            64, wavelengths=[8.0, 16.0], orientations=4, grid=4)
        images = (torch.rand(1, 1, 64, 64) - 0.5) / 0.2
        with self.assertRaises(ValueError):
            gabor_descriptors(images, bank, grid=4)


if __name__ == '__main__':
    unittest.main()
