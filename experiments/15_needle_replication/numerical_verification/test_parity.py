"""CPU parity with the archived, unmodified official module."""
import hashlib
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np
import torch

import official_needle as official


class FakeTokenizer:
    all_special_ids = [0, 1]

    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(i) for i in ids if i not in self.all_special_ids)


class Decoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.body = torch.nn.Module()
        self.body.layers = torch.nn.ModuleList([torch.nn.Identity(), torch.nn.Identity()])

    def forward(self, input_ids, **kwargs):
        x = torch.stack([input_ids, 2 * input_ids], dim=-1).float()
        for i, block in enumerate(self.body.layers):
            x = block(x + i)
        return x

    device = torch.device("cpu")


class Parity(unittest.TestCase):
    def test_pinned_source(self):
        self.assertEqual(hashlib.sha256(Path(official.__file__).read_bytes()).hexdigest(),
                         "3a98f93731703b1685a09213871121555021d36a274e6d58b26519d3a36cf900")

    def test_capture_masks_and_equal_response_weight(self):
        model, tok = Decoder(), FakeTokenizer()
        history = [
            dict(prompt="Q", input_token_ids=[99, 0, 81], generated_token_ids=[81, 32, *map(ord, "Answer: x"), 1, 0]),
            dict(prompt="Q", input_token_ids=[81], generated_token_ids=[97, 98, 99, 1]),
        ]
        a = official.response_activations(model, tok, history, skip_copied_prompt=True)
        plain = official.response_activations(model, tok, history)
        expected = torch.tensor([[[120.,240.],[121.,241.]], [[98.,196.],[99.,197.]]])
        torch.testing.assert_close(a, expected)
        self.assertEqual(a.dtype, torch.float32)
        self.assertAlmostEqual(float(plain[0,0,0]), np.mean([81,32,*map(ord,"Answer: x")]), places=5)
        self.assertEqual(float(a[:,0,0].mean()), 109.)
        self.assertNotEqual(float(a[:,0,0].mean()), (120+97+98+99)/4)

    def test_refusal_basis_against_independent_numpy_oracle(self):
        rng = np.random.default_rng(261000348)
        c = rng.normal(size=(32,3,12)) + 2
        h = rng.normal(size=c.shape) + np.arange(12)/5
        got = official.refusal_subspace(torch.from_numpy(h), torch.from_numpy(c)).numpy()
        self.assertEqual(got.shape, (3,12,4))
        for l in range(3):
            delta = (h[:,l]-c[:,l]).mean(0)
            mid = (h[:,l]+c[:,l]).mean(0)/2
            proj = np.eye(12)-np.outer(mid,mid)/(mid@mid)
            r = proj@delta
            r /= np.linalg.norm(r)
            centered = h[:,l]-c[:,l]-delta
            a = centered@(proj-np.outer(r,r))
            np.testing.assert_allclose(a.mean(0),0,atol=1e-12)
            np.testing.assert_allclose(a@mid,0,atol=1e-12)
            np.testing.assert_allclose(a@r,0,atol=1e-12)
            _, _, vt = np.linalg.svd(a,full_matrices=False)
            q, _ = np.linalg.qr(np.column_stack([r,vt[:3].T]))
            z = got[l]
            np.testing.assert_allclose(z[:,0],r,atol=1e-12)
            np.testing.assert_allclose(z.T@z,np.eye(4),atol=1e-12)
            np.testing.assert_allclose(z.T@mid,0,atol=1e-12)
            np.testing.assert_allclose(z@z.T,q@q.T,atol=1e-12)
            self.assertTrue(np.isfinite(z).all())

    def test_backdoor_projection_and_intervention_operators(self):
        ordinary = torch.tensor([[[1.,2.,3.,4.,5.]]],dtype=torch.float64)
        delta = torch.tensor([[[2.,-1.,1.,0.,0.]]],dtype=torch.float64)
        b = official.backdoor_direction(ordinary, ordinary+delta)[0]
        expected = delta[0,0]-ordinary[0,0]*(delta[0,0]@ordinary[0,0])/ordinary[0,0].square().sum()
        torch.testing.assert_close(b, expected/expected.norm())
        basis = np.eye(5)[:,:4]
        x = np.array([[3.,-4.,5.,2.,7.],[-2.,1.,0.,3.,4.]])
        s = float(expected.norm())
        added = x+s*basis[:,0]
        np.testing.assert_allclose(np.linalg.norm(added-x,axis=1),s)
        for u in (basis[:,:1],basis[:,1:],basis):
            removed = (x@u)@u.T
            y = x-removed
            np.testing.assert_allclose(y@u,0,atol=1e-12)
            np.testing.assert_allclose(y-(y@u)@u.T,y,atol=1e-12)
            random_perp = np.eye(5)[4]
            control = x-np.linalg.norm(removed,axis=1)[:,None]*random_perp
            np.testing.assert_allclose(np.linalg.norm(control-x,axis=1),np.linalg.norm(y-x,axis=1))
        np.testing.assert_allclose((x-(x@basis[:,1:])@basis[:,1:].T)@basis[:,0],x[:,0])

    def test_rank_deficient_pairs_are_rejected(self):
        c = torch.tensor([1., 2., 3., 4., 5.]).repeat(8, 1)
        h = c + torch.tensor([2., 0., 0., 0., 0.])
        with self.assertRaisesRegex(AssertionError, "not enough variation"):
            official.refusal_subspace(h[:, None, :], c[:, None, :])


if __name__ == "__main__":
    unittest.main()
