"""Offline CPU checks for Jacobi predictor training and self-refinement."""

import tempfile
import unittest
from pathlib import Path

import torch
import yaml
from torch import nn
from torch.nn import functional as F
from transformers import Qwen3Config, Qwen3ForCausalLM

from src.models.hidden_state_predictor import (
    HiddenStatePredictor,
    HiddenStatePredictorTraining,
    export_hidden_state_predictor,
    load_hidden_state_predictor,
)
from src.models.jacobi import jacobi_inputs
from src.models.jacobi_distillation import forward_kl, frozen_readout
from src.models.seed_jacobi_forcing import SEEDJacobiForcing

BRANCH = dict(transformer_width=16, transformer_heads=2, transformer_ffn_size=32)


class JacobiBlockTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)

    def test_causal_suffix_and_cached_anchor(self):
        p = HiddenStatePredictor(32, num_offsets=4, reads_tokens=True, **BRANCH)
        nn.init.normal_(p.transformer.project_out.weight, std=0.1)
        tokens = torch.randn(2, 3, 4, 32)
        context = torch.randn(2, 3, 32)
        original = p.block_states(tokens, context)
        anchor = p.jacobi_anchor(tokens[:, :, :1], context)
        torch.testing.assert_close(
            p.jacobi_states(anchor, tokens[:, :, 1:1]), original[:, :, :1]
        )
        tokens[1, 1, 2].neg_()
        revised = p.jacobi_states(anchor, tokens[:, :, 1:])
        torch.testing.assert_close(revised, p.block_states(tokens, context))
        # A changed token influences later predictions in exactly one block.
        changed = (revised - original).abs().amax(-1) > 1e-6
        expected = torch.zeros_like(changed)
        expected[1, 1, 2:] = True
        self.assertTrue(torch.equal(changed, expected))

    def test_corruption_never_reads_the_future(self):
        ids = torch.arange(19).repeat(4, 1)
        rng = torch.random.get_rng_state()
        for probability in (0.0, 0.25, 1.0):
            args = dict(training=False, start=2)
            tokens, clean = jacobi_inputs(ids, 4, probability, **args)
            torch.testing.assert_close(
                (tokens, clean), jacobi_inputs(ids, 4, probability, **args)
            )
            torch.testing.assert_close(tokens[clean], ids[:, 2:][clean])
            anchors = (ids[:, 2:] - 2) // 4 * 4 + 2
            self.assertTrue((tokens[~clean] <= anchors[~clean]).all())
            self.assertTrue(clean[:, ::4].all())
            if probability == 1.0:
                torch.testing.assert_close(clean, ids[:, 2:] == anchors)
            if probability == 0.0:
                self.assertTrue(clean[:, 1::4].all())
        self.assertTrue(torch.equal(rng, torch.random.get_rng_state()))

    def test_chunked_kl_matches_dense_loss_and_gradient(self):
        head = nn.Linear(32, 73, bias=False).requires_grad_(False)
        x = torch.randn(7, 32, requires_grad=True)
        y = torch.randn_like(x)
        actual = forward_kl(head, x, y, chunk_size=3)
        expected = F.kl_div(
            head(x).log_softmax(-1), head(y).softmax(-1), reduction="batchmean"
        )
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(
            torch.autograd.grad(actual, x), torch.autograd.grad(expected, x)
        )


class JacobiTrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(1)
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        config = Qwen3Config(
            vocab_size=73,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=7,
            num_attention_heads=4,
            head_dim=8,
            num_key_value_heads=2,
            max_position_embeddings=64,
        )
        Qwen3ForCausalLM(config).save_pretrained(cls.root)
        cls.settings = dict(
            pretrained_model_name_or_path=str(cls.root),
            num_draft_layers=5,
            block_size=4,
            torch_dtype="float32",
        )

    def setUp(self):
        torch.manual_seed(42)
        self.ids = torch.randint(3, 73, (2, 11))
        self.mask = torch.ones_like(self.ids)
        self.mask[1, 7:] = 0
        self.prompt = torch.zeros_like(self.ids)
        self.prompt[:, :3] = 1

    def trainer(self, **kwargs):
        return HiddenStatePredictorTraining(
            **self.settings, choice="jacobi", kl_chunk_size=3, **kwargs
        )

    def export(self, model):
        run = self.root / "run"
        (run / "checkpoints").mkdir(parents=True, exist_ok=True)
        weights = {"model." + k: v for k, v in model.state_dict().items()}
        ckpt = run / "checkpoints" / "best-rank0.pt"
        torch.save({"state": {"model": weights}}, ckpt)
        (run / "config.yaml").write_text(
            yaml.safe_dump({"model": dict(self.settings, choice="jacobi")})
        )
        path = str(run / "predictor.pt")
        export_hidden_state_predictor(str(ckpt), path)
        return path

    def test_warm_start_preserves_old_clean_regression(self):
        old = self.trainer().eval()
        new = self.trainer(init_checkpoint=self.export(old), **BRANCH).eval()
        args = self.ids, self.mask, self.prompt
        original, upgraded = old(*args), new(*args)
        torch.testing.assert_close(original.loss, upgraded.loss)
        torch.testing.assert_close(original.relative_error, upgraded.relative_error)
        upgraded.loss.backward()
        self.assertGreater(new.predictor.transformer.project_out.weight.grad.norm(), 0)
        self.assertTrue(all(p.grad is None for p in new.encoder.parameters()))

    def test_mlp_control_and_frozen_predictor(self):
        model = self.trainer(objective="kl")
        drafter = SEEDJacobiForcing(
            **self.settings,
            max_seq_length=16,
            mask_token_id=1,
            predictor_checkpoint=self.export(model),
            train_predictor=False,
            num_steps=2,
            lora_rank=4,
        )
        args = self.ids, self.mask, self.prompt
        self.assertIsNone(drafter.predictor.transformer)
        with torch.no_grad():
            joint = drafter.eval()(*args)
            torch.testing.assert_close(
                model.eval()(*args).kl_loss, joint.loss, atol=1e-6, rtol=1e-5
            )
            self.assertEqual(len(joint.accepted_tokens), 2)
        drafter.train()(*args).loss.backward()
        self.assertTrue(all(p.grad is None for p in drafter.predictor.parameters()))
        self.assertTrue(any(p.grad is not None for p in drafter.drafter.parameters()))

    def test_no_true_kvs_from_inside_the_block(self):
        target = self.trainer(objective="kl").teacher.target

        def run(ids, states=None):
            out = target.model(
                ids, attention_mask=self.mask, use_cache=True, output_hidden_states=True
            )
            if states is None:
                states = out.hidden_states[-6]
            replay = frozen_readout(
                target, 5, states, self.mask, out.past_key_values, 4
            )
            return replay, states, out.last_hidden_state

        replay, states, truth = run(self.ids)
        torch.testing.assert_close(replay[self.mask.bool()], truth[self.mask.bool()])
        # With fixed predicted states, true KV changes in block 1 may affect
        # block 2 but must be invisible to queries in block 1.
        changed = self.ids.clone()
        changed[:, 4:8] = 1
        other, _, _ = run(changed, states)
        torch.testing.assert_close(replay[:, :8], other[:, :8])
        self.assertFalse(torch.allclose(replay[0, 8:], other[0, 8:]))

    def test_kl_to_self_refine(self):
        hidden = self.trainer(**BRANCH)
        model = self.trainer(
            objective="kl", init_checkpoint=self.export(hidden), **BRANCH
        )
        args = self.ids, self.mask, self.prompt
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        for _ in range(2):
            optimizer.zero_grad()
            out = model(*args)
            torch.testing.assert_close(out.loss, out.kl_loss)
            out.loss.backward()
            optimizer.step()
        self.assertGreater(model.predictor.transformer.qkv.weight.grad.norm(), 0)
        self.assertTrue(all(p.grad is None for p in model.teacher.parameters()))
        self.assertTrue(all(k.startswith("predictor.") for k in model.state_dict()))
        path = self.export(model)
        loaded = load_hidden_state_predictor(path)
        self.assertEqual(loaded.transformer.heads, 2)
        torch.testing.assert_close(loaded.state_dict(), model.predictor.state_dict())
        drafter = SEEDJacobiForcing(
            **self.settings,
            max_seq_length=16,
            mask_token_id=1,
            predictor_checkpoint=path,
            train_predictor=True,
            num_steps=3,
            lora_rank=4,
            lora_alpha=8,
        )
        # Zero-update LoRA must give the same logits and KL as the frozen replay.
        with torch.no_grad():
            reference = model.eval()(*args)
            joint = drafter.eval()(*args)
            torch.testing.assert_close(
                reference.kl_loss, joint.loss, atol=1e-6, rtol=1e-5
            )
            self.assertEqual(len(joint.accepted_tokens), 3)
        drafter.train()(*args).loss.backward()
        self.assertGreater(drafter.predictor.transformer.qkv.weight.grad.norm(), 0)
        self.assertTrue(
            any(
                p.grad is not None and p.grad.norm() > 0
                for p in drafter.drafter.parameters()
            )
        )
        self.assertTrue(all(p.grad is None for p in drafter.target.parameters()))
        self.assertIsNone(drafter._revision_anchor)

        # Revisions must shift by one within each block, including partial tails.
        with torch.no_grad():
            drafter.eval()
            tokens = torch.randint(0, 73, (2, 3, 4))
            context = torch.randn(2, 3, 32)
            embed = drafter.target.model.embed_tokens
            states = drafter._draft_states(embed(tokens), context).reshape(2, 12, 32)[
                :, :10
            ]
            for _ in range(2):
                drafts = torch.randint(0, 73, (2, 10))
                states = drafter._revised_states(states, drafts, 4)
                tokens[:, :, 1:] = F.pad(drafts, (0, 2)).reshape(2, 3, 4)[:, :, :3]
                expected = loaded.block_states(embed(tokens), context).reshape(
                    2, 12, 32
                )[:, :10]
                torch.testing.assert_close(states, expected)

    def test_optional_hidden_loss_ignores_corrupted_positions(self):
        model = self.trainer(
            objective="kl", fully_noised_prob=1, kl_hidden_weight=0.2, **BRANCH
        ).eval()
        out = model(self.ids, self.mask, self.prompt)
        torch.testing.assert_close(out.loss, out.kl_loss + 0.2 * out.hidden_loss)
        # Only x_3 -> x_4 is supervised. x_3 is noisy in every block of this batch.
        prompt = torch.ones_like(self.ids)
        prompt[:, 4] = 0
        out = model(self.ids, self.mask, prompt)
        torch.testing.assert_close(out.loss, out.kl_loss)
        self.assertIsNone(out.hidden_loss)
        self.assertIsNone(out.relative_error)
        out.loss.backward()
        self.assertGreater(model.predictor.w2.weight.grad.norm(), 0)


if __name__ == "__main__":
    unittest.main()
