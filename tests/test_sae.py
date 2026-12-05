import torch

from hypothesaes.sae import SparseAutoencoder, load_model


def test_tied_sae_uses_one_transposed_weight(tmp_path):
    sae = SparseAutoencoder(
        input_dim=4,
        m_total_neurons=6,
        k_active_neurons=2,
        tie=True,
        device="cpu",
    )
    sample = torch.randn(8, 4)
    sae.initialize_weights_(sample)

    assert torch.equal(sae.encoder.weight, sae.decoder.weight.T)
    assert (
        sae.encoder.weight.untyped_storage().data_ptr()
        == sae.decoder.weight.untyped_storage().data_ptr()
    )

    reconstruction, _ = sae(sample)
    reconstruction.square().mean().backward()
    assert sae.decoder.weight.grad is not None
    assert sum(parameter is sae.decoder.weight for parameter in sae.parameters()) == 1

    checkpoint = tmp_path / "tied-sae.pt"
    sae.save(str(checkpoint))
    loaded = load_model(str(checkpoint), device="cpu")
    assert loaded.tie
    assert torch.equal(loaded.encoder.weight, loaded.decoder.weight.T)


def test_sae_weights_are_untied_by_default():
    sae = SparseAutoencoder(
        input_dim=4,
        m_total_neurons=6,
        k_active_neurons=2,
        device="cpu",
    )

    assert not sae.tie
    assert sae.encoder.weight.untyped_storage().data_ptr() != (
        sae.decoder.weight.untyped_storage().data_ptr()
    )


def test_get_feature_bags_returns_decoder_vectors_for_topk_neurons():
    sae = SparseAutoencoder(
        input_dim=3,
        m_total_neurons=4,
        k_active_neurons=2,
        device="cpu",
    )
    with torch.no_grad():
        sae.encoder.weight.copy_(
            torch.tensor(
                [
                    [1.0, 0.0, 0.0],
                    [0.0, 2.0, 0.0],
                    [0.0, 0.0, 3.0],
                    [0.1, 0.1, 0.1],
                ]
            )
        )
        sae.decoder.weight.copy_(
            torch.tensor(
                [
                    [10.0, 20.0, 30.0, 40.0],
                    [11.0, 21.0, 31.0, 41.0],
                    [12.0, 22.0, 32.0, 42.0],
                ]
            )
        )

    samples = torch.tensor([[1.0, 2.0, 3.0], [3.0, 1.0, 2.0]])
    bags = sae.get_feature_bags(samples.tolist(), batch_size=1, show_progress=False)
    expected = sae.decoder.weight.T[torch.tensor([[2, 1], [2, 0]])]

    assert bags.shape == (2, 2, 3)
    assert torch.equal(bags, expected)

    activations = sae.get_activations(
        samples.numpy(), batch_size=1, show_progress=False
    )
    assert activations.shape == (2, 4)
