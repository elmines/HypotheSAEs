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
