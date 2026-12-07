"""Sanity checks for the ConvLSTM cell option and the window-aligned precipitation split."""
import numpy as np, torch
from src.models.PredRNN import VarDepthPredRNN, PredRNNRouted
from src.dataset_processing import create_dataloaders


def test_aligned_split():
    data = np.arange(3000, dtype=np.float32)[:, None, None] * np.ones((1, 4, 4), np.float32)
    tgt = {}
    for w in (6, 12, 18):
        loaders = create_dataloaders(data, 8, w, 4, 0.7, 0.15, align_window=18)
        tgt[w] = [[int(ds[i][1][0, 0, 0]) for i in range(len(ds))] for ds in (l.dataset for l in loaders)]
        for ds in (l.dataset for l in loaders):             # input ends right before the target
            X, y = ds[0]
            assert X.shape[0] == w and X[-1, -1, 0, 0] + 1 == y[0, 0, 0]
    assert tgt[6] == tgt[12] == tgt[18], "targets differ across windows"
    for w in (6, 18):                                        # align == window -> default split
        a = [l.dataset.indices for l in create_dataloaders(data, 8, w, 4, 0.7, 0.15)]
        b = [l.dataset.indices for l in create_dataloaders(data, 8, w, 4, 0.7, 0.15, align_window=w)]
        assert a == b
    print("aligned split OK:", [len(t) for t in tgt[6]], "samples per split")


@torch.no_grad()
def test_convlstm_routing():
    torch.manual_seed(0)
    sched = [1, 3, 2, 6, 1, 4]
    r = PredRNNRouted(8, 16, 6, 1, window=6, ksize=5, tensor_shape=(16, 16), collapse_out=True, cell="convlstm")
    r.router.warm_start(sched, 50.0)                         # huge margin -> one-hot even with Gumbel noise
    r.router.set_temperature(0.1)
    v = VarDepthPredRNN(8, 16, 6, 1, ksize=5, tensor_shape=(16, 16), collapse_out=True, cell="convlstm")
    v.load_state_dict({k: t for k, t in r.state_dict().items() if not k.startswith(("router.", "depth_values"))})
    v.set_encode_depths(sched)
    X = torch.rand(3, 6, 8, 16, 16)
    r.eval(); v.eval()
    out_fast, out_ref = r(X), v(X)
    r.train(); out_ste = r(X)
    assert torch.allclose(out_fast, out_ref, atol=1e-6), (out_fast - out_ref).abs().max()
    assert torch.allclose(out_ste, out_ref, atol=1e-5), (out_ste - out_ref).abs().max()
    print("convlstm routed == hand-set schedule (eval and STE train path) OK")


def test_stlstm_checkpoint_loads():
    sd = torch.load("checkpoints/precip_posrerun_7015_L6_s0.pt", map_location="cpu")
    PredRNNRouted(8, 64, 6, 1, window=6, tensor_shape=(128, 128), collapse_out=True).load_state_dict(sd)
    print("existing ST-LSTM checkpoint loads strictly OK")


if __name__ == "__main__":
    test_aligned_split(); test_convlstm_routing(); test_stlstm_checkpoint_loads()
