import numpy as np
import run_predmask as R


def test_predict_choice_signature_has_no_gt():
    import inspect
    assert list(inspect.signature(R.predict_choice).parameters) == ["predictor", "depth", "mask", "K"]


def test_prediction_worker_observes_then_predicts_then_reads_gt(monkeypatch, tmp_path):
    """Execute the real worker with fakes to verify call order and inputs."""
    events = []
    mask = np.ones((4,4), bool); depth = np.zeros((4,4), np.float32); K = np.eye(3)
    monkeypatch.setattr(R, "R", tmp_path)
    mp = tmp_path / "eval/pred_masks"; mp.mkdir(parents=True)
    (mp / "k.png").write_bytes(b"x")
    class FakePred:
        diameter = 100.0
        def __init__(self, obj, weights=None): self.obj=obj; self.weights=weights
        def predict(self, d, m, k, **kw):
            events.append("predict")
            assert d.shape == depth.shape and m.shape == mask.shape
            assert np.array_equal(m, mask)
            return {"n_ppf":1,"ranks":[1],"choice":{"ppf_rank":1,"stage":"robust","score":0.9,"model_to_camera_mm":np.eye(4).tolist()},"predict_s":0.01}
    def obs(scene,image,index=None,mask_file=None):
        events.append("observation"); assert mask_file is not None and index is None
        return depth, mask, K
    def frm(r):
        events.append("frame"); return depth, mask, K, np.eye(4)
    monkeypatch.setattr(R, "Predictor", FakePred)
    monkeypatch.setattr(R, "observation", obs)
    monkeypatch.setattr(R, "frame", frm)
    monkeypatch.setattr(R, "eval_data", lambda o: (None, lambda pose, gt: 1.0))
    row={"key":"k","scene":1,"object":1,"s":1,"i":2,"j":3,"o":1}
    got=R._work((1,[row],"pred"))
    assert events == ["observation", "predict", "frame"]
    assert got[0]["score"] == 0.9 and got[0]["hit"] == 1
