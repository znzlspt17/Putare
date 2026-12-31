from types import SimpleNamespace
import torch

from experiments.dense31b.calibration import calibrate_mlp, calibrate_mlp_layerwise, tokenized_sha256
from experiments.dense31b.delta import DeltaStore


def test_layerwise_order_and_resume(monkeypatch, tmp_path):
    import experiments.dense31b.calibration as module
    events = []
    class Runtime:
        model = SimpleNamespace(config=SimpleNamespace(num_hidden_layers=2))
        def prepare_layerwise(self, batches): events.append('prepare'); return object()
        def capture_layerwise(self, state, layer, names):
            events.append(('capture', layer, tuple(names)))
            return {name: [torch.ones(2, 128)] for name in names}
        def advance_layerwise(self, state, layer): events.append(('advance', layer))
        def replace_projection(self, layer, name, *args, **kwargs): events.append(('replace', layer, name))
        def read_tensor(self, name): return torch.ones(2,128)
    def fake_quant(weight, samples, **kwargs):
        return torch.zeros(2,32,dtype=torch.uint8), torch.ones(2,2), torch.ones(128,dtype=torch.int8)
    monkeypatch.setattr(module, 'quantize_projection', fake_quant)
    base=tmp_path/'base'; base.write_bytes(b'base')
    settings={'group':64,'tile_width':64,'row_chunk':2,'damp':.01,'seed':0,'tokenized_sha256':tokenized_sha256([[1,2]])}
    store=DeltaStore.create(tmp_path/'delta',base,'a'*64,settings)
    batches=[{'input_ids':torch.tensor([[1,2]]),'attention_mask':torch.ones(1,2,dtype=torch.long)}]
    calibrate_mlp_layerwise(Runtime(),batches,store,device='cpu')
    assert store.completed_layers == [0,1]
    assert events.index(('replace',0,'up_proj')) < events.index(('capture',0,('down_proj',)))
    assert events.index(('replace',0,'down_proj')) < events.index(('advance',0)) < events.index(('capture',1,('gate_proj','up_proj')))
    events.clear()
    calibrate_mlp_layerwise(Runtime(),batches,store,device='cpu')
    assert not any(isinstance(x,tuple) and x[0]=='capture' for x in events)
    assert [('advance',0),('advance',1)] == [x for x in events if isinstance(x,tuple) and x[0]=='advance']


def test_public_entry_uses_layerwise_when_available(monkeypatch):
    import experiments.dense31b.calibration as module
    runtime = SimpleNamespace(prepare_layerwise=lambda *a: None, capture_layerwise=lambda *a: None,
                              advance_layerwise=lambda *a: None)
    calls = []
    monkeypatch.setattr(module, 'calibrate_mlp_layerwise', lambda *a, **k: calls.append((a,k)))
    calibrate_mlp(runtime, ['batch'], 'store', device='cpu')
    assert calls == [((runtime, ['batch'], 'store'), {'device': 'cpu', 'progress': None})]
