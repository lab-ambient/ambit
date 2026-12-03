"""Export fixed-shape CPU float32 models into immutable Ambit packages."""
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import numpy as np
import torch


def tensor_json(tensor):
    tensor = tensor.detach().cpu()
    dtype = {torch.float32: 'float32', torch.bool: 'bool', torch.int64: 'int64'}[tensor.dtype]
    return {'dtype': dtype, 'shape': list(tensor.shape), 'data': tensor.reshape(-1).tolist()}


def export_package(model, inputs, destination, *, name, task, cases=None):
    """Export an eval CPU model. Inputs map ordered graph names to tensors.

    Output convention: (values: float32, valid: bool[B]). A task schema describes
    values. No model class names are hardcoded in the runtime.
    """
    import onnx
    import onnxruntime as ort
    destination = Path(destination).absolute()
    if destination.exists():
        raise FileExistsError(f'Refusing to overwrite {destination}')
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix='.ambit-export-', dir=destination.parent))
    try:
        model = model.cpu().eval()
        samples = tuple(v.detach().cpu() for v in inputs.values())
        graph = temporary / 'pipeline.onnx'
        torch.onnx.export(model, samples, str(graph), input_names=list(inputs), output_names=['values', 'valid'], opset_version=18, dynamo=False)
        loaded = onnx.load(str(graph), load_external_data=False)
        onnx.checker.check_model(loaded)
        session = ort.InferenceSession(str(graph), providers=['CPUExecutionProvider'])
        # Export may eliminate unused quality inputs; use actual graph inputs.
        active_names = [item.name for item in session.get_inputs()]
        specifications = {key: {k: v for k, v in tensor_json(inputs[key]).items() if k != 'data'} for key in active_names}
        all_cases = {'normal': inputs, **(cases or {})}
        for case_name, case in all_cases.items():
            with torch.no_grad():
                expected = model(*(case[key].cpu() for key in inputs))
            actual = session.run(None, {key: case[key].cpu().numpy() for key in active_names})
            np.testing.assert_allclose(actual[0], expected[0].numpy(), atol=1e-5, rtol=1e-4)
            np.testing.assert_array_equal(actual[1], expected[1].numpy())
            request = {'inputs': {key: tensor_json(case[key]) for key in active_names}}
            (temporary / f'{case_name}.request.json').write_text(json.dumps(request, allow_nan=False) + '\n')
            (temporary / f'{case_name}.expected.json').write_text(json.dumps({'values': tensor_json(expected[0]), 'valid': tensor_json(expected[1])}, allow_nan=False) + '\n')
        (temporary / 'MODEL_CARD.md').write_text(f'# {name}\n\nSynthetic engineering example. Not validated on real-world sensing data.\nTask: {task}\nCPU float32; fixed input shapes; ONNX opset 18.\n')
        artifacts = [{'path': p.name, 'size_bytes': p.stat().st_size, 'sha256': hashlib.sha256(p.read_bytes()).hexdigest()} for p in sorted(temporary.iterdir())]
        normal = session.run(None, {key: inputs[key].cpu().numpy() for key in active_names})
        manifest = {
            'package_format_version': '0.2', 'name': name, 'package_version': '0.1.0',
            'profile': 'end_to_end', 'graph': graph.name, 'opset': 18, 'artifacts': artifacts,
            'inputs': specifications,
            'outputs': {key: {'dtype': 'bool' if array.dtype == np.bool_ else 'float32', 'shape': list(array.shape)} for key, array in zip(['values', 'valid'], normal)},
            'modality_registry': {'note': 'Input names are stable graph bindings; masks are explicit inputs.'},
            'preprocessing': {'mode': 'in_graph'},
            'runtime_compatibility': {'api': '0.2', 'backend': 'onnxruntime', 'minimum_version': '1.23.2'},
            'resources': {'max_tensor_elements': 1048576, 'max_request_bytes': 16777216},
            'temporal_policy': {'mode': 'prealigned_window', 'note': 'Caller must provide synchronized windows; no automatic clock alignment.'},
            'task': task,
            'validation': {'cases': list(all_cases), 'atol': 1e-5, 'rtol': 1e-4},
        }
        (temporary / 'manifest.json').write_text(json.dumps(manifest, indent=2, allow_nan=False) + '\n')
        temporary.rename(destination)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return destination
