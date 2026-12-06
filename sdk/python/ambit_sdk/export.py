"""Export fixed-shape CPU float32 models into immutable Ambit packages."""
import copy
import re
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


def export_package(model, inputs, destination, *, name, task, cases=None, profile="end_to_end", model_card=None, input_semantics=None):
    """Export an eval CPU model. Inputs map ordered graph names to tensors.

    The model is deep-copied; caller weights, devices, modes and inputs are preserved.
    profile may be end_to_end or feature_only; model_card supplies author provenance.
    Output convention: (values: float32, valid: bool[B]). A task schema describes
    values. No model class names are hardcoded in the runtime.
    """
    import onnx
    import onnxruntime as ort
    if not isinstance(name, str) or not name.strip() or not isinstance(task, dict):
        raise ValueError('name must be nonempty and task must be an object')
    if profile not in ('end_to_end', 'feature_only'):
        raise ValueError('unsupported package profile')
    if not isinstance(inputs, dict) or not inputs or any(not isinstance(k, str) or not k or '\x00' in k for k in inputs):
        raise ValueError('inputs must be a nonempty mapping of graph names to tensors')
    cases = {} if cases is None else cases
    if not isinstance(cases, dict) or 'normal' in cases:
        raise ValueError('cases must be a mapping; normal is reserved')
    for key in cases:
        if not isinstance(key, str) or not re.fullmatch(r'[A-Za-z0-9_-]+', key):
            raise ValueError('case names must contain only letters, digits, underscores or hyphens')
    all_cases = {'normal': inputs, **cases}
    for case in all_cases.values():
        if not isinstance(case, dict) or set(case) != set(inputs):
            raise ValueError('each case must contain exactly the declared inputs')
        for key, value in case.items():
            if not isinstance(value, torch.Tensor) or value.dtype not in (torch.float32, torch.bool, torch.int64):
                raise ValueError('inputs must be float32, bool or int64 tensors')
            if not 1 <= value.ndim <= 6 or any(d < 1 for d in value.shape) or value.numel() > 1048576:
                raise ValueError('input shape exceeds the fixed-shape profile')
            if value.shape != inputs[key].shape or value.dtype != inputs[key].dtype:
                raise ValueError('case shapes and dtypes must match the export inputs')
            if not torch.isfinite(value).all():
                raise ValueError('serialized inputs must be finite, including padding')
    # Isolate user tensors, including autograd history and in-place model code.
    all_cases = {case_name: {key: value.detach().cpu().clone() for key, value in case.items()}
                 for case_name, case in all_cases.items()}
    inputs = all_cases['normal']
    destination = Path(destination).absolute()
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f'Refusing to overwrite {destination}')
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix='.ambit-export-', dir=destination.parent))
    try:
        model = copy.deepcopy(model).cpu().eval()
        samples = tuple(v.detach().cpu() for v in inputs.values())
        graph = temporary / 'pipeline.onnx'
        torch.onnx.export(model, samples, str(graph), input_names=list(inputs), output_names=['values', 'valid'], opset_version=18, dynamo=False)
        loaded = onnx.load(str(graph), load_external_data=False)
        onnx.checker.check_model(loaded)
        session = ort.InferenceSession(str(graph), providers=['CPUExecutionProvider'])
        # Export may eliminate unused quality inputs; use actual graph inputs.
        active_names = [item.name for item in session.get_inputs()]
        specifications = {key: {k: v for k, v in tensor_json(inputs[key]).items() if k != 'data'} for key in active_names}
        if input_semantics is not None:
            from .package import validate_semantics
            validate_semantics(input_semantics, specifications)
        for case_name, case in all_cases.items():
            with torch.no_grad():
                expected = model(*(case[key].cpu() for key in inputs))
            if not isinstance(expected, (tuple, list)) or len(expected) != 2:
                raise ValueError('model must return (float32 values, bool valid[B])')
            values, valid = expected
            if values.dtype != torch.float32 or valid.dtype != torch.bool or valid.ndim != 1 or values.ndim < 1 or values.shape[0] != valid.shape[0]:
                raise ValueError('model must return (float32 values, bool valid[B]) with a shared batch')
            if not torch.isfinite(values).all():
                raise ValueError('model outputs must be finite')
            actual = session.run(None, {key: case[key].cpu().numpy() for key in active_names})
            np.testing.assert_allclose(actual[0], expected[0].numpy(), atol=1e-5, rtol=1e-4)
            np.testing.assert_array_equal(actual[1], expected[1].numpy())
            request = {'inputs': {key: tensor_json(case[key]) for key in active_names}}
            if input_semantics is not None:
                request['semantics'] = input_semantics
            (temporary / f'{case_name}.request.json').write_text(json.dumps(request, allow_nan=False) + '\n')
            (temporary / f'{case_name}.expected.json').write_text(json.dumps({'values': tensor_json(expected[0]), 'valid': tensor_json(expected[1])}, allow_nan=False) + '\n')
        card = model_card if model_card is not None else f'# {name}\n\nTask: {task}\n\nEvaluation and training provenance: not supplied by the model author.\nCPU float32; fixed input shapes; ONNX opset 18.\n'
        (temporary / 'MODEL_CARD.md').write_text(card, encoding='utf-8')
        artifacts = [{'path': p.name, 'size_bytes': p.stat().st_size, 'sha256': hashlib.sha256(p.read_bytes()).hexdigest()} for p in sorted(temporary.iterdir())]
        normal = session.run(None, {key: inputs[key].cpu().numpy() for key in active_names})
        manifest = {
            'package_format_version': '0.2', 'name': name, 'package_version': '0.1.0',
            'profile': profile, 'graph': graph.name, 'opset': 18, 'artifacts': artifacts,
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
        if input_semantics is not None:
            manifest['package_format_version'] = '0.3'
            manifest['input_semantics'] = input_semantics
        (temporary / 'manifest.json').write_text(json.dumps(manifest, indent=2, allow_nan=False) + '\n')
        from .package import validate_package
        validate_package(temporary)
        temporary.rename(destination)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return destination
