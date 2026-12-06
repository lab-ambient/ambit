"""Real model packages, declared semantic faults, and an equally checked ORT control."""
import copy
import hashlib
import json
import platform
import subprocess
from pathlib import Path

import numpy as np
import onnxruntime as ort
from ambit_sdk.package import validate_package
from ambit_sdk.semantics import bind_semantics

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
work = ROOT / 'artifacts/semantic-handoff-v1'
work.mkdir(exist_ok=False)
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
result = {'protocol_sha256':sha(HERE/'protocol.json'), 'platform':platform.platform(), 'runs':[]}
normalization = sha(ROOT/'artifacts/fusion-study-v2/normalization.npz')
for strategy in ('concat','gated','latent'):
    source = ROOT / f'artifacts/fusion-study-v2/ambit_{strategy}_dropout-seed-7/package'
    manifest = validate_package(source)
    semantic = {name:{'unit':'boolean' if spec['dtype']=='bool' else 'DSADS-dataset-native',
        'preprocessing_id':'identity' if spec['dtype']=='bool' else 'in-graph-normalization:'+normalization,
        'feature_schema_id':f'dsads:{name}:file-column-order-v1'} for name,spec in manifest['inputs'].items()}
    target = bind_semantics(source,work/strategy,semantic)
    session = ort.InferenceSession(str(source/manifest['graph']),providers=['CPUExecutionProvider'])
    subprocess.run([str(ROOT/'build/ambit_tensor_api_test'),str(target)],check=True,capture_output=True)
    record={'strategy':strategy,'graph_sha256':sha(source/manifest['graph']),'manifest_sha256':sha(target/'manifest.json'),'cases':[],'typed_conformance':'passed'}
    for case in manifest['validation']['cases']:
        request = json.loads((target/(case+'.request.json')).read_text())
        name = next(k for k,v in request['inputs'].items() if v['dtype']=='float32')
        variants={'valid':request}
        for field in ('unit','preprocessing_id','feature_schema_id'):
            bad=copy.deepcopy(request);bad['semantics'][name][field]='incompatible-declaration';variants['wrong_'+field]=bad
        bad=copy.deepcopy(request);bad.pop('semantics');variants['missing_semantics']=bad
        if case=='normal':
            bad=copy.deepcopy(request);bad['inputs'][name]['data']=[v*9.81 for v in bad['inputs'][name]['data']];variants['changed_values_unchanged_declaration']=bad
        for fault,body in variants.items():
            outcomes={};outputs={}
            for arm,package in [('legacy',source),('semantic',target)]:
                payload=copy.deepcopy(body)
                if arm=='legacy':payload.pop('semantics',None)
                path=work/'request.json';path.write_text(json.dumps(payload))
                proc=subprocess.run([str(ROOT/'build/ambit'),'run',str(package),'--input',str(path)],capture_output=True,text=True)
                outcomes[arm]='allowed' if proc.returncode==0 else 'refused'
                if proc.returncode==0:outputs[arm]=json.loads(proc.stdout)['outputs']['values']['data']
            try:
                # Independent declared-contract predicate plus ORT, using the
                # same names/shapes/types/finite checks rather than bare ORT.
                if body.get('semantics')!=semantic or set(body['inputs'])!=set(manifest['inputs']):raise ValueError('semantics')
                feed={}
                for key,spec in manifest['inputs'].items():
                    value=body['inputs'][key]
                    if value['shape']!=spec['shape'] or value['dtype']!=spec['dtype']:raise ValueError('shape')
                    arr=np.array(value['data'],dtype=spec['dtype']).reshape(spec['shape'])
                    if not np.isfinite(arr).all():raise ValueError('finite')
                    feed[key]=arr
                outputs['checked_ort']=session.run(['values'],feed)[0].reshape(-1).tolist()
                outcomes['checked_ort']='allowed'
            except ValueError:outcomes['checked_ort']='refused'
            agrees=outcomes['semantic']==outcomes['checked_ort']
            difference=max(abs(a-b) for a,b in zip(outputs['semantic'],outputs['checked_ort'])) if 'semantic' in outputs else None
            record['cases'].append({'reference_case':case,'fault':fault,'outcomes':outcomes,'matched_control_agreement':agrees,'max_output_difference':difference})
            assert agrees and (difference is None or difference<1e-5)
    result['runs'].append(record)
    print(strategy,record['typed_conformance'],len(record['cases']),flush=True)
(HERE/'results.json').write_text(json.dumps(result,indent=2)+'\n')
