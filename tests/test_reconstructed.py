"""Numerical invariants and real five-type training/activation/inference integration."""
import base64
import importlib.util
import io
import json
import math
import subprocess
import sys
import threading
import time
import unittest
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from http.server import ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from core import ROOT, load_config, run_models, status
from model_registry import registry
from training_service import TrainingService, parameters
from test_training import temporary_workspace
from server import Handler, MODEL_LOCK

HAS_TORCH = importlib.util.find_spec('torch') is not None


class ReconstructedTests(unittest.TestCase):
    def test_registration_and_parameter_limits(self):
        types = registry({})
        self.assertEqual(len(types), 5)
        for key in ('mdn_high_reflection', 'response_residual_aux'):
            self.assertTrue((Path(types[key]['runtime_dir']) / 'engine.py').is_file())
        for key, value in [('mdn_components', 0), ('ensemble_size', 17), ('baseline_grid', 1),
                           ('residual_limit', 0), ('aux_weight', -1), ('high_reflection_weight', float('nan'))]:
            with self.assertRaises(ValueError):
                parameters({'parameters': {key: value}}, {})

    @unittest.skipUnless(HAS_TORCH, 'PyTorch required for numerical tests')
    def test_mdn_density_sampling_and_residual_aux_gradients(self):
        code = r'''
import sys, torch
sys.path.insert(0, sys.argv[1])
from reconstructed_runtime.networks import MixtureDesigner, ResponseResidualAux, response_baseline
torch.set_num_threads(1)
cfg=dict(input_mean=[0.,0.],input_std=[1.,1.],width=16,mdn_components=5,
         ensemble_size=3,residual_limit=.25)
m=MixtureDesigner(cfg)
# A standard logistic-normal in each component integrates to one on (0,1)^2.
with torch.no_grad():
    for p in m.parameters(): p.zero_()
    m.fc_sigma.bias.fill_(torch.logit(torch.tensor((1.-.03)/1.97)).item())
axis=(torch.arange(350)+.5)/350
y=torch.cartesian_prod(axis,axis); x=torch.zeros_like(y)
integral=m.log_prob(x,y).exp().mean()
assert abs(integral.item()-1)<.01, integral
x=torch.tensor([[0.,0.],[.9,-.1]])
g=lambda: torch.Generator().manual_seed(7)
a=m.sample(x,19,g()); b=m.sample(x,19,g())
assert torch.equal(a,b) and a.shape==(2,19,2) and torch.isfinite(a).all()
assert (a>0).all() and (a<1).all()
loss=-m.log_prob(x,torch.tensor([[0.,1.],[.2,.8]])).mean()
choices,prob=m.regularization_choices(x)
(loss+(choices.square().sum(-1)*prob).sum()).backward()
assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
r=ResponseResidualAux(cfg)
baseline=torch.tensor([[0.,1.],[.5,.5]])
pred,aux=r(x,baseline)
assert pred.shape==(2,3,2) and (pred>=0).all() and (pred<=1).all()
assert aux.norm(dim=-1).max()<=1
assert (pred-baseline[:,None,:]).abs().max()<=.250001
((pred-.3).square().mean()+(aux-.1).square().mean()).backward()
assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in r.parameters())
def known_response(context,lengths): return lengths-torch.tensor([.25,.75])
initial=response_baseline(known_response,x,5)
assert torch.allclose(initial,torch.tensor([[.25,.75],[.25,.75]]))
print('density, deterministic sampling, finite gradients, bounded outputs and baseline optimum passed')
'''
        result = subprocess.run([sys.executable, '-B', '-c', code, str(ROOT / 'models')],
                                capture_output=True, text=True, timeout=90)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    @unittest.skipUnless(HAS_TORCH, 'PyTorch required for end-to-end training')
    def test_five_types_train_activate_compare_export(self):
        with temporary_workspace() as temp:
            folder = Path(temp)
            config_path = folder / 'models.json'
            config_path.write_text(json.dumps({'python_executable': sys.executable, 'device': 'cpu',
                'models': [{'id': 'existing', 'type': 'residual_mlp', 'checkpoint': 'missing.pt'}],
                'evaluation_model': 'existing', 'flow_candidates': 7, 'seed': 42, 'threads': 1,
                'timeout_seconds': 90, 'require_same_training_data': True}), encoding='utf-8')
            rows = ['mag0,deg0,L1,L2,matched_mag,matched_deg,group_id']
            # Deliberately synthetic: verifies software flow, not experimental accuracy.
            for i in range(40):
                rows.append(f'{.1+.02*i},{-170+8*i},{20+12*math.sin(i)},{30+9*math.cos(i)},.15,{i*7},g{i}')
            types = list(registry({}))
            service = TrainingService(config_path, MODEL_LOCK, folder / 'jobs')
            http = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
            http.config_path = str(config_path)
            http.training = service
            thread = threading.Thread(target=http.serve_forever, daemon=True)
            thread.start()
            url = f'http://127.0.0.1:{http.server_port}'

            def post(path, payload):
                request = urllib.request.Request(url + path,
                    data=json.dumps(payload).encode('utf-8'),
                    headers={'Content-Type': 'application/json'})
                with urllib.request.urlopen(request, timeout=120) as response:
                    body = response.read()
                    return json.loads(body) if 'application/json' in response.headers['Content-Type'] else body

            try:
                post('/api/training/start', {'filename': 'synthetic_smoke.csv',
                    'content_base64': base64.b64encode(('\n'.join(rows)).encode()).decode(),
                    'models': [{'id': key, 'type': key, 'label': key} for key in types],
                    'parameters': {'epochs': 2, 'surrogate_epochs': 2, 'patience': 2, 'width': 16,
                        'surrogate_width': 16, 'blocks': 1, 'layers': 2, 'batch_size': 16,
                        'threads': 1, 'ensemble_size': 3, 'baseline_grid': 5}})
                deadline = time.monotonic() + 240
                while service.snapshot()['status'] in ('preparing', 'training') and time.monotonic() < deadline:
                    service.thread.join(.2)
                job = service.snapshot()
                self.assertEqual(job['status'], 'completed', job.get('logs'))
                post('/api/training/activate', {'job_id': job['id']})
                config = load_config(config_path)
                self.assertEqual(len(config['models']), 5)
                self.assertEqual(len(status(config)['model_types']), 5)
                request = {'records': [{'mag': .4, 'deg': 60}, {'mag': .8, 'deg': -80}],
                           'model_ids': types, 'evaluation_model': 'residual_mlp'}
                bundle = post('/api/predict', request)
                self.assertEqual(len(bundle['predictions']), 10)
                self.assertEqual(bundle['training_comparison_verification'], 'identical_prepared_archive')
                self.assertTrue(all(p['evaluator']=='residual_mlp' for p in bundle['predictions']))
                for p in bundle['predictions']:
                    self.assertEqual(set(p), set(bundle['predictions'][0]))
                    self.assertEqual(p['length_unit'], 'deg')
                    self.assertTrue(all(math.isfinite(p[key]) for key in
                        ('L1', 'L2', 'estimated_matched_mag', 'estimated_matched_deg',
                         'estimated_matched_real', 'estimated_matched_imag')))
                    self.assertGreaterEqual(p['estimated_matched_mag'], 0)
                    self.assertLessEqual(p['estimated_matched_mag'], 1)
                    self.assertAlmostEqual(p['estimated_matched_mag']**2, p['estimated_reflected_power_ratio'], places=6)
                    self.assertAlmostEqual(p['estimated_matched_mag']**2,
                        p['estimated_matched_real']**2 + p['estimated_matched_imag']**2, places=6)
                single = run_models(config, {'records': request['records'][:1],
                    'model_ids': ['mdn_high_reflection'], 'evaluation_model': 'mdn_high_reflection'})
                self.assertEqual(len(single['predictions']), 1)
                pair_request = {'records': request['records'][:1],
                    'model_ids': types[-2:], 'evaluation_model': 'response_residual_aux'}
                pair = post('/api/predict', pair_request)
                repeated = run_models(config, pair_request)
                self.assertEqual(pair['predictions'], repeated['predictions'])
                self.assertEqual({p['candidate_count'] for p in pair['predictions']}, {5, 7})
                waveforms = [{'run_id': bundle['run_id'], 'sample_id': 1, 'scenario_id': 'smoke',
                    'model_id': key, 'time_s': i/100, 'power_w': 1000, 'target_w': 1000}
                    for key in types for i in range(101)]
                analysis = post('/api/analyze-waveforms', {'rows': waveforms, 'model_ids': types, 'expected_run_id': bundle['run_id']})
                self.assertEqual(len(analysis['metrics']), 5)
                bundle['waveform_analysis'] = analysis
                exported = post('/api/export', bundle)
                with zipfile.ZipFile(io.BytesIO(exported)) as workbook:
                    sheet = ET.fromstring(workbook.read('xl/worksheets/sheet1.xml'))
                    namespace = {'s': 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
                    rows = sheet.findall('s:sheetData/s:row', namespace)
                    self.assertEqual(len(rows), 11)
                    values = [''.join(cell.itertext()) for cell in sheet.findall('.//s:t', namespace)]
                    for model_id in types:
                        self.assertIn(model_id, values)
            finally:
                service.shutdown()
                http.shutdown()
                http.server_close()
                thread.join()


if __name__ == '__main__':
    unittest.main()
