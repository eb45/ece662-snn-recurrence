"""Spikes, event-driven SynOps and dense MACs for the supplied LIF/LTC CSNNs.

Keep this script in your hardware/evaluation folder; source files and trained
runs can stay elsewhere:
  python evaluate_efficiency.py --root /path/to/data --run /path/to/run \
      --model recurrent --model-file /path/to/project/recurrent_model.py \
      --data-file /path/to/project/dvs_data.py --amp

For the supplied feed-forward LTC CSNN, use --model ltc and point --model-file
to its models.py. Put the matching ltc.py beside that file, or use --ltc-file.

--data-file defaults to dvs_data.py beside this evaluator, or beside the
selected model file if there is no shared copy beside the evaluator. Sibling
helper modules remain importable; --import-dir DIR adds other helper folders.
Default output: <this script's folder>/efficiency/<run name>_<model>_<UTC time>/.
Each default output folder is unique. --out selects an explicit output folder.
Relative input paths and an explicit --out are relative to the shell's current
directory, while the default output is always beside this script.

Scope: the supplied Conv-BN-LIF-MaxPool CSNN, RecurrentCSNN and feed-forward
LTCConvCell/LTCDenseCell CSNN. LIF emission is before pooling; the supplied
LTC variants may pool before or after spiking. Post-spike pooling is observed
at its input when it receives the cell's current spk tensor; otherwise activity
is counted at the neuron or LTC-cell output, before later pooling/voting. Synaptic processing
is counted at the actual Conv2d/Linear INPUT (after intervening pooling).
A recurrent spike contributes only when fed through rec(s) at the next step:
initial feedback zeros cost zero event SynOps, and final spikes do not create
an unexecuted T+1 feedback operation. Feedback weights count even when frozen.

SynOps use structural connections, including weights numerically equal to
zero (no pruning assumed). Conv SynOps exclude padded virtual inputs and
respect stride, dilation and groups. No fanout is charged for output spikes
without an observed downstream weighted layer. Per-layer counters include all
actual calls, with both FF and feedback processing.

First-layer event-count frames are treated as dense inputs: report conventional
MACs separately (including kernel padding positions, one MAC per weight/output
position/time step). The two continuous-valued LTC gates per cell are counted
separately as gate_dense_macs, including their state-dependent inputs. The
simplified ElementwiseGate contributes two weighted terms (MAC equivalents)
per neuron per call: one input weight and one state weight. Its bias and
sigmoid are excluded, as for the dense gates. Dense
gate work is NOT reported as spike-driven SynOps. total_dense_macs is the sum
of input_dense_macs and gate_dense_macs; MACs and SynOps are not added together.
Do not equate sensor event counts to neuron spikes. Biases, BN, pooling,
voting, sigmoid, routing, elementwise neuron/state updates and memory accesses
are NOT included in SynOps/MACs. These metrics are not hardware energy in joules
and are not counts of the dense operations actually executed on a GPU.

Run metadata in final.json supplies architecture args, T and late readout.
--model-kwargs overrides architecture args. Always check printed config.
The optional transform argument to evaluate_efficiency can insert gaps.
No model or checkpoint is modified. Test coverage, loader ordering, expected
neuron/weighted-layer paths and readout bounds are validated. Missing run
metadata requires explicit --T, --readout-last and --model-kwargs settings.
"""

import argparse
import csv
import importlib
import importlib.util
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from torch.utils.data import DataLoader, SequentialSampler, BatchSampler

import torch
import torch.nn as nn
import torch.nn.functional as F
from spikingjelly.activation_based import functional, neuron


def is_ltc_cell(module):
    return type(module).__name__ in ('LTCConvCell', 'LTCDenseCell')


def is_elementwise_gate(module):
    return type(module).__name__ == 'ElementwiseGate'


def validate_elementwise_gate(module, features, path):
    """Accept the supplied two-input elementwise gate with three parameter vectors."""
    expected = {'input_weight', 'state_weight', 'bias'}
    parameters = dict(module.named_parameters(recurse=False))
    if set(parameters) != expected or any(module.children()):
        raise ValueError(f'{path}: expected ElementwiseGate with only {sorted(expected)}.')
    if any(tuple(value.shape) != (features,) for value in parameters.values()):
        raise ValueError(f'{path}: ElementwiseGate parameters must have shape ({features},).')


class SpikeCounter:
    """Reduce spikes immediately to one integer counter per layer and clip."""

    def __init__(self, model):
        self.handles = []
        self.layers = {}
        self.active = False
        nodes = [(name, module) for name, module in model.named_modules()
                 if isinstance(module, neuron.BaseNode) or is_ltc_cell(module)]
        if not nodes:
            raise ValueError('No supported spiking neuron modules found.')
        for name, module in nodes:
            if getattr(module, 'step_mode', 's') not in ('s', 'm'):
                raise ValueError(f'Unsupported step_mode for {name}')
        for name, module in nodes:
            self.layers[name] = {'type': type(module).__name__,
                                 'observation': 'cell_spike_output' if is_ltc_cell(module) else 'output'}
            if type(module).__name__ == 'LTCConvCell':
                for child in module.children():
                    if isinstance(child, nn.MaxPool2d):
                        self.handles.append(child.register_forward_pre_hook(
                            self._pool_input_hook(name, module)))
            self.handles.append(module.register_forward_hook(self._output_hook(name)))

    def _pool_input_hook(self, name, cell):
        def hook(module, inputs):
            if self.active and inputs and inputs[0] is getattr(cell, 'spk', None):
                self._record(name, inputs[0], 's')
                self.prepool_calls[name] = self.prepool_calls.get(name, 0) + 1
                self.layers[name]['observation'] = 'cell_spikes_before_pooling'
        return hook

    def _output_hook(self, name):
        def hook(module, inputs, output):
            if not self.active:
                return
            prepool_calls = self.prepool_calls.pop(name, 0)
            if prepool_calls:
                if not isinstance(output, torch.Tensor) or prepool_calls != output.shape[0]:
                    raise ValueError(f'{name}: expected one post-spike pooling call per time step.')
                return
            # RecurrentLIF switches this child to single-step inside forward.
            # The supplied LTC cells loop internally and return [T,B,...].
            mode = 'm' if is_ltc_cell(module) else getattr(module, 'step_mode', 's')
            if mode not in ('s', 'm'):
                raise ValueError(f'{name}: unsupported step_mode {mode!r}')
            self._record(name, output, mode)
        return hook

    def start_batch(self, batch_size):
        self.batch_size = batch_size
        self.counts, self.opportunities, self.invalid = {}, {}, {}
        self.prepool_calls = {}
        self.active = True

    def _record(self, name, spikes, mode):
        if not self.active:
            return
        if not isinstance(spikes, torch.Tensor):
            raise TypeError(f'{name}: expected a binary spike tensor, got {type(spikes)}')
        spikes = spikes.detach()
        batch_dim = 1 if mode == 'm' else 0
        if spikes.ndim <= batch_dim or spikes.shape[batch_dim] != self.batch_size:
            raise ValueError(f'{name}: unexpected {tuple(spikes.shape)} for mode={mode}')
        by_clip = spikes.movedim(batch_dim, 0).reshape(self.batch_size, -1)
        counts = by_clip.sum(dim=1, dtype=torch.int64)
        invalid = ((spikes != 0) & (spikes != 1)).any()
        if name not in self.counts:
            self.counts[name] = counts
            self.invalid[name] = invalid
            self.opportunities[name] = by_clip.shape[1]
        else:
            self.counts[name] += counts
            self.invalid[name] |= invalid
            self.opportunities[name] += by_clip.shape[1]

    def finish_batch(self):
        self.active = False
        missing = self.layers.keys() - self.counts.keys()
        if missing:
            raise RuntimeError(f'No spikes observed for modules {sorted(missing)}. '
                               'Hooks may have been bypassed or modules are unused; audit the model.')
        for name, invalid in self.invalid.items():
            if invalid.item():
                raise ValueError(f'{name}: values are not binary spikes. '
                                 'Count at neuron emission, before pooling/voting/dropout.')
        return {name: count.cpu().tolist() for name, count in self.counts.items()}

    def close(self):
        self.active = False
        for handle in self.handles:
            handle.remove()


class SynapticCounter:
    """Count binary-input SynOps and separate dense input/LTC-gate MACs."""

    def __init__(self, model):
        self.handles, self.layers = [], {}
        self.active = False
        weighted = [(n, m) for n, m in model.named_modules()
                    if isinstance(m, (nn.Conv2d, nn.Linear)) or is_elementwise_gate(m)]
        ltc_cells = [(n, m) for n, m in model.named_modules() if is_ltc_cell(m)]
        first_layer = 'conv_stack.0.conv1_x' if ltc_cells else 'conv_stack.0'
        if not weighted or weighted[0][0] != first_layer:
            raise ValueError(f'Expected the supplied CSNN with first layer {first_layer}.')
        gate_paths = set()
        for name, cell in ltc_cells:
            suffixes = (('conv_tauM', 'conv_tauAdp') if type(cell).__name__ == 'LTCConvCell'
                        else ('layer1_tauM', 'layer1_tauAdp'))
            gate_paths.update(f'{name}.{suffix}' for suffix in suffixes)
        recurrent_paths = {n + '.rec' for n, m in model.named_modules()
                           if type(m).__name__ == 'RecurrentLIF'}
        for name, module in weighted:
            if isinstance(module, nn.Conv2d) and (module.padding_mode != 'zeros' or isinstance(module.padding, str)):
                raise ValueError('Only numeric zero-padded Conv2d is supported.')
            metric = ('input_dense_macs' if name == first_layer else
                      'gate_dense_macs' if name in gate_paths else
                      'recurrent_synops' if name in recurrent_paths else 'feedforward_synops')
            self.layers[name] = dict(type=type(module).__name__, metric=metric)
            if is_elementwise_gate(module):
                if name not in gate_paths:
                    raise ValueError(f'{name}: ElementwiseGate must be an LTC time-constant gate.')
                self.layers[name]['macs_per_neuron'] = 2
                hook = self._elementwise_gate_hook(name)
            else:
                hook = self._hook(name)
            self.handles.append(module.register_forward_hook(hook))

    def start_batch(self, batch_size):
        self.batch_size = batch_size
        self.counts, self.invalid = {}, {}
        self.active = True

    def _elementwise_gate_hook(self, name):
        def hook(module, inputs, output):
            if not self.active:
                return
            if len(inputs) != 2:
                raise ValueError(f'{name}: expected input and state tensors.')
            x, state = inputs
            if x.ndim not in (2, 3) or x.shape != state.shape or output.shape != x.shape:
                raise ValueError(f'{name}: expected matching [B,F] or [T,B,F] gate tensors.')
            steps, batch = (x.shape[:2] if x.ndim == 3 else (1, x.shape[0]))
            if batch != self.batch_size or x.shape[-1] != module.input_weight.numel():
                raise ValueError(f'{name}: unexpected gate batch or feature dimension.')
            counts = torch.full((batch,), 2 * steps * x.shape[-1],
                                dtype=torch.int64, device=x.device)
            if name not in self.counts:
                self.counts[name] = counts
            else:
                self.counts[name] += counts
        return hook

    def _hook(self, name):
        def hook(module, inputs, output):
            if not self.active:
                return
            x = inputs[0].detach()
            base_dims = 4 if isinstance(module, nn.Conv2d) else 2
            if x.ndim == base_dims + 1:
                steps, batch = x.shape[:2]
                flat = x.flatten(0, 1)
            elif x.ndim == base_dims:
                steps, batch = 1, x.shape[0]
                flat = x
            else:
                raise ValueError(f'{name}: unsupported input shape {tuple(x.shape)}')
            if batch != self.batch_size:
                raise ValueError(f'{name}: unexpected batch dimension')
            metric = self.layers[name]['metric']
            # Counting must not inherit inference FP16 autocast.
            with torch.autocast(device_type=x.device.type, enabled=False):
                if metric in ('input_dense_macs', 'gate_dense_macs'):
                    if isinstance(module, nn.Conv2d):
                        kh, kw = module.kernel_size
                        per_clip = (steps * output.shape[-2] * output.shape[-1]
                                    * module.out_channels * (module.in_channels // module.groups) * kh * kw)
                    else:
                        per_clip = steps * module.in_features * module.out_features
                    counts = torch.full((batch,), per_clip, dtype=torch.int64, device=x.device)
                else:
                    invalid = ((x != 0) & (x != 1)).any()
                    self.invalid[name] = self.invalid.get(name, False) | invalid
                    if isinstance(module, nn.Linear):
                        counts = flat.sum(dim=1, dtype=torch.int64) * module.out_features
                    else:
                        # Sum spikes over channels, then count receptive-field
                        # incidences. Each input channel reaches out_channels/groups
                        # output filters, including its real boundary fanout.
                        activity = flat.float().sum(dim=1, keepdim=True)
                        kernel = torch.ones((1, 1, *module.kernel_size), device=x.device)
                        incidences = F.conv2d(activity, kernel, stride=module.stride,
                                              padding=module.padding, dilation=module.dilation)
                        counts = incidences.sum(dim=(1, 2, 3), dtype=torch.int64)
                        counts = counts * (module.out_channels // module.groups)
                    counts = counts.reshape(steps, batch).sum(dim=0, dtype=torch.int64)
            if name not in self.counts:
                self.counts[name] = counts
            else:
                self.counts[name] += counts
        return hook

    def finish_batch(self):
        self.active = False
        missing = self.layers.keys() - self.counts.keys()
        if missing:
            raise RuntimeError(f'Weighted modules were not observed: {sorted(missing)}')
        for name, invalid in self.invalid.items():
            if invalid.item():
                raise ValueError(f'{name}: weighted input is not binary. Model needs different accounting.')
        return {name: counts.cpu().tolist() for name, counts in self.counts.items()}

    def close(self):
        self.active = False
        for handle in self.handles:
            handle.remove()


def validate_ltc_layout(model):
    """Validate the supplied feed-forward LTC CSNN's cells and weighted paths."""
    blocks = getattr(model, 'num_blocks', None)
    if type(blocks) is not int or blocks < 1:
        raise ValueError('Expected the supplied LTC CSNN with num_blocks >= 1.')
    modules = dict(model.named_modules())
    expected_cells = {f'conv_stack.{i}': 'LTCConvCell' for i in range(blocks)}
    expected_cells.update({'head.2': 'LTCDenseCell', 'head.4': 'LTCDenseCell'})
    actual_cells = {n: type(m).__name__ for n, m in modules.items() if is_ltc_cell(m)}
    if actual_cells != expected_cells:
        raise ValueError(f'Unexpected LTC cell layout: expected={expected_cells}, actual={actual_cells}.')
    if any(isinstance(m, neuron.BaseNode) for m in modules.values()):
        raise ValueError('Mixed LTC/BaseNode layouts need an explicit adapter to avoid double counting.')
    expected_weights = set()
    for name, kind in expected_cells.items():
        cell = modules[name]
        if kind == 'LTCConvCell':
            weights = ('conv1_x', 'conv_tauM', 'conv_tauAdp')
            expected_type = nn.Conv2d
        else:
            if getattr(cell, 'recurrent', False):
                raise ValueError(f'{name}: recurrent LTCDenseCell needs separate feedback accounting; '
                                 'this adapter supports the supplied feed-forward LTC CSNN.')
            weights = ('layer1_x',)
            expected_type = nn.Linear
        for suffix in weights:
            path = f'{name}.{suffix}'
            if not isinstance(modules.get(path), expected_type):
                raise ValueError(f'{path} must be {expected_type.__name__}.')
            expected_weights.add(path)
        if kind == 'LTCDenseCell':
            for suffix in ('layer1_tauM', 'layer1_tauAdp'):
                path = f'{name}.{suffix}'
                gate = modules.get(path)
                if is_elementwise_gate(gate):
                    validate_elementwise_gate(gate, cell.layer1_x.out_features, path)
                elif not isinstance(gate, nn.Linear):
                    raise ValueError(f'{path} must be Linear or the supplied ElementwiseGate.')
                expected_weights.add(path)
    actual_weights = {n for n, m in modules.items()
                      if isinstance(m, (nn.Conv2d, nn.Linear)) or is_elementwise_gate(m)}
    if actual_weights != expected_weights:
        raise ValueError(f'Unexpected LTC weighted layers: missing={sorted(expected_weights-actual_weights)}, '
                         f'extra={sorted(actual_weights-expected_weights)}.')


def validate_model_layout(model, model_kind=None):
    """Fail before counting if a supplied LIF/LTC architecture has changed.

    Validate the expected neuron paths, not just the total count. In particular
    recurrent slots must contain a standard LIF child at <slot>.lif. A custom
    neuron in a known slot cannot silently disappear from the totals.
    This is a layout check for the supplied models, not a general graph tracer.
    """
    has_ltc = any(is_ltc_cell(m) for m in model.modules())
    if model_kind is not None and (model_kind == 'ltc') != has_ltc:
        raise ValueError(f'--model {model_kind} does not match the selected source: '
                         f'{"LTC cells found" if has_ltc else "no LTC cells found"}.')
    if has_ltc:
        validate_ltc_layout(model)
        return
    blocks = getattr(model, 'num_blocks', None)
    if type(blocks) is not int or blocks < 1:
        raise ValueError('Expected the supplied CSNN/RecurrentCSNN with num_blocks >= 1.')
    modules = dict(model.named_modules())
    expected_nodes, expected_weights = set(), set()
    slots = [f'conv_stack.{4 * b + 2}' for b in range(blocks)] + ['head.3', 'head.6']
    expected_weights.update(f'conv_stack.{4 * b}' for b in range(blocks))
    expected_weights.update(('head.2', 'head.5'))
    for slot in slots:
        module = modules.get(slot)
        if isinstance(module, neuron.BaseNode):
            expected_nodes.add(slot)
        elif type(module).__name__ == 'RecurrentLIF':
            if not isinstance(modules.get(slot + '.lif'), neuron.BaseNode):
                raise ValueError(f'{slot}.lif must be a supported SpikingJelly neuron.')
            if not isinstance(modules.get(slot + '.rec'), (nn.Conv2d, nn.Linear)):
                raise ValueError(f'{slot}.rec must be Conv2d or Linear.')
            expected_nodes.add(slot + '.lif')
            expected_weights.add(slot + '.rec')
        else:
            raise ValueError(f'{slot}: expected a SpikingJelly neuron or RecurrentLIF; '
                             f'got {type(module).__name__}. Add an explicit adapter.')
    actual_nodes = {name for name, module in modules.items() if isinstance(module, neuron.BaseNode)}
    actual_weights = {name for name, module in modules.items() if isinstance(module, (nn.Conv2d, nn.Linear))}
    for label, actual, expected in [('neurons', actual_nodes, expected_nodes),
                                    ('weighted layers', actual_weights, expected_weights)]:
        if actual != expected:
            raise ValueError(f'Unexpected {label}: missing={sorted(expected-actual)}, '
                             f'extra={sorted(actual-expected)}. Model layout needs an adapter.')


def validate_test_loader(loader):
    """Enforce standard sequential, full-dataset batching (including final batch)."""
    if not isinstance(loader, DataLoader):
        raise ValueError('Expected a torch DataLoader for the full ordered test dataset.')
    if type(loader.sampler) is not SequentialSampler or loader.sampler.data_source is not loader.dataset:
        raise ValueError('Test loader must use a SequentialSampler over its complete dataset (shuffle=False).')
    batches = loader.batch_sampler
    if type(batches) is not BatchSampler or batches.sampler is not loader.sampler:
        raise ValueError('Custom batch samplers require explicit coverage/order validation.')
    if loader.drop_last or batches.drop_last:
        raise ValueError('Test loader must use drop_last=False.')
    expected = len(loader.dataset)
    if expected < 1:
        raise ValueError('Test dataset is empty.')
    return expected


def positive_integer(value, name):
    if type(value) is not int or value < 1:
        raise ValueError(f'{name} must be a positive integer; got {value!r}.')
    return value


def normalize_readout(value):
    """None or zero selects full readout; positive k selects the last k steps."""
    if value is None:
        return None
    if type(value) is not int or value < 0:
        raise ValueError('readout-last must be a nonnegative integer (0 = full sequence).')
    return value or None


def resolve_settings(run, model_kind, kwargs_json=None, steps_override=None, readout_override=None):
    path = Path(run) / 'final.json'
    if path.exists():
        document = json.loads(path.read_text())
        if not isinstance(document, dict) or not isinstance(document.get('args'), dict):
            raise ValueError('final.json must contain an args object.')
        saved = document['args']
    else:
        if kwargs_json is None or steps_override is None or readout_override is None:
            raise ValueError('final.json is missing. Supply --T, --readout-last '
                             '(0 for full sequence), and --model-kwargs with the training '
                             'architecture ({} explicitly accepts constructor defaults).')
        saved = {}
    keys = ['channels', 'num_blocks', 'num_classes', 'voting', 'in_channels', 'input_size', 'hidden', 'dropout', 'tau']
    if model_kind == 'recurrent':
        keys += ['rec_layers', 'rec_init', 'rec_gain', 'freeze_rec']
    kwargs = {key: saved[key] for key in keys if key in saved}
    if kwargs_json is not None:
        overrides = json.loads(kwargs_json)
        if not isinstance(overrides, dict):
            raise ValueError('--model-kwargs must be a JSON object.')
        kwargs.update(overrides)
    steps = positive_integer(steps_override if steps_override is not None else saved.get('T'),
                             'T (supply --T if absent from final.json)')
    if readout_override is not None:
        readout = normalize_readout(readout_override)
    elif saved.get('readout') == 'late':
        if 'late_k' not in saved:
            raise ValueError('final.json selects late readout but omits late_k. Supply --readout-last K.')
        readout = positive_integer(saved['late_k'], 'saved late_k')
    elif 'readout' not in saved and model_kind == 'recurrent':
        raise ValueError('Recurrent readout setting is missing. Supply --readout-last (0 for full sequence).')
    else:
        # The supplied FF trainer always uses full-sequence readout. The
        # supplied recurrent load_run treats non-'late' readout as full.
        readout = None
    if readout is not None and readout > steps:
        raise ValueError(f'readout-last={readout} exceeds T={steps}.')
    return kwargs, steps, readout


def describe(values):
    mean = sum(values) / len(values)
    return dict(mean=mean, std=(sum((v - mean) ** 2 for v in values) / len(values)) ** 0.5,
                minimum=min(values), maximum=max(values))


def add_import_directory(directory):
    """Let explicitly selected source files find their sibling helper modules."""
    directory = Path(directory).expanduser().resolve()
    if not directory.is_dir():
        raise NotADirectoryError(f'Python import directory does not exist: {directory}')
    entry = str(directory)
    if entry in sys.path:
        sys.path.remove(entry)
    sys.path.insert(0, entry)
    importlib.invalidate_caches()


def load_source_file(path, module_name):
    """Execute the exact selected file, even when it has a nonstandard filename.

    Use the usual module names so imports such as ``from models import CSNN``
    in recurrent_model.py keep working. Register before execution to support
    decorators such as dataclass; restore the old entry if execution fails.
    """
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f'Python source file does not exist: {path}')
    add_import_directory(path.parent)
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f'Cannot load Python source file: {path}')
    module = importlib.util.module_from_spec(spec)
    previous = sys.modules.get(module_name)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        if previous is None:
            sys.modules.pop(module_name, None)
        else:
            sys.modules[module_name] = previous
        raise
    return module


def default_output_directory(script_dir, run, model_kind):
    """Keep each invocation's default results beside this evaluator."""
    timestamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    return Path(script_dir) / 'efficiency' / f'{Path(run).name}_{model_kind}_{timestamp}'


def default_data_file(script_dir, model_path):
    """Allow one shared loader for model folders containing only model + run."""
    shared = Path(script_dir) / 'dvs_data.py'
    local = Path(model_path).parent / 'dvs_data.py'
    return shared if shared.is_file() or not local.is_file() else local


@torch.no_grad()
def evaluate_efficiency(model, loader, device, out_dir, amp=False,
                        readout_last=None, transform=None, metadata=None):
    """Count all simulation steps, even if prediction uses only the last k."""
    device = torch.device(device)
    model.eval()
    validate_model_layout(model)
    expected_clips = validate_test_loader(loader)
    readout_last = normalize_readout(readout_last)
    spikes = SpikeCounter(model)
    ops = None
    try:
        ops = SynapticCounter(model)
        return _evaluate(model, loader, device, out_dir, amp, readout_last,
                         transform, metadata, spikes, ops, expected_clips)
    finally:
        spikes.close()
        if ops is not None:
            ops.close()
        functional.reset_net(model)


def _evaluate(model, loader, device, out_dir, amp, readout_last,
              transform, metadata, spikes, ops, expected_clips):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    spike_totals = {n: 0 for n in spikes.layers}
    slots_totals = {n: 0 for n in spikes.layers}
    op_totals = {n: 0 for n in ops.layers}
    rows = []
    print('Neuron layers:', json.dumps(spikes.layers, indent=2), flush=True)
    print('Weighted layers:', json.dumps(ops.layers, indent=2), flush=True)
    functional.reset_net(model)
    fields = ['clip_index', 'label', 'prediction', 'correct', 'time_steps',
              'total_spikes', 'feedforward_synops', 'recurrent_synops', 'total_synops',
              'input_dense_macs', 'gate_dense_macs', 'total_dense_macs',
              'neuron_time_steps', 'spikes_per_neuron_per_step']
    fields += [f'spikes:{n}' for n in spikes.layers] + [f'ops:{n}' for n in ops.layers]
    with (out_dir / 'efficiency_per_clip.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for batch_idx, (frames, labels) in enumerate(loader):
            frames = frames.to(device, non_blocking=True)
            if transform is not None:
                frames = transform(frames)
            steps, batch = frames.shape[:2]
            if readout_last is not None and readout_last > steps:
                raise ValueError(f'readout_last={readout_last} exceeds clip length T={steps}')
            if labels.ndim != 1 or labels.numel() != batch:
                raise ValueError('Expected one label per clip')
            spikes.start_batch(batch)
            ops.start_batch(batch)
            with torch.autocast(device_type=device.type, enabled=amp and device.type == 'cuda'):
                output = model(frames)
            if not isinstance(output, torch.Tensor) or tuple(output.shape[:2]) != (steps, batch) or output.ndim != 3:
                raise ValueError('Pass the unwrapped model returning [T,B,classes]; use readout_last for late readout.')
            scores = output if readout_last is None else output[-readout_last:]
            pred = scores.float().mean(0).argmax(1).cpu().tolist()
            spike_counts, op_counts = spikes.finish_batch(), ops.finish_batch()
            slots = sum(spikes.opportunities.values())
            for n in spike_totals:
                spike_totals[n] += sum(spike_counts[n])
                slots_totals[n] += spikes.opportunities[n] * batch
            for n in op_totals:
                op_totals[n] += sum(op_counts[n])
            for j, label in enumerate(labels.cpu().tolist()):
                row = dict(clip_index=len(rows), label=label, prediction=pred[j],
                           correct=int(label == pred[j]), time_steps=steps,
                           total_spikes=sum(v[j] for v in spike_counts.values()),
                           neuron_time_steps=slots)
                for metric in ('feedforward_synops', 'recurrent_synops', 'input_dense_macs', 'gate_dense_macs'):
                    row[metric] = sum(v[j] for n, v in op_counts.items() if ops.layers[n]['metric'] == metric)
                row['total_synops'] = row['feedforward_synops'] + row['recurrent_synops']
                row['total_dense_macs'] = row['input_dense_macs'] + row['gate_dense_macs']
                row['spikes_per_neuron_per_step'] = row['total_spikes'] / slots
                writer.writerow({**row, **{f'spikes:{n}': v[j] for n, v in spike_counts.items()},
                                  **{f'ops:{n}': v[j] for n, v in op_counts.items()}})
                rows.append(row)
            functional.reset_net(model)
            if batch_idx % 10 == 0:
                print(f'Evaluated {len(rows)} clips', flush=True)
    if not rows:
        raise ValueError('Empty loader')
    n = len(rows)
    if n != expected_clips:
        raise RuntimeError(f'Incomplete test coverage: evaluated {n} clips; expected {expected_clips}.')
    result = dict(metadata=metadata or {}, num_clips=n, expected_clips=expected_clips,
                  test_coverage_verified=True, ordered_test_loader=True,
                  inference_precision='autocast_fp16' if amp and device.type == 'cuda' else 'float32',
                  accuracy=sum(r['correct'] for r in rows) / n,
                  definition='Structural spike-triggered SynOps; input and LTC-gate dense MACs separate; not measured hardware energy.',
                  exclusions=['bias', 'BatchNorm', 'pooling', 'voting', 'sigmoid',
                              'elementwise neuron/state updates', 'routing', 'memory accesses'],
                  zero_weight_policy='Count all structural connections; no pruning assumed',
                  conv_padding_policy='SynOps exclude virtual padding; conventional dense input MACs include kernel padding positions',
                  normalized_spike_activity=sum(r['total_spikes'] for r in rows) / sum(r['neuron_time_steps'] for r in rows),
                  metrics={k: describe([r[k] for r in rows]) for k in
                           ('total_spikes', 'feedforward_synops', 'recurrent_synops', 'total_synops',
                            'input_dense_macs', 'gate_dense_macs', 'total_dense_macs', 'neuron_time_steps')},
                  neuron_layers={name: dict(type=spikes.layers[name]['type'], mean_spikes_per_clip=value/n,
                                           neuron_time_steps_per_clip=slots_totals[name]/n,
                                           spikes_per_neuron_per_step=value/slots_totals[name])
                                 for name, value in spike_totals.items()},
                  weighted_layers={name: dict(**ops.layers[name], mean_ops_per_clip=value/n)
                                   for name, value in op_totals.items()})
    (out_dir / 'efficiency_summary.json').write_text(json.dumps(result, indent=2))
    print(json.dumps({k: result[k] for k in ('num_clips', 'accuracy', 'metrics')}, indent=2), flush=True)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    script_dir = Path(__file__).resolve().parent
    p.add_argument('--root', required=True)
    p.add_argument('--run', required=True, help='Training run folder; reads final.json when available')
    p.add_argument('--model', choices=['ff', 'recurrent', 'ltc'], required=True)
    p.add_argument('--model-file', help='Path to the model source file. Defaults to models.py '
                   '(ff/ltc) or recurrent_model.py (recurrent) beside this evaluator.')
    p.add_argument('--ltc-file', help='Matching LTC cell source file, for --model ltc. '
                   'Defaults to ltc.py beside the model file, then beside this evaluator.')
    p.add_argument('--data-file', help='Path to dvs_data.py providing get_loaders and set_seed. '
                   'Defaults to a shared dvs_data.py beside this evaluator, then to '
                   'dvs_data.py beside the selected model file.')
    p.add_argument('--import-dir', action='append', default=[], metavar='DIR',
                   help='Additional folder containing Python helper modules; repeat as needed.')
    p.add_argument('--checkpoint', help='Defaults to <run>/best.pt')
    p.add_argument('--model-kwargs', default=None, help='JSON overrides; explicitly provide full settings if final.json is missing')
    p.add_argument('--out', help='Explicit output folder. Default: '
                   '<evaluator folder>/efficiency/<run name>_<model>_<UTC time>/')
    p.add_argument('--T', type=int, default=None, help='Override saved frame bin count')
    p.add_argument('--batch-size', type=int, default=2)
    p.add_argument('--num-workers', type=int, default=4)
    p.add_argument('--seed', type=int, default=2026)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--amp', action='store_true', help='Use same inference precision across compared models')
    p.add_argument('--readout-last', type=int, default=None, help='Override saved readout; 0 means full sequence')
    args = p.parse_args()
    run = Path(args.run).expanduser().resolve()
    root = Path(args.root).expanduser().resolve()
    module_name, class_name = (('models', 'CSNN') if args.model in ('ff', 'ltc')
                               else ('recurrent_model', 'RecurrentCSNN'))
    model_path = (Path(args.model_file).expanduser().resolve() if args.model_file
                  else script_dir / f'{module_name}.py')
    data_path = (Path(args.data_file).expanduser().resolve() if args.data_file
                 else default_data_file(script_dir, model_path))
    ltc_path = None
    if args.model == 'ltc':
        ltc_path = (Path(args.ltc_file).expanduser().resolve() if args.ltc_file
                    else model_path.parent / 'ltc.py')
        if not args.ltc_file and not ltc_path.is_file() and (script_dir / 'ltc.py').is_file():
            ltc_path = script_dir / 'ltc.py'
    elif args.ltc_file:
        p.error('--ltc-file is only used with --model ltc.')
    checkpoint_path = (Path(args.checkpoint).expanduser().resolve() if args.checkpoint
                       else run / 'best.pt')
    out_dir = (Path(args.out).expanduser().resolve() if args.out
               else default_output_directory(script_dir, run, args.model))
    try:
        kwargs, steps, readout = resolve_settings(
            run, args.model, args.model_kwargs, args.T, args.readout_last)
    except (ValueError, OSError) as exc:
        p.error(str(exc))
    if args.batch_size < 1 or args.num_workers < 0:
        p.error('batch-size must be positive and num-workers nonnegative')
    if not checkpoint_path.is_file():
        p.error(f'Checkpoint not found: {checkpoint_path}. Use --checkpoint to select the '
                'trained weights file. final.json and metrics files do not contain model weights.')
    try:
        for directory in reversed(args.import_dir):
            add_import_directory(directory)
        data_module = load_source_file(data_path, 'dvs_data')
    except (OSError, ImportError) as exc:
        p.error(f'{exc}. Check --model-file, --data-file and any --import-dir folders.')
    if not callable(getattr(data_module, 'get_loaders', None)) or not callable(getattr(data_module, 'set_seed', None)):
        p.error(f'{data_path} must define get_loaders() and set_seed().')
    data_module.set_seed(args.seed)
    try:
        if ltc_path is not None:
            load_source_file(ltc_path, 'ltc')
        model_module = load_source_file(model_path, module_name)
    except (OSError, ImportError) as exc:
        p.error(f'{exc}. Check --model-file, --ltc-file (for LTC) and any --import-dir folders.')
    if not callable(getattr(model_module, class_name, None)):
        p.error(f'{model_path} must define {class_name}.')
    print(f'Model source: {model_path}\nData source: {data_path}\n'
          f'Training run: {run}\nResults folder: {out_dir}', flush=True)
    if ltc_path is not None:
        print(f'LTC cell source: {ltc_path}', flush=True)
    model = getattr(model_module, class_name)(**kwargs).to(args.device)
    try:
        validate_model_layout(model, model_kind=args.model)
    except ValueError as exc:
        p.error(str(exc))
    state = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    if isinstance(state, dict) and 'model' in state:
        state = state['model']
    elif isinstance(state, dict) and 'state_dict' in state:
        state = state['state_dict']
    model.load_state_dict(state, strict=True)
    _, loader = data_module.get_loaders(str(root), batch_size=args.batch_size, T=steps,
                                        num_workers=args.num_workers, seed=args.seed)
    meta = dict(cli=vars(args), resolved_model_kwargs=kwargs, T=steps,
                readout_last=readout, checkpoint=str(checkpoint_path),
                model_file=str(model_path), data_file=str(data_path),
                ltc_file=str(ltc_path) if ltc_path is not None else None, model_kind=args.model,
                run=str(run), root=str(root), output_dir=str(out_dir),
                torch_version=torch.__version__)
    print('Resolved evaluation settings:', json.dumps(meta, indent=2), flush=True)
    evaluate_efficiency(model, loader, args.device, out_dir,
                        amp=args.amp, readout_last=readout, metadata=meta)


if __name__ == '__main__':
    main()


