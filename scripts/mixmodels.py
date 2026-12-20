"""Build a mixed openpilot driving model from two ONNX driving models.

Steering (lat accel mean/log-std) comes from the LAT model, gas/brake (long
accel mean/log-std) from the LONG model.  The LONG graph is kept as the base;
the LAT graph is cut down to what its action and its own feature queue need
and spliced in.  This generalises combine_orig.py, which assumed both models
had identical graph inputs/outputs and identical output layouts.

MIT licensed, part of the JetLink project.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
import pickle
import sys
from typing import Any

import numpy as np
import onnx
from onnx import helper, numpy_helper

SHARED_INPUTS = (
    'new_img', 'desire', 'traffic_convention', 'action_t',
    'state_img_q', 'state_desire_q',
)
FEAT_IN = 'state_feat_q'
FEAT_OUT = 'next_state_feat_q'
ACTION_WIDTH = 4
# [lat_mu, long_mu, lat_logstd, long_logstd] over concat(lat_action, long_action)
MIX_INDICES = [0, 5, 2, 7]
EXTERNAL_DATA_THRESHOLD = 1_900_000_000

_SAFE_BUILTINS = {
    'slice': slice, 'dict': dict, 'list': list, 'tuple': tuple,
    'int': int, 'str': str, 'float': float, 'bool': bool, 'NoneType': type(None),
}


class _SafeUnpickler(pickle.Unpickler):
  """Unpickler that only resolves a small allow-list of builtins.

  output_slices is a pickle of {name: slice}; a generic pickle.loads on
  untrusted model metadata is arbitrary code execution, so we refuse
  everything that is not a plain container/scalar/slice.
  """

  def find_class(self, module: str, name: str) -> Any:
    if module == 'builtins' and name in _SAFE_BUILTINS:
      return _SAFE_BUILTINS[name]
    raise ValueError(f'refusing to unpickle {module}.{name}')


def safe_loads(data: bytes) -> Any:
  """Unpickle metadata bytes with the restricted unpickler."""
  return _SafeUnpickler(io.BytesIO(data)).load()


def _metadata(model: onnx.ModelProto) -> dict[str, str]:
  return {p.key: p.value for p in model.metadata_props}


def read_output_slices(model: onnx.ModelProto) -> dict[str, slice]:
  """Decode the base64-pickled output_slices metadata safely."""
  meta = _metadata(model)
  if 'output_slices' not in meta:
    raise ValueError('model has no output_slices metadata')
  raw = base64.b64decode(meta['output_slices'])
  slices = safe_loads(raw)
  if not isinstance(slices, dict):
    raise ValueError('output_slices is not a dict')
  return slices


def _io(model: onnx.ModelProto) -> tuple[dict[str, tuple[int, list[int]]], dict[str, tuple[int, list[int]]]]:
  def sig(vis: Any) -> dict[str, tuple[int, list[int]]]:
    out: dict[str, tuple[int, list[int]]] = {}
    for v in vis:
      tt = v.type.tensor_type
      out[v.name] = (tt.elem_type, [d.dim_value for d in tt.shape.dim])
    return out
  return sig(model.graph.input), sig(model.graph.output)


def check_pair(a: onnx.ModelProto, b: onnx.ModelProto) -> tuple[bool, list[str]]:
  """Return (ok, problems) for whether a and b can be mixed.

  Problems are collected rather than raised so the CLI --check can report
  every reason at once.
  """
  problems: list[str] = []
  in_a, out_a = _io(a)
  in_b, out_b = _io(b)

  for name in SHARED_INPUTS:
    if name not in in_a:
      problems.append(f'{name}: missing input in first model')
    if name not in in_b:
      problems.append(f'{name}: missing input in second model')
    if name in in_a and name in in_b and in_a[name] != in_b[name]:
      problems.append(f'{name}: input dtype/shape mismatch {in_a[name]} vs {in_b[name]}')

  # state_feat_q is an INPUT; next_state_feat_q is an OUTPUT.
  if FEAT_IN not in in_a:
    problems.append(f'{FEAT_IN}: missing input in first model')
  if FEAT_IN not in in_b:
    problems.append(f'{FEAT_IN}: missing input in second model')
  if FEAT_OUT not in out_a:
    problems.append(f'{FEAT_OUT}: missing output in first model')
  if FEAT_OUT not in out_b:
    problems.append(f'{FEAT_OUT}: missing output in second model')

  allowed_inputs = set(SHARED_INPUTS) | {FEAT_IN}
  for label, ins in (('first', in_a), ('second', in_b)):
    for name in ins:
      if name not in allowed_inputs:
        problems.append(f'{name}: unknown input in {label} model (would be left unfed)')

  for label, outs in (('first', out_a), ('second', out_b)):
    for name in ('outputs', FEAT_OUT):
      if name not in outs:
        problems.append(f'{name}: missing output in {label} model')
  for name in ('next_state_img_q', 'next_state_desire_q'):
    if name not in out_a:
      problems.append(f'{name}: missing output in first model')
    if name not in out_b:
      problems.append(f'{name}: missing output in second model')
    if name in out_a and name in out_b and out_a[name] != out_b[name]:
      problems.append(f'{name}: output shape mismatch {out_a[name]} vs {out_b[name]}')

  for label, m in (('first', a), ('second', b)):
    try:
      slices = read_output_slices(m)
    except Exception as exc:
      problems.append(f'{label} model output_slices unreadable: {exc}')
      continue
    if 'action' not in slices:
      problems.append(f'{label} model output_slices has no action entry')
    else:
      sl = slices['action']
      if not isinstance(sl, slice) or (sl.stop - sl.start) != ACTION_WIDTH:
        problems.append(f'{label} model action slice width is not {ACTION_WIDTH}: {sl}')

  return (not problems), problems


def _producer_map(graph: onnx.GraphProto) -> dict[str, onnx.NodeProto]:
  return {o: n for n in graph.node for o in n.output}


def _final_concat(graph: onnx.GraphProto) -> onnx.NodeProto:
  """Walk back from the 'outputs' graph output to the Concat producing it."""
  prod = _producer_map(graph)
  if 'outputs' not in prod:
    raise ValueError("graph has no node producing 'outputs'")
  n = prod['outputs']
  seen = 0
  while n.op_type != 'Concat':
    if not n.input:
      raise ValueError("cannot walk back from 'outputs' to a Concat")
    n = prod[n.input[0]]
    seen += 1
    if seen > 10000:
      raise ValueError("walk back from 'outputs' did not reach a Concat")
  return n


def _shape_of(vis: Any, name: str) -> tuple[int, list[int]]:
  for v in vis:
    if v.name == name:
      tt = v.type.tensor_type
      return tt.elem_type, [d.dim_value for d in tt.shape.dim]
  raise KeyError(name)


def _infer_shapes(model: onnx.ModelProto) -> onnx.ModelProto:
  """Run ONNX shape inference on the model object (not a path)."""
  try:
    return onnx.shape_inference.infer_shapes(model)
  except Exception:
    return model


def _locate_action(model: onnx.ModelProto, slices: dict[str, slice]) -> tuple[str, str, int]:
  """Find the tensor holding the action inside the final outputs vector.

  Returns (mode, tensor_name, concat_input_index).  mode is 'concat' when the
  Concat input at the action slice offset has width 4, else 'slice' (fallback:
  slice the action out of the produced tensor at the output_slices offsets).
  """
  sl = slices['action']
  width = sl.stop - sl.start
  if width != ACTION_WIDTH:
    raise ValueError(f'action slice width {width} != {ACTION_WIDTH}')
  fc = _final_concat(model.graph)

  # Try to align Concat inputs with the slice offsets using value_info shapes.
  # If shapes are missing, run shape inference on the model object first.
  def try_align(vis: Any) -> tuple[str, str, int] | None:
    offset = 0
    for idx, inp in enumerate(fc.input):
      try:
        _, shape = _shape_of(vis, inp)
      except KeyError:
        return None
      if not shape or shape[-1] <= 0:
        return None
      if offset == sl.start:
        if shape[-1] == width:
          return 'concat', inp, idx
        return None
      offset += shape[-1]
    return None

  found = try_align(model.graph.value_info)
  if found is None:
    inferred = _infer_shapes(model)
    found = try_align(inferred.graph.value_info)
  if found is not None:
    return found

  # Fallback: outputs is not a direct Concat of aligned parts.
  return 'slice', fc.output[0], -1


def _prefix_subgraph(sub: onnx.GraphProto, tag: str, feat_in: str, feat_out: str) -> None:
  """Rename LAT subgraph internals with tag prefix and remap feature queue."""
  pre = f'{tag}_'
  mapping = {s: s for s in SHARED_INPUTS}
  mapping[''] = ''
  mapping[FEAT_IN] = feat_in
  mapping[FEAT_OUT] = feat_out

  def ren(s: str) -> str:
    return mapping.get(s, pre + s)

  for k, n in enumerate(sub.node):
    n.name = pre + (n.name or f'node{k}')  # ORT rejects two nodes with the same name, and exports may leave them blank
    n.input[:] = [ren(i) for i in n.input]
    n.output[:] = [ren(o) for o in n.output]
    for a in n.attribute:
      if a.type == onnx.AttributeProto.GRAPH:
        raise ValueError('subgraph attributes are not supported')
  for i in sub.initializer:
    i.name = ren(i.name)


def _verify_topo(graph: onnx.GraphProto) -> None:
  """Raise if the node list is not topologically ordered."""
  available = {i.name for i in graph.input} | {i.name for i in graph.initializer}
  for n in graph.node:
    for i in n.input:
      if i and i not in available:
        raise ValueError(f'node {n.name} reads {i} before it is produced')
    available.update(n.output)


def _total_bytes(graph: onnx.GraphProto) -> int:
  return sum(numpy_helper.to_array(i).nbytes for i in graph.initializer)


def build_mix(
    lat_path: str,
    long_path: str,
    out_path: str,
    tag: str = 'mix',
    *,
    lat_name: str | None = None,
    long_name: str | None = None,
) -> dict[str, Any]:
  """Build the mixed model and return a report dict."""
  lat = onnx.load(lat_path)
  long = onnx.load(long_path)
  ok, problems = check_pair(lat, long)
  if not ok:
    raise ValueError('models are not compatible: ' + '; '.join(problems))

  lat_slices = read_output_slices(lat)
  long_slices = read_output_slices(long)
  lat_meta = _metadata(lat)
  long_meta = _metadata(long)

  pre = f'{tag}_'
  feat_in = f'state_{tag}_feat_q'
  feat_out = f'next_state_{tag}_feat_q'

  # Cut LAT to its whole `outputs` vector and its own feature queue.  Extractor needs value_info for the
  # tensors it cuts at, which exported models often lack.
  sub = onnx.utils.Extractor(_infer_shapes(lat)).extract_model(
      [i.name for i in lat.graph.input], ['outputs', FEAT_OUT])
  _prefix_subgraph(sub.graph, tag, feat_in, feat_out)
  lat_outputs = pre + 'outputs'

  # The action is cut out of each model's `outputs` by its own output_slices, so the graphs' internal
  # structure (a Concat, a Concat plus Identity, ...) does not matter.  The mixed action is spliced back into
  # LONG's `outputs`: Concat(before, mixed, after).
  la, lb = lat_slices['action'].start, lat_slices['action'].stop
  a, b = long_slices['action'].start, long_slices['action'].stop
  g = long.graph
  prod = _producer_map(g)
  if 'outputs' not in prod:
    raise ValueError("graph has no node producing 'outputs'")
  orig = prod['outputs']
  long_outputs = f'{tag}_long_outputs'
  orig.output[:] = [long_outputs if o == 'outputs' else o for o in orig.output]
  # Real models also read `outputs` inside the graph (slices feeding the next state), and those must see the
  # model's own values: every use moves to the private name; only the graph output carries the mixed vector.
  for n in g.node:
    n.input[:] = [long_outputs if i == 'outputs' else i for i in n.input]

  def const(name: str, vals: list[int]) -> Any:
    return numpy_helper.from_array(np.array(vals, dtype='int64'), name=f'{tag}_{name}')

  def sl(name: str, src: str, lo: int, hi: int, out: str) -> Any:
    return helper.make_node('Slice', [src, f'{tag}_{name}_s', f'{tag}_{name}_e', f'{tag}_axis'], [out],
                            name=f'{tag}_slice_{name}')

  consts = [const('mix_idx', MIX_INDICES), const('axis', [-1]),
            const('lat_s', [la]), const('lat_e', [lb]), const('long_s', [a]), const('long_e', [b]),
            const('pre_s', [0]), const('pre_e', [a]), const('suf_s', [b]), const('suf_e', [2**62])]
  new_nodes = [
      sl('lat', lat_outputs, la, lb, f'{tag}_lat_action'),
      sl('long', long_outputs, a, b, f'{tag}_long_action'),
      helper.make_node('Concat', [f'{tag}_lat_action', f'{tag}_long_action'], [f'{tag}_mix_cat'],
                       name=f'{tag}_mix_cat', axis=-1),
      helper.make_node('Gather', [f'{tag}_mix_cat', f'{tag}_mix_idx'], [f'{tag}_mixed_action'],
                       name=f'{tag}_mix_gather', axis=-1),
      sl('pre', long_outputs, 0, a, f'{tag}_outputs_pre'),
      sl('suf', long_outputs, b, 0, f'{tag}_outputs_suf'),
      helper.make_node('Concat', [f'{tag}_outputs_pre', f'{tag}_mixed_action', f'{tag}_outputs_suf'], ['outputs'],
                       name=f'{tag}_rebuild_outputs', axis=-1),
  ]
  nodes = list(g.node)
  del g.node[:]
  g.node.extend(list(sub.graph.node) + nodes + new_nodes)
  g.initializer.extend(list(sub.graph.initializer) + consts)
  lat_mode = long_mode = 'slice'
  # LAT's nodes may use an operator domain LONG never imported (the large models carry org.tinygrad's Contiguous,
  # the small one does not): without its opset_import the mix fails to load.
  have = {o.domain: o for o in long.opset_import}
  for o in lat.opset_import:
    if o.domain not in have:
      long.opset_import.add(domain=o.domain, version=o.version)
    elif o.version > have[o.domain].version:
      have[o.domain].version = o.version
  # Add the LAT feature queue as a new input/output, copying LAT's own dtype/shape.
  lat_feat_in = _shape_of(lat.graph.input, FEAT_IN)
  lat_feat_out = _shape_of(lat.graph.output, FEAT_OUT)
  new_in = helper.make_tensor_value_info(feat_in, lat_feat_in[0], lat_feat_in[1])
  new_out = helper.make_tensor_value_info(feat_out, lat_feat_out[0], lat_feat_out[1])
  g.input.append(new_in)
  g.output.append(new_out)

  # Metadata.
  for p in long.metadata_props:
    if p.key == 'model_checkpoint':
      p.value = f"{p.value} +lat:{lat_meta.get('model_checkpoint', '?')}"
  mix_meta = {
      'lat': lat_name or os.path.basename(lat_path),
      'long': long_name or os.path.basename(long_path),
      'tag': tag,
      'lat_ckpt': lat_meta.get('model_checkpoint', ''),
      'long_ckpt': long_meta.get('model_checkpoint', ''),
      'extra_state': [feat_in, feat_out],
      'version': 1,
  }
  long.metadata_props.append(
      onnx.StringStringEntryProto(key='jetlink_mix', value=json.dumps(mix_meta)))

  _verify_topo(g)
  total = _total_bytes(g)

  if total > EXTERNAL_DATA_THRESHOLD:
    data_name = os.path.basename(out_path) + '.data'
    onnx.save(long, out_path, save_as_external_data=True,
              all_tensors_to_one_file=True, location=data_name)
  else:
    onnx.save(long, out_path)
  onnx.checker.check_model(out_path)

  return {
      'nodes': len(g.node),
      'weights_bytes': total,
      'checkpoint': long_meta.get('model_checkpoint', ''),
      'feature_queue': [feat_in, feat_out],
      'action_slices': {'lat': lat_slices['action'], 'long': long_slices['action']},
      'action_path': {'lat': lat_mode, 'long': long_mode},
  }


def verify_with_ort(
    mix_path: str,
    lat_path: str,
    long_path: str,
    frames: int = 3,
    seed: int = 0,
) -> dict[str, float]:
  """Run the three models on random sensible inputs and return max abs diffs.

  onnxruntime is imported lazily so the module works without it.
  """
  import onnxruntime as ort

  rng = np.random.default_rng(seed)
  sess_mix = ort.InferenceSession(mix_path, providers=['CPUExecutionProvider'])
  sess_lat = ort.InferenceSession(lat_path, providers=['CPUExecutionProvider'])
  sess_long = ort.InferenceSession(long_path, providers=['CPUExecutionProvider'])

  # Read output_slices for each model so we use the real action slice, not
  # an assumed first-4-elements layout.
  mix_slices = read_output_slices(onnx.load(mix_path))
  lat_slices = read_output_slices(onnx.load(lat_path))
  long_slices = read_output_slices(onnx.load(long_path))
  mix_act_sl = mix_slices['action']
  lat_act_sl = lat_slices['action']
  long_act_sl = long_slices['action']

  dtypes = {'tensor(float)': np.float32, 'tensor(float16)': np.float16, 'tensor(uint8)': np.uint8,
            'tensor(int64)': np.int64, 'tensor(int32)': np.int32}

  def make_inputs(sess: Any) -> dict[str, np.ndarray]:
    """Inputs of each model's own dtype: the real models take uint8 camera frames, the state queues may be uint8 too."""
    feeds: dict[str, np.ndarray] = {}
    for i in sess.get_inputs():
      shape = [d if isinstance(d, int) else 1 for d in i.shape]
      dt = dtypes[i.type]
      if i.name == 'new_img':
        feeds[i.name] = (rng.integers(0, 256, shape) if dt == np.uint8 else rng.random(shape)).astype(dt)
      elif i.name == 'desire':
        v = np.zeros(shape, dtype=dt)
        v[0] = 1
        feeds[i.name] = v
      elif i.name == 'traffic_convention':
        feeds[i.name] = np.array([[1, 0]], dtype=dt).reshape(shape)
      else:
        feeds[i.name] = np.zeros(shape, dtype=dt)
    return feeds

  mix_in = make_inputs(sess_mix)
  # Every model sees the same frames and the same shared queues (the mix feeds LAT LONG's queues, so the check
  # must too); only the feature queues are each model's own.
  lat_names = [i.name for i in sess_lat.get_inputs()]
  lat_shape = sess_lat.get_inputs()[lat_names.index(FEAT_IN)].shape
  lat_feat = np.zeros([d if isinstance(d, int) else 1 for d in lat_shape], dtype=np.float32)
  long_names = [i.name for i in sess_long.get_inputs()]
  long_shape = sess_long.get_inputs()[long_names.index(FEAT_IN)].shape
  long_feat = np.zeros([d if isinstance(d, int) else 1 for d in long_shape], dtype=np.float32)
  lat_dt = {i.name: dtypes[i.type] for i in sess_lat.get_inputs()}
  long_dt = {i.name: dtypes[i.type] for i in sess_long.get_inputs()}

  def sub_in(sess: Any, feat: np.ndarray, dt: dict) -> dict[str, np.ndarray]:
    f = {i.name: mix_in[i.name] for i in sess.get_inputs() if i.name != FEAT_IN}
    f[FEAT_IN] = feat.astype(dt[FEAT_IN])
    return f

  max_steer = 0.0
  max_gas = 0.0
  max_other = 0.0
  for _ in range(frames):
    mix_out = dict(zip([o.name for o in sess_mix.get_outputs()], sess_mix.run(None, mix_in), strict=True))
    lat_out = dict(zip([o.name for o in sess_lat.get_outputs()], sess_lat.run(None, sub_in(sess_lat, lat_feat, lat_dt)), strict=True))
    long_out = dict(zip([o.name for o in sess_long.get_outputs()], sess_long.run(None, sub_in(sess_long, long_feat, long_dt)), strict=True))

    mix_act = mix_out['outputs'][0, mix_act_sl]
    lat_act = lat_out['outputs'][0, lat_act_sl]
    long_act = long_out['outputs'][0, long_act_sl]
    max_steer = max(max_steer, float(np.max(np.abs(mix_act[[0, 2]] - lat_act[[0, 2]]))))
    max_gas = max(max_gas, float(np.max(np.abs(mix_act[[1, 3]] - long_act[[1, 3]]))))
    for name in long_out:
      if name == 'outputs':
        continue
      if name in mix_out:
        max_other = max(max_other, float(np.max(np.abs(mix_out[name] - long_out[name]))))

    # Carry the queues: the mix's own (shared ones and both feature queues) and each reference model's feature queue.
    for name in list(mix_in):
      if name.startswith('state_'):
        mix_in[name] = mix_out['next_' + name]
    lat_feat = lat_out[FEAT_OUT]
    long_feat = long_out[FEAT_OUT]

  return {'steer': max_steer, 'gas': max_gas, 'other': max_other}


def _cli(argv: list[str]) -> int:
  parser = argparse.ArgumentParser(description='Mix two openpilot ONNX models.')
  parser.add_argument('lat', nargs='?')
  parser.add_argument('long', nargs='?')
  parser.add_argument('out', nargs='?')
  parser.add_argument('--tag', default='mix')
  parser.add_argument('--check', nargs=2, metavar=('A', 'B'))
  args = parser.parse_args(argv)

  if args.check:
    a = onnx.load(args.check[0])
    b = onnx.load(args.check[1])
    ok, problems = check_pair(a, b)
    print('compatible' if ok else 'NOT compatible')
    for p in problems:
      print(' -', p)
    return 0 if ok else 1

  if not (args.lat and args.long and args.out):
    parser.error('need LAT LONG OUT or --check A B')
  report = build_mix(args.lat, args.long, args.out, tag=args.tag)
  print(json.dumps(report, indent=2, default=str))
  return 0


if __name__ == '__main__':
  sys.exit(_cli(sys.argv[1:]))
