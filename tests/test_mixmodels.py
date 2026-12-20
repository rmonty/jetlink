"""Tests for mixmodels.py using tiny synthetic ONNX models.

Each synthetic model builds a rank-2 `outputs` of shape [1, N] (N >= 100) from
three pieces -- plan [1, 96], action [1, 4], other [1, k] -- each of which is
`Add(Constant initializer of that shape, ReduceSum(desire) reshaped to [1, 1])`.
The constants differ per model so a test can tell which model an output value
came from.
"""
import base64
import pickle

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import pytest

import mixmodels

# Small shapes used consistently in BOTH models (the real ones are heavy).
NEW_IMG_SHAPE = [2, 6, 8, 8]
STATE_IMG_Q_SHAPE = [2, 5, 6, 8, 8]
STATE_DESIRE_Q_SHAPE = [132, 1, 8]
DESIRE_SHAPE = [8]
TRAFFIC_SHAPE = [1, 2]
ACTION_T_SHAPE = [1, 2]
FEAT_Q_SHAPE = [128, 1]

PLAN_WIDTH = 96
ACTION_WIDTH = 4
OTHER_WIDTH = 8
TOTAL_WIDTH = PLAN_WIDTH + ACTION_WIDTH + OTHER_WIDTH  # 108


def _piece(name: str, width: int, base: float) -> tuple[list, list]:
  """Nodes + initializers for a [1, width] piece that depends on `desire`.

  piece = Constant([1, width], base + arange(width)) + ReduceSum(desire) reshaped to [1, 1]
  """
  nodes = [
      helper.make_node('ReduceSum', ['desire'], [f'{name}_sum'], keepdims=0),
      helper.make_node('Reshape', [f'{name}_sum', f'{name}_shape'], [f'{name}_sum2']),
      helper.make_node('Add', [f'{name}_const', f'{name}_sum2'], [name]),
  ]
  inits = [
      numpy_helper.from_array(
          (base + np.arange(width, dtype=np.float32)).reshape(1, width).astype(np.float32),
          f'{name}_const'),
      numpy_helper.from_array(np.array([1, 1], dtype='int64'), f'{name}_shape'),
  ]
  return nodes, inits


def _make_model(feat_width: int, action_offset: int, base: float,
                extra_input: bool = False,
                shared_shape_mismatch: bool = False,
                outputs_via_identity: bool = False) -> onnx.ModelProto:
  """Build a tiny model with shared inputs, feature queue, and outputs Concat.

  `base` shifts every constant so different models produce different values.
  `action_offset` is the start of the action slice inside `outputs`.
  """
  inputs = [
      helper.make_tensor_value_info('new_img', TensorProto.FLOAT, NEW_IMG_SHAPE),
      helper.make_tensor_value_info('desire', TensorProto.FLOAT, DESIRE_SHAPE),
      helper.make_tensor_value_info('traffic_convention', TensorProto.FLOAT, TRAFFIC_SHAPE),
      helper.make_tensor_value_info('action_t', TensorProto.FLOAT, ACTION_T_SHAPE),
      helper.make_tensor_value_info('state_img_q', TensorProto.FLOAT, STATE_IMG_Q_SHAPE),
      helper.make_tensor_value_info('state_desire_q', TensorProto.FLOAT, STATE_DESIRE_Q_SHAPE),
      helper.make_tensor_value_info('state_feat_q', TensorProto.FLOAT, FEAT_Q_SHAPE + [feat_width]),
  ]
  if shared_shape_mismatch:
    inputs[0] = helper.make_tensor_value_info('new_img', TensorProto.FLOAT, [2, 6, 4, 4])
  if extra_input:
    inputs.append(helper.make_tensor_value_info('mystery', TensorProto.FLOAT, [1]))

  outputs = [
      helper.make_tensor_value_info('outputs', TensorProto.FLOAT, [1, TOTAL_WIDTH]),
      helper.make_tensor_value_info('next_state_img_q', TensorProto.FLOAT, STATE_IMG_Q_SHAPE),
      helper.make_tensor_value_info('next_state_desire_q', TensorProto.FLOAT, STATE_DESIRE_Q_SHAPE),
      helper.make_tensor_value_info('next_state_feat_q', TensorProto.FLOAT, FEAT_Q_SHAPE + [feat_width]),
  ]

  nodes = []
  inits = []

  plan_nodes, plan_inits = _piece('plan', PLAN_WIDTH, base)
  action_nodes, action_inits = _piece('action', ACTION_WIDTH, base + 1000.0)
  other_nodes, other_inits = _piece('other', OTHER_WIDTH, base + 2000.0)
  nodes += plan_nodes + action_nodes + other_nodes
  inits += plan_inits + action_inits + other_inits

  # Assemble the three pieces in the order implied by action_offset.
  if action_offset == 0:
    order = ['action', 'plan', 'other']
  elif action_offset == PLAN_WIDTH:
    order = ['plan', 'action', 'other']
  elif action_offset == PLAN_WIDTH + OTHER_WIDTH:
    order = ['plan', 'other', 'action']
  else:
    raise ValueError(f'unsupported action_offset {action_offset}')

  if outputs_via_identity:
    nodes.append(helper.make_node('Concat', order, ['cat_out'], axis=-1))
    nodes.append(helper.make_node('Identity', ['cat_out'], ['outputs']))
  else:
    nodes.append(helper.make_node('Concat', order, ['outputs'], axis=-1))

  nodes.append(helper.make_node('Identity', ['state_img_q'], ['next_state_img_q']))
  nodes.append(helper.make_node('Identity', ['state_desire_q'], ['next_state_desire_q']))
  nodes.append(helper.make_node('Identity', ['state_feat_q'], ['next_state_feat_q']))

  graph = helper.make_graph(nodes, 'tiny', inputs, outputs, initializer=inits)
  model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 13)])
  model.ir_version = 8

  # Slices must match the Concat order above.
  if action_offset == 0:
    slices = {'action': slice(0, ACTION_WIDTH),
              'plan': slice(ACTION_WIDTH, ACTION_WIDTH + PLAN_WIDTH),
              'other': slice(ACTION_WIDTH + PLAN_WIDTH, TOTAL_WIDTH)}
  elif action_offset == PLAN_WIDTH:
    slices = {'plan': slice(0, PLAN_WIDTH),
              'action': slice(PLAN_WIDTH, PLAN_WIDTH + ACTION_WIDTH),
              'other': slice(PLAN_WIDTH + ACTION_WIDTH, TOTAL_WIDTH)}
  else:
    slices = {'plan': slice(0, PLAN_WIDTH),
              'other': slice(PLAN_WIDTH, PLAN_WIDTH + OTHER_WIDTH),
              'action': slice(PLAN_WIDTH + OTHER_WIDTH, TOTAL_WIDTH)}

  model.metadata_props.append(
      onnx.StringStringEntryProto(
          key='output_slices',
          value=base64.b64encode(pickle.dumps(slices)).decode()))
  model.metadata_props.append(
      onnx.StringStringEntryProto(key='model_checkpoint', value='ckpt'))
  return model


def _make_middle_action_model(feat_width: int, base: float) -> onnx.ModelProto:
  """Synthetic model whose outputs comes from a Concat followed by an Identity,
  with the action in the middle (offset 96)."""
  return _make_model(feat_width, PLAN_WIDTH, base, outputs_via_identity=True)


def _make_inputs(sess, rng):
  """Random float32 inputs matching the session's declared shapes."""
  feeds = {}
  for i in sess.get_inputs():
    shape = [d if isinstance(d, int) else 1 for d in i.shape]
    feeds[i.name] = rng.random(shape, dtype=np.float32)
  return feeds


def _run(sess, feeds):
  return dict(zip([o.name for o in sess.get_outputs()], sess.run(None, feeds), strict=True))


def _assert_mix_matches(mix_out, lat_out, long_out, lat_action_slice,
                        long_action_slice, mix_action_slice):
  """Steer from LAT, gas from LONG, everything else from LONG."""
  mix_act = mix_out['outputs'][0, mix_action_slice]
  lat_act = lat_out['outputs'][0, lat_action_slice]
  long_act = long_out['outputs'][0, long_action_slice]

  np.testing.assert_allclose(mix_act[[0, 2]], lat_act[[0, 2]], atol=1e-5)
  np.testing.assert_allclose(mix_act[[1, 3]], long_act[[1, 3]], atol=1e-5)

  # Everything outside the action slice equals LONG's.
  mask = np.ones(TOTAL_WIDTH, dtype=bool)
  mask[mix_action_slice] = False
  np.testing.assert_allclose(mix_out['outputs'][0, mask],
                             long_out['outputs'][0, mask], atol=1e-5)

  np.testing.assert_allclose(mix_out['next_state_img_q'],
                             long_out['next_state_img_q'], atol=1e-5)
  np.testing.assert_allclose(mix_out['next_state_desire_q'],
                             long_out['next_state_desire_q'], atol=1e-5)


def test_check_pair_ok():
  a = _make_model(16, 0, base=0.0)
  b = _make_model(4, PLAN_WIDTH, base=5000.0)
  ok, problems = mixmodels.check_pair(a, b)
  assert ok, problems


def test_check_pair_shape_mismatch():
  a = _make_model(16, 0, base=0.0)
  b = _make_model(4, PLAN_WIDTH, base=5000.0, shared_shape_mismatch=True)
  ok, problems = mixmodels.check_pair(a, b)
  assert not ok
  assert any('new_img' in p for p in problems)


def test_check_pair_extra_input():
  a = _make_model(16, 0, base=0.0, extra_input=True)
  b = _make_model(4, PLAN_WIDTH, base=5000.0)
  ok, problems = mixmodels.check_pair(a, b)
  assert not ok
  assert any('mystery' in p for p in problems)


def test_safe_unpickler_rejects_os_system():
  payload = pickle.dumps({'x': __import__('os').system})
  with pytest.raises(ValueError):
    mixmodels.safe_loads(payload)


def test_build_mix(tmp_path):
  lat = _make_model(16, 0, base=0.0)
  long = _make_model(4, PLAN_WIDTH, base=5000.0)
  lat_path = tmp_path / 'lat.onnx'
  long_path = tmp_path / 'long.onnx'
  out_path = tmp_path / 'mix.onnx'
  onnx.save(lat, str(lat_path))
  onnx.save(long, str(long_path))
  report = mixmodels.build_mix(str(lat_path), str(long_path), str(out_path))
  assert report['nodes'] > 0
  assert report['feature_queue'] == ['state_mix_feat_q', 'next_state_mix_feat_q']
  assert out_path.exists()


def test_verify_with_ort(tmp_path):
  pytest.importorskip('onnxruntime')
  lat = _make_model(16, 0, base=0.0)
  long = _make_model(4, PLAN_WIDTH, base=5000.0)
  lat_path = tmp_path / 'lat.onnx'
  long_path = tmp_path / 'long.onnx'
  out_path = tmp_path / 'mix.onnx'
  onnx.save(lat, str(lat_path))
  onnx.save(long, str(long_path))
  mixmodels.build_mix(str(lat_path), str(long_path), str(out_path))
  diffs = mixmodels.verify_with_ort(str(out_path), str(lat_path), str(long_path))
  assert diffs['steer'] < 1e-4
  assert diffs['gas'] < 1e-4
  assert diffs['other'] < 1e-4


def test_build_mix_different_feat_widths_numeric(tmp_path):
  """Two synthetic models with different feature-queue widths and different
  action offsets; assert numeric result with onnxruntime."""
  pytest.importorskip('onnxruntime')
  import onnxruntime as ort

  lat = _make_model(16, 0, base=0.0)
  long = _make_model(4, PLAN_WIDTH, base=5000.0)
  lat_path = tmp_path / 'lat.onnx'
  long_path = tmp_path / 'long.onnx'
  out_path = tmp_path / 'mix.onnx'
  onnx.save(lat, str(lat_path))
  onnx.save(long, str(long_path))
  mixmodels.build_mix(str(lat_path), str(long_path), str(out_path))

  sess_mix = ort.InferenceSession(str(out_path), providers=['CPUExecutionProvider'])
  sess_lat = ort.InferenceSession(str(lat_path), providers=['CPUExecutionProvider'])
  sess_long = ort.InferenceSession(str(long_path), providers=['CPUExecutionProvider'])

  rng = np.random.default_rng(1)
  feeds = _make_inputs(sess_mix, rng)  # one set of inputs for all three runs, so differences are the models' own
  mix_out = _run(sess_mix, feeds)
  lat_in = [i.name for i in sess_lat.get_inputs()]
  lat_feeds = {k: feeds[k] for k in lat_in if k in feeds}
  lat_feeds['state_feat_q'] = np.zeros(sess_lat.get_inputs()[lat_in.index('state_feat_q')].shape, np.float32)
  lat_out = _run(sess_lat, lat_feeds)
  long_in = [i.name for i in sess_long.get_inputs()]
  long_feeds = {k: feeds[k] for k in long_in if k in feeds}
  long_feeds['state_feat_q'] = np.zeros(sess_long.get_inputs()[long_in.index('state_feat_q')].shape, np.float32)
  long_out = _run(sess_long, long_feeds)

  _assert_mix_matches(mix_out, lat_out, long_out,
                      slice(0, ACTION_WIDTH),
                      slice(PLAN_WIDTH, PLAN_WIDTH + ACTION_WIDTH),
                      slice(PLAN_WIDTH, PLAN_WIDTH + ACTION_WIDTH))


def test_build_mix_slice_fallback_middle_action(tmp_path):
  """Synthetic model whose outputs comes from a Concat followed by an Identity
  and whose action is in the middle; exercises the Slice fallback path."""
  pytest.importorskip('onnxruntime')
  import onnxruntime as ort

  lat = _make_model(16, 0, base=0.0)
  long = _make_middle_action_model(4, base=5000.0)
  lat_path = tmp_path / 'lat.onnx'
  long_path = tmp_path / 'long.onnx'
  out_path = tmp_path / 'mix.onnx'
  onnx.save(lat, str(lat_path))
  onnx.save(long, str(long_path))
  report = mixmodels.build_mix(str(lat_path), str(long_path), str(out_path))
  assert report['action_path']['long'] == 'slice'

  sess_mix = ort.InferenceSession(str(out_path), providers=['CPUExecutionProvider'])
  sess_lat = ort.InferenceSession(str(lat_path), providers=['CPUExecutionProvider'])
  sess_long = ort.InferenceSession(str(long_path), providers=['CPUExecutionProvider'])

  rng = np.random.default_rng(2)
  feeds = _make_inputs(sess_mix, rng)  # one set of inputs for all three runs, so differences are the models' own
  mix_out = _run(sess_mix, feeds)
  lat_in = [i.name for i in sess_lat.get_inputs()]
  lat_feeds = {k: feeds[k] for k in lat_in if k in feeds}
  lat_feeds['state_feat_q'] = np.zeros(sess_lat.get_inputs()[lat_in.index('state_feat_q')].shape, np.float32)
  lat_out = _run(sess_lat, lat_feeds)
  long_in = [i.name for i in sess_long.get_inputs()]
  long_feeds = {k: feeds[k] for k in long_in if k in feeds}
  long_feeds['state_feat_q'] = np.zeros(sess_long.get_inputs()[long_in.index('state_feat_q')].shape, np.float32)
  long_out = _run(sess_long, long_feeds)

  _assert_mix_matches(mix_out, lat_out, long_out,
                      slice(0, ACTION_WIDTH),
                      slice(PLAN_WIDTH, PLAN_WIDTH + ACTION_WIDTH),
                      slice(PLAN_WIDTH, PLAN_WIDTH + ACTION_WIDTH))
