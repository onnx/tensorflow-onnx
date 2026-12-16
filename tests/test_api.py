# SPDX-License-Identifier: Apache-2.0


"""Unit tests using onnx backends."""

# pylint: disable=missing-docstring,unused-import

import os
import zipfile

import numpy as np
import tensorflow as tf
from backend_test_base import Tf2OnnxBackendTestBase
from common import check_opset_min_version, check_tf_min_version, requires_custom_ops, skip_tf_versions, unittest_main
from onnx import helper

import tf2onnx
from tf2onnx.tf_loader import is_tf2


class ApiTests(Tf2OnnxBackendTestBase):
    """Test tf2onnx python API."""

    def setUp(self):
        super().setUp()
        os.makedirs(self.test_data_directory, exist_ok=True)

    def create_model(self):
        strides = 2
        inp = tf.keras.Input(shape=[None, None, 3], name="input")
        n = tf.keras.Input(shape=(), name="n")
        conv = tf.keras.layers.Conv2D(
            filters=64, kernel_size=7, strides=strides, name="conv1")(inp)
        conv = tf.keras.layers.BatchNormalization()(conv)
        conv = conv * n
        model = tf.keras.Model(inputs=[inp, n], outputs=conv,
                               name="test_model", trainable=True)
        optimizer = tf.keras.optimizers.Adam(1e-4, 1e-8)
        model.compile(optimizer=optimizer, loss="mean_squared_error")
        return model

    def _test_keras_api(self, large_model=False):
        model = self.create_model()
        shape = [1, 224, 224, 3]
        x = np.arange(np.prod(shape)).reshape(shape).astype(np.float32)
        n = np.array([2.], dtype=np.float32)
        ky = model.predict([x, n])
        spec = (tf.TensorSpec((None, 224, 224, 3), tf.float32, name="input"),
                tf.TensorSpec((None,), tf.float32, name="n"))
        if large_model:
            output_path = os.path.join(self.test_data_directory, "model.zip")
        else:
            output_path = os.path.join(self.test_data_directory, "model.onnx")

        model_proto, _ = tf2onnx.convert.from_keras(
            model, input_signature=spec, opset=self.config.opset, large_model=large_model, output_path=output_path)
        # input_names = [n.name for n in model_proto.graph.input]
        output_names = [n.name for n in model_proto.graph.output]
        if large_model:
            # need to unpack the zip for run_onnxruntime()
            with zipfile.ZipFile(output_path, 'r') as z:
                z.extractall(os.path.dirname(output_path))
            output_path = os.path.join(os.path.dirname(output_path), "__MODEL_PROTO.onnx")

        oy = self.run_onnxruntime(output_path, {"input": x, "n": n}, output_names)
        self.assertAllClose(ky, oy[0], rtol=0.3, atol=0.1)
        # make sure the original keras model wasn't trashed
        ky1 = model.predict([x, n])
        self.assertAllClose(ky1, oy[0], rtol=0.3, atol=0.1)

    @check_tf_min_version("1.15")
    def test_keras_api(self):
        self._test_keras_api(large_model=False)

    @check_tf_min_version("2.16")
    def test_keras3_output_name_mapping(self):
        model = tf.keras.Sequential([
            tf.keras.layers.Input(shape=(4,), name="features"),
            tf.keras.layers.Dense(3, activation="relu"),
            tf.keras.layers.Dense(2, name="scores"),
        ])
        model(np.zeros((1, 4), dtype=np.float32))
        model_path = os.path.join(self.test_data_directory, "model.keras")
        model.save(model_path)
        model = tf.keras.models.load_model(model_path)
        spec = (tf.TensorSpec((None, 4), tf.float32, name="features"),)

        model_proto, _ = tf2onnx.convert.from_keras(
            model, input_signature=spec, opset=self.config.opset)

        self.assertEqual([output.name for output in model_proto.graph.output], ["scores"])

    @check_tf_min_version("2.16")
    def test_keras3_sequential_layer_with_several_outputs(self):
        # The last layer returns three tensors, so the outputs share the layer name.
        model = tf.keras.Sequential([
            tf.keras.layers.Input(shape=(5, 3), name="features"),
            tf.keras.layers.LSTM(4, return_sequences=True, return_state=True, name="lstm"),
        ])
        x = np.random.uniform(size=(2, 5, 3)).astype(np.float32)
        expected = model(x)
        spec = (tf.TensorSpec((None, 5, 3), tf.float32, name="features"),)
        output_path = os.path.join(self.test_data_directory, "keras3_lstm_state.onnx")

        model_proto, _ = tf2onnx.convert.from_keras(
            model, input_signature=spec, opset=self.config.opset, output_path=output_path)
        output_names = [output.name for output in model_proto.graph.output]
        self.assertEqual(output_names, ["lstm", "lstm_1", "lstm_2"])

        actual = self.run_onnxruntime(output_path, {"features": x}, output_names)
        self.assertEqual(len(actual), 3)
        for expected_value, actual_value in zip(expected, actual):
            self.assertAllClose(expected_value, actual_value, rtol=1e-5, atol=1e-5)

    @check_tf_min_version("1.15")
    @skip_tf_versions(["2.0", "2.1"], "TF 2 requires 2.2 for large model freezing")
    def test_keras_api_large(self):
        self._test_keras_api(large_model=True)

    @check_tf_min_version("2.2")
    @check_opset_min_version(11, "Ragged boolean mask")
    def test_keras_ragged_tensor_structured_output(self):
        class RaggedOutputModel(tf.keras.Model):
            def call(self, x):
                return {"scores": tf.ragged.boolean_mask(x, x > 0), "dense": x * 2.0}

        model = RaggedOutputModel()
        x = np.array([[1, -1, 2], [4, 5, 6], [-1, 7, -1], [-1, -1, -1]], dtype=np.float32)
        expected = model(x)
        spec = (tf.TensorSpec((None, 3), tf.float32, name="x"),)
        output_path = os.path.join(self.test_data_directory, "ragged_keras_output.onnx")

        model_proto, _ = tf2onnx.convert.from_keras(
            model, input_signature=spec, opset=self.config.opset, output_path=output_path
        )
        output_names = [n.name for n in model_proto.graph.output]
        self.assertEqual(output_names, ["dense", "scores", "scores_row_splits"])

        dense, scores, row_splits = self.run_onnxruntime(output_path, {"x": x}, output_names)
        self.assertAllEqual(expected["dense"], dense)
        self.assertAllEqual(expected["scores"].flat_values, scores)
        self.assertAllEqual(expected["scores"].row_splits, row_splits)

    @requires_custom_ops()
    @check_tf_min_version("1.15")
    @check_opset_min_version(11, "SparseToDense")
    def test_keras_hashtable(self):

        feature_cols = [
            tf.feature_column.numeric_column("f_inp", dtype=tf.float32),
            tf.feature_column.indicator_column(
                tf.feature_column.categorical_column_with_vocabulary_list("s_inp", ["a", "b", "z"], num_oov_buckets=1)
            )
        ]
        feature_layer = tf.keras.layers.DenseFeatures(feature_cols)

        input_dict = {}
        input_dict["f_inp"] = tf.keras.Input(name="f_inp", shape=(1,), dtype=tf.float32)
        input_dict["s_inp"] = tf.keras.Input(name="s_inp", shape=(1,), dtype=tf.string)

        inputs = list(input_dict.values())
        standard_features = feature_layer(input_dict)
        hidden1 = tf.keras.layers.Dense(512, activation='relu')(standard_features)
        output = tf.keras.layers.Dense(10, activation='softmax')(hidden1)
        model = tf.keras.Model(inputs=inputs, outputs=output)
        model.compile(optimizer='adam', loss=tf.keras.losses.mean_squared_error)

        inp1 = np.array([[2.], [3.]], dtype=np.float32)
        inp2 = np.array([["a"], ["b"]], dtype=str)
        if not is_tf2():
            tf.keras.backend.get_session().run(tf.tables_initializer(name='init_all_tables'))
        k_res = model.predict([inp1, inp2])
        spec = (tf.TensorSpec((None, 1), dtype=tf.float32, name="f_inp"),
                tf.TensorSpec((None, 1), tf.string, name="s_inp"))
        output_path = os.path.join(self.test_data_directory, "model.onnx")

        model_proto, _ = tf2onnx.convert.from_keras(
            model, input_signature=spec, opset=self.config.opset, output_path=output_path,
            extra_opset=[helper.make_opsetid("ai.onnx.contrib", 1)])
        output_names = [n.name for n in model_proto.graph.output]

        o_res = self.run_onnxruntime(output_path, {"f_inp": inp1, "s_inp": inp2}, output_names, use_custom_ops=True)
        self.assertAllClose(k_res, o_res[0], rtol=0.3, atol=0.1)
        # make sure the original keras model wasn't trashed
        k_res2 = model.predict([inp1, inp2])
        self.assertAllClose(k_res2, o_res[0], rtol=0.3, atol=0.1)

    @check_tf_min_version("2.0")
    def test_function(self):
        def func(x, y):
            return x * y

        output_path = os.path.join(self.test_data_directory, "model.onnx")
        shape = [1, 10, 10]
        x = np.arange(np.prod(shape)).reshape(shape).astype(np.float32)
        y = np.arange(np.prod(shape)).reshape(shape).astype(np.float32)

        spec = (tf.TensorSpec((None, 10, 10), tf.float32, name="x"),
                tf.TensorSpec((None, 10, 10), tf.float32, name="y"))
        concrete_func = tf.function(func, input_signature=spec)

        ky = func(x, y)

        model_proto, _ = tf2onnx.convert.from_function(concrete_func, input_signature=spec,
                                                       opset=self.config.opset, output_path=output_path)
        output_names = [n.name for n in model_proto.graph.output]
        oy = self.run_onnxruntime(output_path, {"x": x, "y": y}, output_names)
        self.assertAllClose(ky, oy[0], rtol=0.3, atol=0.1)

    @check_tf_min_version("2.0")
    def test_function_non_tensor_inputs(self):
        class Foo:
            a = 42

        @tf.function
        def func(foo, a, x, b, w):
            if a:
                return x + foo.a + b / w
            return x + b

        output_path = os.path.join(self.test_data_directory, "model.onnx")
        x = np.arange(20).reshape([2, 10]).astype(np.float32)
        w = np.arange(10).reshape([10]).astype(np.float32)

        res_tf = func(Foo(), True, x, 123, w)
        spec = (
            Foo(),
            True,
            tf.TensorSpec((2, None), tf.float32, name="x"),
            123,
            tf.TensorSpec((None), tf.float32, name="w")
        )
        model_proto, _ = tf2onnx.convert.from_function(func, input_signature=spec,
                                                       opset=self.config.opset, output_path=output_path)
        output_names = [n.name for n in model_proto.graph.output]
        res_onnx = self.run_onnxruntime(output_path, {"x": x, "w": w}, output_names)
        self.assertAllClose(res_tf, res_onnx[0], rtol=1e-5, atol=1e-5)

    @check_tf_min_version("2.0")
    def test_function_nparray(self):
        @tf.function
        def func(x):
            return tf.math.sqrt(x)

        output_path = os.path.join(self.test_data_directory, "model.onnx")
        x = np.asarray([1.0, 2.0])

        res_tf = func(x)
        spec = np.asarray([[1.0, 2.0]])
        model_proto, _ = tf2onnx.convert.from_function(func, input_signature=spec,
                                                       opset=self.config.opset, output_path=output_path)
        output_names = [n.name for n in model_proto.graph.output]
        res_onnx = self.run_onnxruntime(output_path, {'x': x}, output_names)
        self.assertAllClose(res_tf, res_onnx[0], rtol=1e-5, atol=1e-5)

    @check_tf_min_version("2.2")
    def test_function_ragged_tensor_structured_output(self):
        @tf.function
        def func(splits, values):
            ragged = tf.RaggedTensor.from_row_splits(values, splits, validate=True)
            return {"output": ragged}

        output_path = os.path.join(self.test_data_directory, "ragged_structured_output.onnx")
        splits = np.array([0, 2, 3], dtype=np.int64)
        values = np.array([[1.0], [2.0], [3.0]], dtype=np.float32)
        spec = (
            tf.TensorSpec((None,), tf.int64, name="splits"),
            tf.TensorSpec((None, 1), tf.float32, name="values"),
        )

        model_proto, _ = tf2onnx.convert.from_function(
            func, input_signature=spec, opset=self.config.opset, output_path=output_path
        )
        output_names = [n.name for n in model_proto.graph.output]

        self.assertEqual(output_names, ["output", "output_row_splits"])
        actual_values, actual_splits = self.run_onnxruntime(
            output_path, {"splits": splits, "values": values}, output_names
        )
        self.assertAllEqual(values, actual_values)
        self.assertAllEqual(splits, actual_splits)

    @check_tf_min_version("1.15")
    def _test_graphdef(self):
        def func(x, y):
            return x * y

        output_path = os.path.join(self.test_data_directory, "model.onnx")
        shape = [1, 10, 10]
        x = np.arange(np.prod(shape)).reshape(shape).astype(np.float32)
        y = np.arange(np.prod(shape)).reshape(shape).astype(np.float32)
        ky = func(x, y)

        # make a graphdef
        spec = (tf.TensorSpec((None, 10, 10), tf.float32, name="x"),
                tf.TensorSpec((None, 10, 10), tf.float32, name="y"))
        function = tf.function(func, input_signature=spec)
        concrete_func = function.get_concrete_function(*spec)
        graph_def = concrete_func.graph.as_graph_def(add_shapes=True)

        model_proto, _ = tf2onnx.convert.from_graph(graph_def, input_names=["x:0", "y:0"], output_names=["Identity:0"],
                                                    opset=self.config.opset, output_path=output_path)
        output_names = [n.name for n in model_proto.graph.output]
        oy = self.run_onnxruntime(output_path, {"x:0": x, "y:0": y}, output_names)
        self.assertAllClose(ky, oy[0], rtol=0.3, atol=0.1)


    @check_tf_min_version("1.15")
    def test_graphdef(self):
        output_path = os.path.join(self.test_data_directory, "model.onnx")
        graph_def, _, _ = tf2onnx.tf_loader.from_graphdef(
            "tests/models/regression/graphdef/frozen.pb", ["X:0"], ["pred:0"])

        x = np.array([5.], dtype=np.float32)
        tensors_to_rename = {"pred:0": "pred", "X:0": "X"}
        model_proto, _ = tf2onnx.convert.from_graph_def(graph_def, input_names=["X:0"], output_names=["pred:0"],
                                                        opset=self.config.opset, output_path=output_path,
                                                        tensors_to_rename=tensors_to_rename)
        output_names = [n.name for n in model_proto.graph.output]
        oy = self.run_onnxruntime(output_path, {"X": x}, output_names)
        self.assertEqual(output_names[0], "pred")
        self.assertAllClose([2.1193342], oy[0], rtol=0.1, atol=0.1)

    @check_tf_min_version("2.0")
    def test_tflite(self):
        output_path = os.path.join(self.test_data_directory, "model.onnx")

        x_val = np.array([1.0, 2.0, -3.0, -4.0], dtype=np.float32).reshape((2, 2))
        model_proto, _ = tf2onnx.convert.from_tflite("tests/models/regression/tflite/test_api_model.tflite",
                                                     input_names=["input"], output_names=["output"],
                                                     output_path=output_path)
        actual_output_names = [n.name for n in model_proto.graph.output]
        oy = self.run_onnxruntime(output_path, {"input": x_val}, actual_output_names)

        self.assertEqual(actual_output_names[0], "output")
        exp_result = tf.add(x_val, x_val)
        self.assertAllClose(exp_result, oy[0], rtol=0.1, atol=0.1)

    @check_tf_min_version("2.0")
    def test_tflite_without_input_output_names(self):
        output_path = os.path.join(self.test_data_directory, "model.onnx")

        x_val = np.array([1.0, 2.0, -3.0, -4.0], dtype=np.float32).reshape((2, 2))
        model_proto, _ = tf2onnx.convert.from_tflite("tests/models/regression/tflite/test_api_model.tflite",
                                                     output_path=output_path)
        actual_input_names = [n.name for n in model_proto.graph.input]
        actual_output_names = [n.name for n in model_proto.graph.output]
        oy = self.run_onnxruntime(output_path, {actual_input_names[0]: x_val}, output_names=None)

        self.assertEqual(actual_output_names[0], "output")
        exp_result = tf.add(x_val, x_val)
        self.assertAllClose(exp_result, oy[0], rtol=0.1, atol=0.1)

    @check_tf_min_version("2.0")
    def test_tflite_fully_connected_keep_num_dims_false(self):
        # https://github.com/onnx/tensorflow-onnx/issues/2522
        # A FULLY_CONNECTED op with keep_num_dims=False and a rank-3 input
        # must keep its bias: the reshape inserted for the extra dims used
        # to drop the bias input, so the converted model computed x @ W
        # instead of x @ W + b.
        output_path = os.path.join(self.test_data_directory, "model.onnx")

        rng = np.random.default_rng(0)
        w = rng.standard_normal((8, 4)).astype(np.float32)
        b = np.array([10.0, 20.0, 30.0, 40.0], dtype=np.float32)

        class FcModel(tf.Module):
            @tf.function(input_signature=[tf.TensorSpec([1, 3, 8], tf.float32)])
            def __call__(self, x):
                return tf.matmul(tf.reshape(x, [-1, 8]), w) + b

        model = FcModel()
        tflite_path = os.path.join(self.test_data_directory, "fc.tflite")
        with open(tflite_path, "wb") as f:
            f.write(tf.lite.TFLiteConverter.from_concrete_functions(
                [model.__call__.get_concrete_function()], model).convert())

        model_proto, _ = tf2onnx.convert.from_tflite(tflite_path, output_path=output_path)
        # The fix is only exercised if the converted graph really takes the
        # Reshape -> Gemm path: assert the chain exists so the test cannot
        # pass vacuously on TF versions that lower the model differently
        # (e.g. without a FULLY_CONNECTED op at all). The MatMul + Add pair
        # is fused into a single Gemm by the rewrite_gemm rewriter, so the
        # converted graph never contains a MatMul -> Add chain.
        node_by_output = {}
        for node in model_proto.graph.node:
            for output in node.output:
                node_by_output[output] = node
        chain_found = False
        for node in model_proto.graph.node:
            if node.op_type != "Gemm":
                continue
            reshape = node_by_output.get(node.input[0])
            if reshape is not None and reshape.op_type == "Reshape":
                chain_found = True
        self.assertTrue(chain_found, "expected Reshape -> Gemm chain in converted graph")
        actual_input_names = [n.name for n in model_proto.graph.input]
        actual_output_names = [n.name for n in model_proto.graph.output]

        x_val = rng.standard_normal((1, 3, 8)).astype(np.float32)
        oy = self.run_onnxruntime(output_path, {actual_input_names[0]: x_val}, actual_output_names)
        exp_result = x_val.reshape(-1, 8) @ w + b
        self.assertAllClose(exp_result, oy[0], rtol=0.1, atol=0.1)

if __name__ == '__main__':
    unittest_main()
