# SPDX-License-Identifier: Apache-2.0


"""Warning when the requested opset is higher than the installed onnxruntime can load (#2531)."""

import importlib.util
import unittest
import unittest.mock

import tensorflow as tf
from packaging.version import Version

from tf2onnx import constants, convert, utils

# pylint: disable=missing-docstring

HAS_ORT = importlib.util.find_spec("onnxruntime") is not None
ORT_VERSION = Version(importlib.import_module("onnxruntime").__version__) if HAS_ORT else None

# What onnxruntime 1.16.3 raises for an opset-20 model; the C++ location prefix must be stripped.
ORT_1_16_OPSET_20_ERROR = (
    "[ONNXRuntimeError] : 2 : INVALID_ARGUMENT : Failed to load model with error: "
    "/onnxruntime/core/graph/model_load_utils.h:56 void onnxruntime::model_load_utils::ValidateOpsetForDomain("
    "const std::unordered_map<std::string, int> &, const logging::Logger &, bool, const std::string &, int) "
    "ONNX Runtime only *guarantees* support for models stamped with official released onnx opset versions. "
    "Opset 20 is under development and support for this is limited. Current official support for domain "
    "ai.onnx is till opset 19.\n")


class OnnxruntimeLoadErrorTests(unittest.TestCase):

    def test_onnxruntime_not_installed(self):
        with unittest.mock.patch("tf2onnx.utils.importlib.util.find_spec", return_value=None):
            self.assertIsNone(utils.onnxruntime_load_error(constants.PREFERRED_OPSET + 1))

    def test_opset_unknown_to_onnx(self):
        self.assertIsNone(utils.onnxruntime_load_error(max(constants.OPSET_TO_IR_VERSION) + 1))

    @unittest.skipUnless(HAS_ORT, "onnxruntime is not installed")
    def test_preferred_opset_loads(self):
        self.assertIsNone(utils.onnxruntime_load_error(constants.PREFERRED_OPSET))

    @unittest.skipUnless(HAS_ORT, "onnxruntime is not installed")
    def test_load_error_is_returned_without_cpp_location(self):
        with unittest.mock.patch("onnxruntime.InferenceSession", side_effect=RuntimeError(ORT_1_16_OPSET_20_ERROR)):
            error = utils.onnxruntime_load_error(constants.PREFERRED_OPSET + 1)
        self.assertTrue(error.startswith("ONNX Runtime only *guarantees* support"), error)
        self.assertIn("till opset 19.", error)

    @unittest.skipUnless(HAS_ORT and ORT_VERSION < Version("1.17") and 20 in constants.OPSET_TO_IR_VERSION,
                         "needs onnxruntime < 1.17 (loads up to opset 19) and onnx that knows opset 20")
    def test_real_onnxruntime_below_requested_opset(self):
        self.assertIsNone(utils.onnxruntime_load_error(19))
        self.assertIn("till opset 19", utils.onnxruntime_load_error(20))


class ConversionWarningTests(unittest.TestCase):

    @staticmethod
    def _convert(opset):
        spec = [tf.TensorSpec([2], tf.float32, name="x")]

        @tf.function
        def func(x):
            return tf.identity(x * 2.0)
        return convert.from_function(func, input_signature=spec, opset=opset)

    def test_warns_when_onnxruntime_cannot_load_opset(self):
        opset = constants.PREFERRED_OPSET + 1
        with unittest.mock.patch("tf2onnx.utils.onnxruntime_load_error",
                                 return_value="too new for this onnxruntime") as check, \
                self.assertLogs("tf2onnx.tfonnx", level="WARNING") as logs:
            self._convert(opset)
        check.assert_called_once_with(opset)
        self.assertTrue(any("cannot load a model with opset %d" % opset in line and
                            "too new for this onnxruntime" in line for line in logs.output), logs.output)

    def test_default_opset_is_not_checked(self):
        with unittest.mock.patch("tf2onnx.utils.onnxruntime_load_error") as check:
            model_proto, _ = self._convert(None)
        check.assert_not_called()
        self.assertLessEqual(model_proto.opset_import[0].version, constants.PREFERRED_OPSET)

    def test_no_warning_when_onnxruntime_loads_opset(self):
        with unittest.mock.patch("tf2onnx.utils.onnxruntime_load_error", return_value=None) as check, \
                unittest.mock.patch("tf2onnx.tfonnx.logger.warning") as warning:
            self._convert(constants.PREFERRED_OPSET + 1)
        check.assert_called_once()
        self.assertFalse(any("onnxruntime" in str(c) for c in warning.call_args_list), warning.call_args_list)


if __name__ == "__main__":
    unittest.main()
