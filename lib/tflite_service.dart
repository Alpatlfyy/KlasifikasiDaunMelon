import 'dart:io';
import 'dart:typed_data';
import 'package:tflite_flutter/tflite_flutter.dart';
import 'package:image/image.dart' as img;

class TFLiteService {
  Interpreter? _interpreter;
  List<String>? _labels;
  bool _isModelLoaded = false;

  // Getter untuk cek status model
  bool get isModelLoaded => _isModelLoaded;

  /// Load model TFLite dari file lokal
  Future<void> loadModel(String modelPath, String labelsPath) async {
    try {
      print('🔄 Loading TFLite model...');

      // Load interpreter
      _interpreter = await Interpreter.fromFile(File(modelPath));

      // Load labels
      final labelsFile = File(labelsPath);
      final labelsContent = await labelsFile.readAsString();
      _labels = labelsContent.split('\n').where((label) => label.isNotEmpty).toList();

      _isModelLoaded = true;
      print('✅ Model loaded successfully!');
      print('📋 Classes: $_labels');
    } catch (e) {
      print('❌ Error loading model: $e');
      _isModelLoaded = false;
      rethrow;
    }
  }

  /// Preprocessing gambar: resize + normalize
  Uint8List preprocessImage(File imageFile, {int targetSize = 150}) {
    // Baca gambar
    final imageBytes = imageFile.readAsBytesSync();
    img.Image? image = img.decodeImage(imageBytes);

    if (image == null) {
      throw Exception('Failed to decode image');
    }

    // Resize ke 150x150 (sesuai model)
    img.Image resized = img.copyResize(image, width: targetSize, height: targetSize);

    // Convert ke Float32List dan normalize [0-1]
    var input = Float32List(1 * targetSize * targetSize * 3);
    int pixelIndex = 0;

    for (int y = 0; y < targetSize; y++) {
      for (int x = 0; x < targetSize; x++) {
        // Cara baru mengakses pixel di image package 4.x
        final pixel = resized.getPixel(x, y);
        input[pixelIndex++] = pixel.r / 255.0;  // Red
        input[pixelIndex++] = pixel.g / 255.0;  // Green
        input[pixelIndex++] = pixel.b / 255.0;  // Blue
      }
    }

    return input.buffer.asUint8List();
  }

  /// Prediksi gambar dan return hasil klasifikasi
  Future<Map<String, dynamic>> predict(File imageFile) async {
    if (!_isModelLoaded || _interpreter == null || _labels == null) {
      throw Exception('Model belum di-load! Panggil loadModel() dulu.');
    }

    try {
      // Preprocessing
      final inputBytes = preprocessImage(imageFile);
      final input = Float32List.view(inputBytes.buffer);

      // Reshape input: [1, 150, 150, 3]
      final inputTensor = input.reshape([1, 150, 150, 3]);

      // Output tensor: [1, num_classes]
      final output = List.filled(1 * _labels!.length, 0.0).reshape([1, _labels!.length]);

      // Run inference
      _interpreter!.run(inputTensor, output);

      // Parse hasil
      final probabilities = output[0] as List<double>;

      // Cari kelas dengan confidence tertinggi
      double maxProb = probabilities[0];
      int maxIndex = 0;

      for (int i = 1; i < probabilities.length; i++) {
        if (probabilities[i] > maxProb) {
          maxProb = probabilities[i];
          maxIndex = i;
        }
      }

      // Build confidence map untuk semua kelas
      Map<String, double> confidenceMap = {};
      for (int i = 0; i < _labels!.length; i++) {
        confidenceMap[_labels![i]] = probabilities[i];
      }

      return {
        'label': _labels![maxIndex],
        'confidence': maxProb,
        'allConfidences': confidenceMap,
        'index': maxIndex,
      };
    } catch (e) {
      print('❌ Prediction error: $e');
      rethrow;
    }
  }

  /// Prediksi dengan threshold minimum
  Future<Map<String, dynamic>> predictWithThreshold(
      File imageFile,
      {double minConfidence = 0.5}
      ) async {
    final result = await predict(imageFile);

    if (result['confidence'] < minConfidence) {
      return {
        'label': 'Unknown',
        'confidence': result['confidence'],
        'message': 'Confidence terlalu rendah (< ${minConfidence * 100}%)',
        'allConfidences': result['allConfidences'],
      };
    }

    return result;
  }

  /// Dispose resources
  void dispose() {
    _interpreter?.close();
    _interpreter = null;
    _labels = null;
    _isModelLoaded = false;
    print('🗑️ TFLite resources disposed');
  }
}