import 'dart:io';
import 'dart:math';
import 'dart:typed_data';
import 'package:flutter/services.dart';
import 'package:image/image.dart' as img;
import 'package:tflite_flutter/tflite_flutter.dart';
import 'package:firebase_storage/firebase_storage.dart';
import 'package:path_provider/path_provider.dart';

class OODDetectionResult {
  final bool isOutOfDistribution;
  final String? reason;
  final double entropy;
  final double topConfidence;
  final double topGap;

  OODDetectionResult({
    required this.isOutOfDistribution,
    this.reason,
    required this.entropy,
    required this.topConfidence,
    required this.topGap,
  });
}

class ModelService {
  Interpreter? _interpreter;
  List<String>? _labels;

  // === THRESHOLDS untuk OOD Detection (sama dengan Python) ===
  static const double MIN_CONFIDENCE = 0.55;
  static const double MIN_TOP_GAP = 0.50;
  static const double MAX_ENTROPY_THRESHOLD = 1.0;

  bool get isInitialized => _interpreter != null && _labels != null;

  Future<void> initialize() async {
    try {
      print("🔧 Mendownload model dari Firebase Storage...");

      final modelFile = await _downloadFromFirebase('models/model_melon.tflite');
      final labelsFile = await _downloadFromFirebase('models/labels.txt');

      _interpreter = await Interpreter.fromFile(modelFile);
      print("✅ TFLite Interpreter berhasil dimuat");

      final labelsContent = await labelsFile.readAsString();
      _labels = labelsContent.split('\n').where((l) => l.trim().isNotEmpty).toList();
      print("✅ Labels dimuat: $_labels");

    } catch (e) {
      print("❌ Error initialize ModelService: $e");
      rethrow;
    }
  }

  Future<File> _downloadFromFirebase(String storagePath) async {
    try {
      final ref = FirebaseStorage.instance.ref(storagePath);
      final appDir = await getApplicationDocumentsDirectory();
      final fileName = storagePath.split('/').last;
      final localFile = File('${appDir.path}/$fileName');

      if (await localFile.exists()) {
        print("✅ File sudah ada: ${localFile.path}");
        return localFile;
      }

      print("📥 Downloading: $storagePath");
      await ref.writeToFile(localFile);
      print("✅ Download selesai: ${localFile.path}");

      return localFile;
    } catch (e) {
      print("❌ Error download dari Firebase: $e");
      rethrow;
    }
  }

  Float32List _preprocessImage(File imageFile) {
    final imageBytes = imageFile.readAsBytesSync();
    img.Image? image = img.decodeImage(imageBytes);

    if (image == null) {
      throw Exception("Gagal decode image");
    }

    img.Image resized = img.copyResize(image, width: 150, height: 150);

    final input = Float32List(1 * 150 * 150 * 3);
    int pixelIndex = 0;

    for (int y = 0; y < 150; y++) {
      for (int x = 0; x < 150; x++) {
        final pixel = resized.getPixel(x, y);
        input[pixelIndex++] = pixel.r / 255.0;
        input[pixelIndex++] = pixel.g / 255.0;
        input[pixelIndex++] = pixel.b / 255.0;
      }
    }

    return input;
  }

  double _calculateEntropy(List<double> predictions) {
    double entropy = 0.0;
    
    for (double p in predictions) {
      double clippedP = p.clamp(1e-10, 1.0);
      entropy += -(clippedP * log(clippedP));
    }
    
    return entropy;
  }

  OODDetectionResult _isOutOfDistribution(
    List<double> predictions,
    double topConf,
    double topGap,
  ) {
    final entropy = _calculateEntropy(predictions);

    // Criterion 1: Low confidence
    if (topConf < MIN_CONFIDENCE) {
      return OODDetectionResult(
        isOutOfDistribution: true,
        reason: "Confidence terlalu rendah (${(topConf * 100).toStringAsFixed(1)}% < ${(MIN_CONFIDENCE * 100).toStringAsFixed(0)}%)",
        entropy: entropy,
        topConfidence: topConf,
        topGap: topGap,
      );
    }

    // Criterion 2: Small gap between top predictions
    if (topGap < MIN_TOP_GAP) {
      return OODDetectionResult(
        isOutOfDistribution: true,
        reason: "Model bingung - gap antar prediksi terlalu kecil (${(topGap * 100).toStringAsFixed(1)}%)",
        entropy: entropy,
        topConfidence: topConf,
        topGap: topGap,
      );
    }

    // Criterion 3: High entropy (uniform distribution)
    if (entropy > MAX_ENTROPY_THRESHOLD) {
      return OODDetectionResult(
        isOutOfDistribution: true,
        reason: "Distribusi probabilitas terlalu merata (entropy: ${entropy.toStringAsFixed(2)})",
        entropy: entropy,
        topConfidence: topConf,
        topGap: topGap,
      );
    }

    // Criterion 4: Check if predictions are too uniform
    final maxPred = predictions.reduce(max);
    final meanPred = predictions.reduce((a, b) => a + b) / predictions.length;
    
    if (maxPred < 2 * meanPred) {
      return OODDetectionResult(
        isOutOfDistribution: true,
        reason: "Tidak ada prediksi yang dominan",
        entropy: entropy,
        topConfidence: topConf,
        topGap: topGap,
      );
    }

    return OODDetectionResult(
      isOutOfDistribution: false,
      reason: null,
      entropy: entropy,
      topConfidence: topConf,
      topGap: topGap,
    );
  }

  Future<Map<String, dynamic>> classifyMelon(File imageFile) async {
    if (!isInitialized) {
      return {
        'success': false,
        'error': 'Model belum diinisialisasi',
      };
    }

    try {
      final input = _preprocessImage(imageFile);

      final inputBuffer = input.buffer.asFloat32List().reshape([1, 150, 150, 3]);

      final outputBuffer = List.filled(1 * _labels!.length, 0.0).reshape([1, _labels!.length]);

      _interpreter!.run(inputBuffer, outputBuffer);

      final List<double> predictions = outputBuffer[0].cast<double>();

      // Sort predictions untuk mendapatkan top predictions
      List<MapEntry<int, double>> indexed = [];
      for (int i = 0; i < predictions.length; i++) {
        indexed.add(MapEntry(i, predictions[i]));
      }
      indexed.sort((a, b) => b.value.compareTo(a.value));

      final topIdx = indexed[0].key;
      final topConf = indexed[0].value;
      final secondConf = indexed.length > 1 ? indexed[1].value : 0.0;
      final topGap = topConf - secondConf;

      final topLabel = _labels![topIdx];

      // Lakukan OOD Detection
      final oodResult = _isOutOfDistribution(predictions, topConf, topGap);

      // ✅ FIXED: Format return yang sesuai dengan detector_page.dart
      return {
        'success': true,
        'data': {
          'label': topLabel,
          'confidence': topConf,
          'topGap': topGap,
          'isOOD': oodResult.isOutOfDistribution,
          'oodReason': oodResult.reason,
          'entropy': oodResult.entropy,
          // ✅ Tambahkan allPredictions sebagai List<double> untuk detector_page.dart
          'allPredictions': predictions,
          // ✅ Tambahkan allLabels untuk detector_page.dart
          'allLabels': _labels,
          // 📊 Tambahan: detailed predictions (opsional, untuk debugging)
          'detailedPredictions': indexed.map((entry) => {
            'label': _labels![entry.key],
            'confidence': entry.value,
          }).toList(),
        },
      };
    } catch (e) {
      print("❌ Error saat klasifikasi: $e");
      return {
        'success': false,
        'error': e.toString(),
      };
    }
  }

  void dispose() {
    _interpreter?.close();
    _interpreter = null;
    _labels = null;
  }
}